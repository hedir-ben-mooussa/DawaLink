"""GroqLLM (API compatible OpenAI) : paramètres, tokens de raisonnement filtrés, 429, timeout.

Le client openai.AsyncOpenAI est remplacé par un faux : aucun appel à Groq.
"""

from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.services.llm import (
    GroqLLM,
    LLMTimeoutError,
    MistralLLM,
    ThinkFilter,
    create_llm,
    create_openai_client,
    retry_after_s,
)

MESSAGES = [{"role": "user", "content": "?"}]


def chunk(content=None, reasoning=None, choices=True):
    if not choices:
        return SimpleNamespace(choices=[])
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content, reasoning=reasoning))]
    )


class FakeStream:
    def __init__(self, chunks, fail_after=None):
        self.chunks, self.fail_after, self.closed = list(chunks), fail_after, False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for i, c in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise APITimeoutError("lecture trop longue")
            yield c

    async def close(self):
        self.closed = True


class StatusError(Exception):
    def __init__(self, status_code, retry_after=None):
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = SimpleNamespace(headers=headers)


class APITimeoutError(Exception):
    """Même nom que openai.APITimeoutError (détection par nom, sans importer openai)."""


class FakeCompletions:
    def __init__(self, results):
        self.results, self.calls = list(results), []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def fake_client(*results):
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(results)))


async def collect(gen):
    return [t async for t in gen]


class Sleeps(list):
    async def __call__(self, seconds):
        self.append(seconds)


# --------------------------------------------------------------------------- paramètres


def test_params_for_gpt_oss_hide_reasoning_and_set_effort():
    llm = GroqLLM(fake_client(), model="openai/gpt-oss-120b", reasoning_effort="low", max_tokens=1024)
    params = llm._params(MESSAGES, stream=True)
    assert params == {
        "model": "openai/gpt-oss-120b",
        "messages": MESSAGES,
        "temperature": 0.1,
        "max_completion_tokens": 1024,
        "stream": True,
        "reasoning_effort": "low",
        "extra_body": {"include_reasoning": False},
    }
    assert "reasoning_effort" not in GroqLLM(fake_client(), reasoning_effort=None)._params(MESSAGES, False)


def test_params_for_qwen_and_other_models():
    qwen = GroqLLM(fake_client(), model="qwen/qwen3.8-27b")._params(MESSAGES, stream=True)
    assert qwen["extra_body"] == {"reasoning_format": "hidden"} and "reasoning_effort" not in qwen
    other = GroqLLM(fake_client(), model="llama-3.3-70b-versatile")._params(MESSAGES, stream=False)
    assert "extra_body" not in other and "reasoning_effort" not in other


# --------------------------------------------------------------------------- streaming


async def test_stream_yields_only_answer_tokens_never_reasoning():
    stream = FakeStream(
        [
            chunk(choices=False),
            chunk(reasoning="Je dois vérifier la rubrique 4.6…"),
            chunk(content="Contre-indiqué "),
            chunk(content="", reasoning="encore"),
            chunk(content="[1]."),
        ]
    )
    client = fake_client(stream)
    tokens = await collect(GroqLLM(client).stream(MESSAGES))
    assert tokens == ["Contre-indiqué ", "[1]."]
    assert "vérifier" not in "".join(tokens) and stream.closed
    assert client.chat.completions.calls[0]["stream"] is True


async def test_full_width_citation_brackets_are_normalized():
    stream = FakeStream([chunk(content="Oui 【1】"), chunk(content="【2"), chunk(content="】.")])
    assert "".join(await collect(GroqLLM(fake_client(stream)).stream(MESSAGES))) == "Oui [1][2]."
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Non 【3】."))])
    assert await GroqLLM(fake_client(response)).complete(MESSAGES) == "Non [3]."


async def test_stream_strips_think_blocks_split_across_chunks():
    parts = ["<thi", "nk>raisonnement ", "caché</th", "ink>Réponse", " [1].<", "/p>"]
    stream = FakeStream([chunk(content=p) for p in parts])
    tokens = await collect(GroqLLM(fake_client(stream), model="qwen/qwen3.8-27b").stream(MESSAGES))
    assert "".join(tokens) == "Réponse [1].</p>"


async def test_stream_flushes_text_that_only_looked_like_a_tag():
    stream = FakeStream([chunk(content="x < y, voir <thi")])
    assert "".join(await collect(GroqLLM(fake_client(stream)).stream(MESSAGES))) == "x < y, voir <thi"


async def test_stream_closed_when_consumer_stops_early():
    stream = FakeStream([chunk(content="a"), chunk(content="b")])
    gen = GroqLLM(fake_client(stream)).stream(MESSAGES)
    assert await gen.__anext__() == "a"
    await gen.aclose()
    assert stream.closed


async def test_complete_returns_content_without_think_block():
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="<think>x</think>Réponse [1]."))]
    )
    client = fake_client(response)
    assert await GroqLLM(client).complete(MESSAGES) == "Réponse [1]."
    assert client.chat.completions.calls[0]["stream"] is False
    empty = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
    assert await GroqLLM(fake_client(empty)).complete(MESSAGES) == ""


def test_think_filter_keeps_text_without_tags_and_drops_unclosed_block():
    f = ThinkFilter()
    assert f.feed("Bonjour <") == "Bonjour " and f.feed("b>") == "<b>"
    assert f.flush() == ""
    g = ThinkFilter()
    assert g.feed("ok <think>jamais fermé") == "ok " and g.flush() == ""
    h = ThinkFilter()
    assert h.feed("fin <thi") == "fin " and h.flush() == "<thi"


# --------------------------------------------------------------------------- erreurs


async def test_rate_limit_waits_retry_after_then_retries_once():
    sleeps = Sleeps()
    stream = FakeStream([chunk(content="ok")])
    client = fake_client(StatusError(429, retry_after="3"), stream)
    llm = GroqLLM(client, rate_limit_max_wait_s=10, sleep=sleeps)
    assert await collect(llm.stream(MESSAGES)) == ["ok"]
    assert sleeps == [3.0] and len(client.chat.completions.calls) == 2


async def test_rate_limit_twice_raises_and_wait_is_capped():
    sleeps = Sleeps()
    client = fake_client(StatusError(429, retry_after="120"), StatusError(429))
    with pytest.raises(StatusError) as err:
        await GroqLLM(client, rate_limit_max_wait_s=5, sleep=sleeps).complete(MESSAGES)
    assert err.value.status_code == 429 and sleeps == [5]


async def test_rate_limit_without_retry_after_waits_two_seconds():
    sleeps = Sleeps()
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
    assert await GroqLLM(fake_client(StatusError(429), response), sleep=sleeps).complete(MESSAGES) == "ok"
    assert sleeps == [2.0]


async def test_unauthorized_is_not_retried():
    sleeps = Sleeps()
    client = fake_client(StatusError(401))
    with pytest.raises(StatusError):
        await GroqLLM(client, sleep=sleeps).complete(MESSAGES)
    assert sleeps == [] and len(client.chat.completions.calls) == 1


async def test_timeouts_become_llm_timeout_errors():
    with pytest.raises(LLMTimeoutError):
        await GroqLLM(fake_client(APITimeoutError("trop long"))).complete(MESSAGES)
    stream = FakeStream([chunk(content="a"), chunk(content="b")], fail_after=1)
    with pytest.raises(LLMTimeoutError):
        await collect(GroqLLM(fake_client(stream)).stream(MESSAGES))
    assert stream.closed
    assert issubclass(LLMTimeoutError, TimeoutError)  # message « n'a pas répondu à temps »


async def test_other_stream_errors_propagate_unchanged():
    class Broken(FakeStream):
        async def _iterate(self):
            yield chunk(content="a")
            raise ValueError("flux coupé")

    with pytest.raises(ValueError, match="flux coupé"):
        await collect(GroqLLM(fake_client(Broken([]))).stream(MESSAGES))


def test_retry_after_parsing():
    assert retry_after_s(StatusError(429, retry_after="1.5")) == 1.5
    assert retry_after_s(StatusError(429, retry_after="demain")) is None
    assert retry_after_s(StatusError(429)) is None
    assert retry_after_s(RuntimeError()) is None


# --------------------------------------------------------------------------- fabrique


def test_create_llm_chooses_provider_and_requires_key(monkeypatch):
    import app.services.llm as llm_module

    monkeypatch.setattr(llm_module, "create_openai_client", lambda key, url, t: ("openai", key, url, t))
    monkeypatch.setattr(llm_module, "create_mistral_client", lambda key, t: ("mistral", key, t))
    groq = create_llm(Settings(_env_file=None, groq_api_key="g", llm_reasoning_effort="medium"))
    assert isinstance(groq, GroqLLM) and groq.client == (
        "openai",
        "g",
        "https://api.groq.com/openai/v1",
        60.0,
    )
    assert (groq.reasoning_effort, groq.max_tokens, groq.rate_limit_max_wait_s) == ("medium", 1024, 10.0)
    mistral = create_llm(Settings(_env_file=None, llm_provider="mistral", mistral_api_key="m"))
    assert isinstance(mistral, MistralLLM) and mistral.client == ("mistral", "m", 60.0)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY absente"):
        create_llm(Settings(_env_file=None))


async def test_create_openai_client_disables_automatic_retries():
    client = create_openai_client("cle-de-test", "https://api.groq.com/openai/v1", 12.0)
    try:
        assert str(client.base_url).startswith("https://api.groq.com/openai/v1")
        assert client.max_retries == 0 and client.timeout == 12.0
    finally:
        await client.close()
