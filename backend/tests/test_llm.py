from types import SimpleNamespace

from fakes import mistral_event, mistral_response

from app.models import Citation
from app.services.llm import DISCLAIMER, REFUSAL, SYSTEM_PROMPT, MistralLLM, build_messages


def citation(index, doc_id="ibuprofene_rcp", rubrique="4.6 Grossesse", page=12, content="Contre-indiqué."):
    medicament, category = doc_id.split("_")
    return Citation(index, f"{doc_id}_c0001", doc_id, medicament, category, rubrique,
                    rubrique.split()[0], page, content)  # fmt: skip


def test_system_prompt_rules():
    assert "UNIQUEMENT" in SYSTEM_PROMPT
    assert "[1]" in SYSTEM_PROMPT
    assert REFUSAL in SYSTEM_PROMPT
    assert DISCLAIMER in SYSTEM_PROMPT


def test_build_messages_numbers_citations_with_source():
    messages = build_messages(
        " Enceinte ? ",
        [citation(1), citation(2, "ibuprofene_notice", "2 Avant de prendre", 7, "Ne pas prendre.")],
    )
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "[1] ibuprofene — RCP (ibuprofene_rcp), rubrique 4.6 Grossesse, page 12\nContre-indiqué." in user
    assert (
        "[2] ibuprofene — Notice (ibuprofene_notice), rubrique 2 Avant de prendre, page 7\nNe pas prendre."
        in user
    )
    assert user.index("[1]") < user.index("[2]") < user.index("Question : Enceinte ?")
    assert "[3]" not in user


def test_build_messages_without_context():
    assert "(aucun extrait)" in build_messages("q", [])[1]["content"]


class FakeChat:
    def __init__(self, response=None, events=()):
        self.response, self.events, self.calls = response, list(events), []

    async def complete_async(self, **kwargs):
        self.calls.append(kwargs)
        return self.response

    async def stream_async(self, **kwargs):
        self.calls.append(kwargs)

        async def gen():
            for e in self.events:
                yield e

        return gen()


async def test_complete_sends_model_and_low_temperature():
    chat = FakeChat(response=mistral_response("Réponse [1]."))
    llm = MistralLLM(SimpleNamespace(chat=chat), model="mistral-small-latest", temperature=0.1)
    assert await llm.complete([{"role": "user", "content": "q"}]) == "Réponse [1]."
    assert chat.calls[0]["model"] == "mistral-small-latest"
    assert chat.calls[0]["temperature"] == 0.1


async def test_stream_yields_text_deltas_only():
    events = [mistral_event("Bon"), mistral_event(None), mistral_event(""), mistral_event("jour [1]")]
    llm = MistralLLM(SimpleNamespace(chat=FakeChat(events=events)))
    assert [t async for t in llm.stream([])] == ["Bon", "jour [1]"]


async def test_complete_joins_text_chunks():
    chunks = [SimpleNamespace(text="A"), SimpleNamespace(text="B")]
    llm = MistralLLM(SimpleNamespace(chat=FakeChat(response=mistral_response(chunks))))
    assert await llm.complete([]) == "AB"
