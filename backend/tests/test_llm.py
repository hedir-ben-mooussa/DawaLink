import sys
from types import ModuleType, SimpleNamespace

import pytest
from fakes import mistral_client_mock, mistral_event

from app.models import Citation
from app.services.llm import (
    DISCLAIMER,
    REFUSAL,
    SYSTEM_PROMPT,
    MistralLLM,
    build_messages,
    create_mistral_client,
)


def citation(index, doc_id="ibuprofene_rcp", rubrique="4.6 Grossesse", page=12, content="Contre-indiqué."):
    medicament, category = doc_id.split("_")
    return Citation(index, f"{doc_id}_c0001", doc_id, medicament, category, rubrique,
                    rubrique.split()[0], page, content)  # fmt: skip


def test_system_prompt_rules():
    assert "UNIQUEMENT" in SYSTEM_PROMPT
    assert "[1]" in SYSTEM_PROMPT
    assert REFUSAL in SYSTEM_PROMPT
    assert DISCLAIMER in SYSTEM_PROMPT
    # Mise en forme rendue par le frontend (MessageContent) : gras et listes à tirets seulement.
    assert "Pas de titres ni de tableaux" in SYSTEM_PROMPT and "tirets" in SYSTEM_PROMPT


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


# --------------------------------------------------------------------------- client Mistral simulé


async def test_complete_sends_model_and_low_temperature(mistral_client):
    llm = MistralLLM(mistral_client, model="mistral-small-latest", temperature=0.1, max_tokens=800)
    assert await llm.complete([{"role": "user", "content": "q"}]) == "Réponse [1]."
    mistral_client.chat.complete_async.assert_awaited_once_with(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": "q"}],
        temperature=0.1,
        max_tokens=800,
    )


async def test_stream_yields_text_deltas_only_and_closes_the_stream():
    events = [mistral_event("Bon"), mistral_event(None), mistral_event(""), mistral_event("jour [1]")]
    client = mistral_client_mock(events=events)
    llm = MistralLLM(client)
    assert [t async for t in llm.stream([])] == ["Bon", "jour [1]"]
    stream = client.chat.stream_async.return_value
    assert stream.closed  # connexion HTTP du stream fermée


async def test_stream_accepts_list_of_text_chunks():
    chunk_list = [SimpleNamespace(text="A"), SimpleNamespace(text=""), "B"]
    llm = MistralLLM(mistral_client_mock(events=[mistral_event(chunk_list)]))
    assert [t async for t in llm.stream([])] == ["A", "B"]


async def test_stream_closed_when_consumer_stops_early(mistral_client):
    llm = MistralLLM(mistral_client)
    tokens = llm.stream([])
    assert await anext(tokens) == "Réponse "
    await tokens.aclose()  # client déconnecté
    assert mistral_client.chat.stream_async.return_value.closed


async def test_complete_joins_text_chunks():
    chunks = [SimpleNamespace(text="A"), SimpleNamespace(text=None), "B"]
    llm = MistralLLM(mistral_client_mock(text=chunks))
    assert await llm.complete([]) == "AB"


def _module(name: str, **attrs: object) -> ModuleType:
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.mark.parametrize("v2", [False, True])
def test_create_mistral_client_supports_sdk_v1_and_v2(monkeypatch, v2):
    """mistralai v1 expose Mistral à la racine, v2 dans mistralai.client (faux modules, sans import)."""
    created = []

    def fake_mistral(**kwargs):
        created.append(kwargs)
        return "client"

    if v2:
        monkeypatch.setitem(sys.modules, "mistralai", _module("mistralai"))
        monkeypatch.setitem(
            sys.modules, "mistralai.client", _module("mistralai.client", Mistral=fake_mistral)
        )
    else:
        monkeypatch.setitem(sys.modules, "mistralai", _module("mistralai", Mistral=fake_mistral))
    assert create_mistral_client("clé", timeout_s=2.5) == "client"
    assert created == [{"api_key": "clé", "timeout_ms": 2500}]
