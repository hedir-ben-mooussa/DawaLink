"""Génération de la réponse par Mistral (API asynchrone), à partir des seuls extraits fournis.

- build_messages() construit le prompt (fonction pure, testée) : consignes système en français,
  puis les extraits numérotés [1]…[5] avec médicament, document, rubrique et page, puis la question.
- MistralLLM.complete() renvoie la réponse entière ; MistralLLM.stream() est un générateur
  asynchrone de tokens (pour le streaming SSE de S4).

Le client Mistral est injecté : les tests utilisent un faux client, sans réseau.
"""

from __future__ import annotations

import importlib
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from app.models import Citation

REFUSAL = "Je ne trouve pas cette information dans les documents fournis."
DISCLAIMER = "Vérifiez toujours cette information auprès d'un professionnel de santé."

SYSTEM_PROMPT = f"""Tu es DawaLink, un assistant pour les pharmaciens d'officine.
Tu réponds en français, à partir des extraits de RCP et de notices de médicaments fournis.

Règles :
1. Réponds UNIQUEMENT à partir des extraits fournis. N'utilise aucune connaissance extérieure.
2. Cite chaque affirmation avec le numéro de son extrait entre crochets, par exemple [1] ou [2][4].
   N'utilise que les numéros des extraits fournis.
3. Si les extraits ne permettent pas de répondre, réponds exactement : « {REFUSAL} »
4. Sois concis et précis : doses, unités, durées et conditions telles qu'écrites dans les extraits.
5. Termine par : « {DISCLAIMER} »"""

DOC_LABELS = {"rcp": "RCP", "notice": "Notice"}


def format_citation(citation: Citation) -> str:
    doc = DOC_LABELS.get(citation.category, citation.category or "Document")
    page = f", page {citation.page}" if citation.page is not None else ""
    source = f"{citation.medicament} — {doc} ({citation.doc_id})"
    header = f"[{citation.index}] {source}, rubrique {citation.rubrique}{page}"
    return f"{header}\n{citation.content.strip()}"


def build_messages(question: str, citations: Sequence[Citation]) -> list[dict[str, str]]:
    """Messages système + utilisateur. Sans extrait, le contexte l'indique explicitement."""
    context = "\n\n".join(format_citation(c) for c in citations) if citations else "(aucun extrait)"
    user = f"Extraits :\n\n{context}\n\nQuestion : {question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def create_mistral_client(api_key: str, timeout_s: float = 60.0) -> Any:
    """Client Mistral officiel : mistralai.Mistral (v1), ou mistralai.client.Mistral (v2 et plus)."""
    mistral = getattr(importlib.import_module("mistralai"), "Mistral", None)
    if mistral is None:
        mistral = importlib.import_module("mistralai.client").Mistral
    return mistral(api_key=api_key, timeout_ms=int(timeout_s * 1000))


class MistralLLM:
    def __init__(self, client: Any, model: str = "mistral-small-latest", temperature: float = 0.1,
                 max_tokens: int = 800) -> None:  # fmt: skip
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _params(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    async def complete(self, messages: list[dict[str, str]]) -> str:
        response = await self.client.chat.complete_async(**self._params(messages))
        content = response.choices[0].message.content
        return content if isinstance(content, str) else "".join(_chunk_text(c) for c in content or [])

    async def stream(self, messages: list[dict[str, str]]) -> AsyncGenerator[str, None]:
        response = await self.client.chat.stream_async(**self._params(messages))
        try:
            async for event in response:
                choices = event.data.choices
                if not choices:
                    continue
                delta = choices[0].delta.content
                if isinstance(delta, str):
                    if delta:
                        yield delta
                elif delta:
                    for part in delta:
                        if text := _chunk_text(part):
                            yield text
        finally:
            # Arrêt anticipé (client déconnecté, annulation) : on ferme la connexion HTTP du stream.
            close = getattr(response, "close", None)
            if close is not None:
                await close()


def _chunk_text(part: Any) -> str:
    """Texte d'un morceau de contenu Mistral (str ou TextChunk)."""
    if isinstance(part, str):
        return part
    return str(getattr(part, "text", "") or "")
