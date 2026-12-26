"""Génération de la réponse (API asynchrone), à partir des seuls extraits fournis.

- build_messages() construit le prompt (fonction pure, testée) : consignes système en français,
  puis les extraits numérotés [1]…[5] avec médicament, document, rubrique et page, puis la question.
- Interface commune LLM : complete() renvoie la réponse entière, stream() est un générateur
  asynchrone de tokens (streaming SSE).
- GroqLLM (défaut) : API Groq compatible OpenAI (openai.AsyncOpenAI). Les tokens de raisonnement
  (gpt-oss, qwen) ne sont jamais renvoyés : seul delta.content est lu, Groq est prié de ne pas les
  envoyer, et un éventuel bloc <think>…</think> dans le contenu est retiré. Les citations 【n】 que
  gpt-oss écrit parfois sont ramenées à [n].
  429 : un seul nouvel essai après Retry-After, puis l'erreur remonte.
- MistralLLM : SDK mistralai (option conservée).
- create_llm(settings) choisit selon LLM_PROVIDER.

Les clients sont injectés : les tests utilisent de faux clients, sans réseau.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from app.models import Citation

if TYPE_CHECKING:
    from app.core.config import Settings

logger = logging.getLogger("dawalink")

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
5. Mise en forme : texte simple, listes avec tirets (« - ») si utile, gras (**…**) avec parcimonie.
   Pas de titres ni de tableaux.
6. Termine par : « {DISCLAIMER} »"""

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


class LLM(Protocol):
    """Interface commune aux fournisseurs (Groq, Mistral, doublures de test)."""

    async def complete(self, messages: list[dict[str, str]]) -> str: ...

    def stream(self, messages: list[dict[str, str]]) -> AsyncGenerator[str, None]: ...


class LLMTimeoutError(TimeoutError):
    """Le fournisseur n'a pas répondu dans le délai (LLM_TIMEOUT_S)."""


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


# --------------------------------------------------------------------------- Groq (compatible OpenAI)


def create_openai_client(api_key: str, base_url: str, timeout_s: float = 60.0) -> Any:
    """Client openai.AsyncOpenAI vers une API compatible (Groq). Pas de relance automatique :
    les 429 sont gérés par GroqLLM (un essai de plus, puis une erreur claire)."""
    from openai import AsyncOpenAI

    return AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0)


def retry_after_s(exc: BaseException) -> float | None:
    """Délai demandé par le serveur (en-tête Retry-After, en secondes), si présent."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or type(exc).__name__ in ("APITimeoutError", "ReadTimeout")


# gpt-oss écrit parfois ses citations 【1】 (crochets pleine chasse) : le frontend attend [1].
CITATION_BRACKETS = str.maketrans({"【": "[", "】": "]"})


class ThinkFilter:
    """Retire les blocs <think>…</think> d'un flux de texte découpé en morceaux arbitraires."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buffer = ""
        self.inside = False

    def feed(self, text: str) -> str:
        self.buffer += text
        out: list[str] = []
        while self.buffer:
            tag = self.CLOSE if self.inside else self.OPEN
            pos = self.buffer.find(tag)
            if pos >= 0:
                if not self.inside:
                    out.append(self.buffer[:pos])
                self.buffer = self.buffer[pos + len(tag) :]
                self.inside = not self.inside
                continue
            # Garde la fin qui pourrait être le début d'une balise coupée entre deux morceaux.
            keep = next((n for n in range(len(tag) - 1, 0, -1) if self.buffer.endswith(tag[:n])), 0)
            if not self.inside:
                out.append(self.buffer[: len(self.buffer) - keep])
            self.buffer = self.buffer[len(self.buffer) - keep :]
            break
        return "".join(out)

    def flush(self) -> str:
        rest, self.buffer = ("" if self.inside else self.buffer), ""
        return rest


class GroqLLM:
    """Groq via l'API compatible OpenAI (chat.completions)."""

    def __init__(
        self,
        client: Any,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        reasoning_effort: str | None = "low",
        rate_limit_max_wait_s: float = 10.0,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.rate_limit_max_wait_s = rate_limit_max_wait_s
        self.sleep = sleep

    def _params(self, messages: list[dict[str, str]], stream: bool) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "stream": stream,
        }
        if "gpt-oss" in self.model:
            if self.reasoning_effort:
                params["reasoning_effort"] = self.reasoning_effort
            params["extra_body"] = {"include_reasoning": False}
        elif "qwen" in self.model:
            params["extra_body"] = {"reasoning_format": "hidden"}
        return params

    async def _create(self, messages: list[dict[str, str]], stream: bool) -> Any:
        """Appel à l'API : 429 → une pause (Retry-After, plafonnée) et un seul nouvel essai."""
        for attempt in (1, 2):
            try:
                return await self.client.chat.completions.create(**self._params(messages, stream))
            except Exception as exc:
                if _is_timeout(exc):
                    raise LLMTimeoutError(str(exc)) from exc
                if _status(exc) != 429 or attempt == 2:
                    raise
                wait = min(retry_after_s(exc) or 2.0, self.rate_limit_max_wait_s)
                logger.warning("Groq : limite de débit (429), nouvel essai dans %.1f s", wait)
                await self.sleep(wait)
        raise AssertionError("inaccessible")

    async def complete(self, messages: list[dict[str, str]]) -> str:
        response = await self._create(messages, stream=False)
        content = response.choices[0].message.content or ""
        think = ThinkFilter()
        return (think.feed(content) + think.flush()).translate(CITATION_BRACKETS)

    async def stream(self, messages: list[dict[str, str]]) -> AsyncGenerator[str, None]:
        response = await self._create(messages, stream=True)
        think = ThinkFilter()
        try:
            async for chunk in response:
                if not chunk.choices:
                    continue
                # Uniquement le contenu de la réponse : delta.reasoning n'est jamais lu.
                delta = chunk.choices[0].delta.content
                if delta and (text := think.feed(delta)):
                    yield text.translate(CITATION_BRACKETS)
            if rest := think.flush():
                yield rest.translate(CITATION_BRACKETS)
        except Exception as exc:
            if _is_timeout(exc):
                raise LLMTimeoutError(str(exc)) from exc
            raise
        finally:
            close = getattr(response, "close", None)
            if close is not None:
                await close()


def create_llm(settings: Settings) -> LLM:
    """LLM du fournisseur choisi (LLM_PROVIDER). Clé absente : RuntimeError."""
    key = settings.llm_api_key
    if key is None:
        raise RuntimeError(f"{settings.llm_key_env} absente : définissez-la dans .env")
    if settings.llm_provider == "mistral":
        return MistralLLM(
            create_mistral_client(key, settings.llm_timeout_s),
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    return GroqLLM(
        create_openai_client(key, settings.groq_base_url, settings.llm_timeout_s),
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
        rate_limit_max_wait_s=settings.llm_rate_limit_max_wait_s,
    )
