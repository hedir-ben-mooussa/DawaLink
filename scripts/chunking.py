"""Normalisation et découpage structuré des RCP et notices.

Stratégie « structure-aware » :
1. on suit les titres de rubriques (« 4.2 Posologie », « 4.6 Grossesse… ») d'une page à l'autre ;
2. chaque rubrique est découpée récursivement (paragraphes → lignes → phrases → mots)
   en chunks de N tokens avec un chevauchement de O tokens ;
3. les tableaux restent des tableaux Markdown : un tableau trop long est coupé par groupes
   de lignes, en répétant l'en-tête dans chaque morceau.

Ce module ne dépend ni du modèle d'embeddings ni de Qdrant : il est testable seul.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Un élément de page : ("text", contenu) ou ("table", tableau Markdown)
PageItem = tuple[str, str]

# Titres numérotés : « 4.6. Fertilité, grossesse et allaitement », « 2. QUELLES SONT… »
HEADING_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-ZÀ-Ý][^\n]{2,150})$")

DEFAULT_RUBRIQUE = "0 En-tête du document"
MIN_CHUNK_CHARS = 20
SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]

# Espaces insécables et fines : NBSP, NNBSP, espace chiffre, espace fine
NON_BREAKING_SPACES = (" ", " ", " ", " ")

# Espace de noms fixe : le même chunk garde toujours le même UUID (réingestion idempotente)
DAWALINK_NAMESPACE = uuid.UUID("5b0c3f0e-2f1d-4a8e-9a57-6d61776c696e")


def normalize_text(text: str) -> str:
    """Unicode NFC, espaces insécables remplacés, espaces et lignes vides compactés."""
    text = unicodedata.normalize("NFC", text)
    for space in NON_BREAKING_SPACES:
        text = text.replace(space, " ")
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_filename(source: str) -> tuple[str, str]:
    """« ibuprofene_rcp.pdf » → (« ibuprofene », « rcp »)."""
    stem = Path(source).stem.lower()
    medicament, _, kind = stem.rpartition("_")
    if medicament and kind in {"rcp", "notice"}:
        return medicament, kind
    return stem, "autre"


def split_into_sections(text: str, current: str) -> tuple[list[tuple[str, str]], str]:
    """Coupe un texte aux titres de rubriques.

    `current` est la rubrique en cours à la fin de la page précédente : une rubrique qui
    continue sur la page suivante garde donc son nom. Le titre reste dans le texte de sa
    section, car il aide la recherche.
    """
    sections: list[tuple[str, str]] = []
    rubrique = current
    buffer: list[str] = []
    for line in text.split("\n"):
        match = HEADING_RE.match(line)
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((rubrique, body))
            rubrique = f"{match.group(1)} {match.group(2).strip()}"
            buffer = [line.strip()]
        else:
            buffer.append(line)
    body = "\n".join(buffer).strip()
    if body:
        sections.append((rubrique, body))
    return sections, rubrique


def build_splitter(
    chunk_size: int, chunk_overlap: int, tokenizer: object | None = None
) -> RecursiveCharacterTextSplitter:
    """Découpeur récursif ; compte en tokens si on lui donne le tokenizer du modèle."""
    if tokenizer is not None:
        return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS
    )


def split_table(markdown: str, max_len: int, length_fn: Callable[[str], int] = len) -> list[str]:
    """Garde un tableau entier s'il tient ; sinon le coupe par lignes en répétant l'en-tête."""
    markdown = markdown.strip()
    if length_fn(markdown) <= max_len:
        return [markdown]
    lines = markdown.split("\n")
    has_header = len(lines) > 1 and set(lines[1].replace("|", "").strip()) <= set("-: ")
    header = lines[:2] if has_header else []
    rows = lines[2:] if has_header else lines
    pieces: list[str] = []
    current: list[str] = []
    for row in rows:
        candidate = "\n".join(header + current + [row])
        if current and length_fn(candidate) > max_len:
            pieces.append("\n".join(header + current))
            current = [row]
        else:
            current.append(row)
    if current:
        pieces.append("\n".join(header + current))
    return pieces


def chunk_document(
    pages: Sequence[Sequence[PageItem]],
    source: str,
    splitter: RecursiveCharacterTextSplitter,
    max_len: int,
    length_fn: Callable[[str], int] = len,
) -> list[dict]:
    """Transforme les pages d'un PDF en chunks avec leur payload complet."""
    medicament, category = parse_filename(source)
    doc_id = Path(source).stem.lower()
    rubrique = DEFAULT_RUBRIQUE
    chunks: list[dict] = []

    def add(content: str, rub: str, page: int, is_table: bool) -> None:
        content = content.strip()
        if len(content) < MIN_CHUNK_CHARS:
            return
        chunks.append(
            {
                "doc_id": doc_id,
                "source": source,
                "medicament": medicament,
                "category": category,
                "rubrique": rub,
                "rubrique_num": rub.split(" ", 1)[0],
                "page": page,
                "is_table": is_table,
                "content": content,
                "char_count": len(content),
            }
        )

    for page_num, items in enumerate(pages, start=1):
        for kind, raw in items:
            if kind == "table":
                for piece in split_table(raw, max_len, length_fn):
                    add(piece, rubrique, page_num, True)
                continue
            sections, rubrique = split_into_sections(normalize_text(raw), rubrique)
            for rub, body in sections:
                for piece in splitter.split_text(body):
                    add(piece, rub, page_num, False)

    for index, chunk in enumerate(chunks):
        chunk["chunk_index"] = index
        chunk["chunk_id"] = f"{doc_id}_c{index:04d}"
    return chunks


def point_id(doc_id: str, chunk_index: int) -> str:
    """UUID déterministe : ré-ingérer le même document remplace ses points au lieu de les dupliquer."""
    return str(uuid.uuid5(DAWALINK_NAMESPACE, f"{doc_id}:{chunk_index}"))


def text_for_embedding(chunk: dict) -> str:
    """Texte vectorisé : on préfixe le médicament et la rubrique pour donner du contexte au chunk."""
    return f"{chunk['medicament']} — {chunk['rubrique']}\n{chunk['content']}"
