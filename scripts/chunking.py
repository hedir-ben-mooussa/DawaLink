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

# Lignes candidates à un titre : « 4.6. Fertilité, grossesse et allaitement », « 2. QUELLES SONT… ».
# Groupes : numéro, point final éventuel, intitulé. Les règles de _accept_heading trient ensuite.
HEADING_RE = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,2})(\.?)\s+([A-ZÀ-Ý][^\n]{2,150})$")

# Mots qui ne terminent pas un titre : « 12. INSTRUCTIONS POUR LA PREPARATION DES » continue
# sur la ligne suivante (« RADIOPHARMACEUTIQUES »).
CONTINUATION_WORDS = {
    "A", "À", "AU", "AUX", "AVANT", "D'", "D’", "DANS", "DE", "DES", "DU", "EN", "ET",
    "L'", "L’", "LA", "LE", "LES", "POUR", "SUR",
}  # fmt: skip
MAX_CONTINUATION_CHARS = 80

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


def _number(rubrique: str) -> tuple[int, ...]:
    """« 4.6 Fertilité… » → (4, 6) ; « 0 En-tête du document » → (0,)."""
    head = rubrique.split(" ", 1)[0]
    try:
        return tuple(int(part) for part in head.split("."))
    except ValueError:
        return (0,)


def _is_upper_word(word: str) -> bool:
    """« QU’EST-CE », « DENOMINATION », « NUMERO(S) » oui ; « Qu'est-ce », « Il » non."""
    letters = [c for c in word if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def _accept_heading(match: re.Match, current: tuple[int, ...]) -> bool:
    """Garde un vrai titre de rubrique, rejette adresses, listes numérotées et sommaire.

    - un point après le numéro (« 1. », « 4.6. ») ou un numéro à point (« 4.6 ») :
      « 21 AGION ANARGYRON ST. » ou « 56 ROUTE DE CHOISY » ne sont pas des titres ;
    - un numéro plus grand que celui de la rubrique en cours (4.5 → 4.6 oui, 6 → 1 non) :
      la liste « 1. Il est très important… » après la rubrique 6 est ignorée ;
    - un titre de premier niveau commence par un mot en MAJUSCULES (« 1. DENOMINATION »,
      « 1. QU’EST-CE QUE ») : le sommaire des notices (« 1. Qu'est-ce que… ») est ignoré.
    """
    number, dot, title = match.group(1), match.group(2), match.group(3)
    if not dot and "." not in number:
        return False
    value = tuple(int(part) for part in number.split("."))
    if value <= current:
        return False
    return len(value) > 1 or _is_upper_word(title.split()[0])


def _heading_title(title: str, next_line: str | None) -> str:
    """Recolle la suite d'un titre coupé sur deux lignes (« … DES » + « RADIOPHARMACEUTIQUES »)."""
    title = title.strip()
    if next_line is None or not title or title[-1] in ".?!:;)":
        return title
    next_line = next_line.strip()
    if (
        title.split()[-1].upper() in CONTINUATION_WORDS
        and next_line
        and len(next_line) <= MAX_CONTINUATION_CHARS
        and _is_upper_word(next_line.split()[0])
    ):
        return f"{title} {next_line}"
    return title


def split_into_sections(text: str, current: str) -> tuple[list[tuple[str, str]], str]:
    """Coupe un texte aux titres de rubriques.

    `current` est la rubrique en cours à la fin de la page précédente : une rubrique qui
    continue sur la page suivante garde donc son nom, et son numéro sert à refuser un faux
    titre plus petit. Le titre reste dans le texte de sa section, car il aide la recherche.
    """
    sections: list[tuple[str, str]] = []
    rubrique = current
    buffer: list[str] = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        match = HEADING_RE.match(line)
        if match and _accept_heading(match, _number(rubrique)):
            body = "\n".join(buffer).strip()
            if body:
                sections.append((rubrique, body))
            next_line = lines[i + 1] if i + 1 < len(lines) else None
            rubrique = f"{match.group(1)} {_heading_title(match.group(3), next_line)}"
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
    # Sans ligne de données (cadre de page, tableau d'une ligne), on garde le tableau entier :
    # chunk_document le redécoupe s'il est trop long. Rien ne disparaît.
    return pieces or [markdown]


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
                    # Une ligne de tableau seule trop longue : découpage récursif, sans rien perdre
                    subpieces = splitter.split_text(piece) if length_fn(piece) > max_len else [piece]
                    for sub in subpieces:
                        add(sub, rubrique, page_num, True)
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
