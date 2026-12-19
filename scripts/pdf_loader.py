"""Extraction des PDF (RCP et notices) au format attendu par chunking.chunk_document().

Chaque page devient une liste d'éléments ("text", texte) ou ("table", tableau Markdown),
dans l'ordre de lecture (de haut en bas). Le texte situé dans un tableau n'est pas répété
dans les éléments "text" de la page.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from chunking import PageItem

# Au-delà de cette part de la page, un tableau qui en contient un autre est un cadre
FRAME_AREA_RATIO = 0.6


def _clean_cell(cell: object) -> str:
    """Cellule → texte d'une ligne, sans '|' non échappé ; None et vide → ""."""
    if cell is None:
        return ""
    text = " ".join(str(cell).split())
    return text.replace("|", "\\|")


def table_to_markdown(rows: list[list[object]]) -> str:
    """Première ligne = en-tête, puis |---|---|, puis les autres lignes.

    Les lignes et les colonnes entièrement vides sont retirées : PyMuPDF crée souvent une
    colonne fantôme pour l'épaisseur d'une bordure.
    """
    width = max((len(row) for row in rows), default=0)
    cleaned = [[_clean_cell(c) for c in row] + [""] * (width - len(row)) for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    keep = [i for i in range(width) if any(row[i] for row in cleaned)]
    cleaned = [[row[i] for i in keep] for row in cleaned]
    width = len(keep)
    if not cleaned or not width:
        return ""
    lines = ["| " + " | ".join(cleaned[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in cleaned[1:]]
    return "\n".join(lines)


def _inside(block_rect: pymupdf.Rect, table_rects: list[pymupdf.Rect]) -> bool:
    """Un bloc de texte appartient à un tableau si plus de la moitié de sa surface y est."""
    area = block_rect.get_area()
    if area <= 0:
        return any(rect.contains(block_rect.tl) for rect in table_rects)
    return any((block_rect & rect).get_area() > 0.5 * area for rect in table_rects)


def is_layout_frame(
    rows: list[list[object]],
    rect: pymupdf.Rect,
    page_rect: pymupdf.Rect,
    other_rects: list[pymupdf.Rect],
) -> bool:
    """Vrai si un « tableau » détecté n'est qu'un cadre de mise en page.

    Les pages imprimées depuis la BDPM sont entourées d'un cadre que PyMuPDF peut prendre
    pour un tableau d'une ligne couvrant toute la page. Un vrai tableau a au moins 2 lignes
    et 2 colonnes remplies. Un grand tableau (plus de 60 % de la page) qui en contient un
    autre n'est qu'un cadre autour de ce tableau. Un tableau de posologie d'une page entière,
    lui, reste un tableau.
    """
    cells = [[_clean_cell(c) for c in row] for row in rows]
    n_rows = sum(1 for row in cells if any(row))
    width = max((len(row) for row in cells), default=0)
    n_cols = sum(1 for i in range(width) if any(i < len(row) and row[i] for row in cells))
    if n_rows < 2 or n_cols < 2:
        return True
    big = rect.get_area() > FRAME_AREA_RATIO * page_rect.get_area()
    return big and any(_inside(other, [rect]) for other in other_rects)


def _extract_page(page: pymupdf.Page) -> list[PageItem]:
    # (ordonnée du haut, ordre, élément) : on trie ensuite pour garder l'ordre de lecture
    positioned: list[tuple[float, int, PageItem]] = []
    table_rects: list[pymupdf.Rect] = []

    tables = page.find_tables().tables
    rects = [pymupdf.Rect(t.bbox) for t in tables]
    for i, table in enumerate(tables):
        rows = table.extract()
        # Un cadre de page est ignoré : son texte repasse par les blocs de texte (et les titres)
        if is_layout_frame(rows, rects[i], page.rect, rects[:i] + rects[i + 1 :]):
            continue
        markdown = table_to_markdown(rows)
        if markdown:
            rect = pymupdf.Rect(table.bbox)
            table_rects.append(rect)
            positioned.append((rect.y0, len(positioned), ("table", markdown)))

    # Blocs de texte entre deux tableaux regroupés en un seul élément "text"
    pending: list[str] = []
    pending_top = 0.0
    events: list[tuple[float, str | None]] = []
    for x0, y0, x1, y1, text, _no, block_type in page.get_text("blocks", sort=True):
        if block_type != 0 or not text.strip():
            continue
        if _inside(pymupdf.Rect(x0, y0, x1, y1), table_rects):
            continue
        events.append((y0, text.strip()))
    events += [(rect.y0, None) for rect in table_rects]
    events.sort(key=lambda e: e[0])

    for top, text in events:
        if text is None:
            if pending:
                positioned.append((pending_top, len(positioned), ("text", "\n".join(pending))))
                pending = []
            continue
        if not pending:
            pending_top = top
        pending.append(text)
    if pending:
        positioned.append((pending_top, len(positioned), ("text", "\n".join(pending))))

    positioned.sort(key=lambda p: (p[0], p[1]))
    return [item for _top, _order, item in positioned]


def extract_pdf(path: Path) -> list[list[PageItem]]:
    """Une liste d'éléments par page, pages dans l'ordre du document."""
    with pymupdf.open(path) as doc:
        return [_extract_page(page) for page in doc]
