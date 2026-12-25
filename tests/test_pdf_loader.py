from pathlib import Path

import pymupdf
import pytest

import pdf_loader
from chunking import build_splitter, chunk_document
from pdf_loader import _extract_page, extract_pdf, is_layout_frame, table_to_markdown

TABLE = [["Poids", "Dose"], ["20 kg", "300 mg"], ["40 kg", "600 mg"]]

# Les tests qui passent par page.find_tables() (détection de tableaux de PyMuPDF : ~1,5 s au premier
# appel, 0,2 à 0,4 s ensuite) sont marqués « slow ». La logique de _extract_page est testée vite,
# plus bas, avec une fausse page.
slow = pytest.mark.slow


def _draw_table(page: pymupdf.Page, x0: float, y0: float, rows: list[list[str]]) -> None:
    col_w, row_h = 150, 24
    n_rows, n_cols = len(rows), len(rows[0])
    for r in range(n_rows + 1):
        page.draw_line((x0, y0 + r * row_h), (x0 + n_cols * col_w, y0 + r * row_h))
    for c in range(n_cols + 1):
        page.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + n_rows * row_h))
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            page.insert_text((x0 + c * col_w + 6, y0 + r * row_h + 16), cell, fontsize=11)


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "4.2. Posologie et mode d'administration", fontsize=12)
    page1.insert_text((72, 96), "Adulte : 1 comprimé toutes les 6 heures.", fontsize=11)
    _draw_table(page1, 72, 130, TABLE)
    page1.insert_text((72, 260), "Ne pas dépasser 3 g par jour.", fontsize=11)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "4.3. Contre-indications", fontsize=12)
    page2.insert_text((72, 96), "Insuffisance hépatique sévère.", fontsize=11)
    path = tmp_path / "paracetamol_rcp.pdf"
    doc.save(path)
    doc.close()
    return path


@slow
def test_extract_pdf_returns_page_items_in_order(sample_pdf: Path):
    pages = extract_pdf(sample_pdf)

    assert len(pages) == 2
    for items in pages:
        assert items
        for kind, content in items:
            assert kind in {"text", "table"}
            assert isinstance(content, str) and content
    assert [kind for kind, _ in pages[0]] == ["text", "table", "text"]
    assert pages[0][0][1].startswith("4.2. Posologie")
    assert "3 g par jour" in pages[0][2][1]
    assert pages[1] == [("text", "4.3. Contre-indications\nInsuffisance hépatique sévère.")]


@slow
def test_table_is_markdown_and_not_repeated_in_text(sample_pdf: Path):
    page1 = extract_pdf(sample_pdf)[0]
    tables = [content for kind, content in page1 if kind == "table"]

    assert tables == ["| Poids | Dose |\n|---|---|\n| 20 kg | 300 mg |\n| 40 kg | 600 mg |"]
    page_text = "\n".join(content for kind, content in page1 if kind == "text")
    assert "300 mg" not in page_text and "Poids" not in page_text


def test_table_cells_are_cleaned():
    rows = [["Dose", None, "Note"], ["1 g\npar prise", "", "a|b"], ["2 g", "max", None]]
    assert table_to_markdown(rows) == (
        "| Dose |  | Note |\n|---|---|---|\n| 1 g par prise |  | a\\|b |\n| 2 g | max |  |"
    )


def test_empty_rows_and_columns_are_dropped():
    rows = [["Poids", "", "Dose"], [None, None, None], ["20 kg", None, "300 mg"]]
    assert table_to_markdown(rows) == "| Poids | Dose |\n|---|---|\n| 20 kg | 300 mg |"


def test_empty_table_gives_empty_string():
    assert table_to_markdown([[None, ""], []]) == ""


@slow
def test_extract_then_chunk_keeps_rubrique(sample_pdf: Path):
    pages = extract_pdf(sample_pdf)
    chunks = chunk_document(pages, sample_pdf.name, build_splitter(200, 20), max_len=200)

    first = chunks[0]
    assert first["rubrique_num"] == "4.2" and first["page"] == 1
    assert first["medicament"] == "paracetamol" and first["category"] == "rcp"
    table = next(c for c in chunks if c["is_table"])
    assert table["rubrique_num"] == "4.2" and table["page"] == 1
    assert chunks[-1]["rubrique_num"] == "4.3" and chunks[-1]["page"] == 2


@pytest.fixture
def framed_pdf(tmp_path: Path) -> Path:
    """Page imprimée depuis la BDPM : un cadre (1 ligne, 3 colonnes) entoure tout le texte."""
    doc = pymupdf.open()
    page = doc.new_page()
    frame = pymupdf.Rect(28, 47, 567, 794)
    page.draw_rect(frame)
    page.draw_line((40, 47), (40, 794))
    page.draw_line((555, 47), (555, 794))
    page.insert_text((72, 80), "4.2. Posologie et mode d'administration", fontsize=12)
    page.insert_text((72, 104), "Adulte : 1 comprimé toutes les 6 heures.", fontsize=11)
    page.insert_text((72, 140), "4.3. Contre-indications", fontsize=12)
    page.insert_text((72, 164), "Insuffisance hépatique sévère.", fontsize=11)
    path = tmp_path / "paracetamol_rcp.pdf"
    doc.save(path)
    doc.close()
    return path


@slow
def test_page_frame_is_not_a_table(framed_pdf: Path):
    (items,) = extract_pdf(framed_pdf)

    assert [kind for kind, _ in items] == ["text"]
    text = items[0][1]
    assert "4.2. Posologie et mode d'administration" in text
    assert "4.3. Contre-indications" in text


@slow
def test_one_row_table_is_not_a_table(tmp_path: Path):
    doc = pymupdf.open()
    page = doc.new_page()
    _draw_table(page, 72, 130, [["Dose maximale", "4 g par jour"]])
    path = tmp_path / "x_rcp.pdf"
    doc.save(path)
    doc.close()

    (items,) = extract_pdf(path)
    assert all(kind == "text" for kind, _ in items)
    assert "4 g par jour" in "\n".join(content for _, content in items)


PAGE = pymupdf.Rect(0, 0, 595, 842)


def test_is_layout_frame_rules():
    big = pymupdf.Rect(28, 47, 567, 794)
    inner = pymupdf.Rect(55, 80, 540, 600)
    small = pymupdf.Rect(72, 130, 372, 202)
    # cadre BDPM vu par PyMuPDF 1.28 : 1 ligne, 3 colonnes dont une seule remplie
    assert is_layout_frame([["", "Toute la page…", ""]], big, PAGE, [])
    # plusieurs lignes mais une seule colonne remplie
    assert is_layout_frame([["a", ""], ["b", None]], small, PAGE, [])
    # grand cadre qui contient un vrai tableau
    assert is_layout_frame([["a", "b"], ["c", "d"]], big, PAGE, [inner])
    # vrais tableaux : petit, ou grand tableau de posologie d'une page entière
    assert not is_layout_frame(TABLE, small, PAGE, [])
    assert not is_layout_frame(TABLE, big, PAGE, [])


# --------------------------------------------------------------------------- fausse page (rapide)


class FakeTable:
    def __init__(self, bbox: tuple[float, float, float, float], rows: list[list[object]]) -> None:
        self.bbox, self._rows = bbox, rows

    def extract(self) -> list[list[object]]:
        return self._rows


class FakePage:
    """Imite ce que _extract_page lit d'une page PyMuPDF : rect, find_tables(), get_text("blocks")."""

    def __init__(self, tables: list[FakeTable], blocks: list[tuple]) -> None:
        self.rect = PAGE
        self._tables, self._blocks = tables, blocks

    def find_tables(self):
        return type("Finder", (), {"tables": self._tables})()

    def get_text(self, kind: str, sort: bool = False) -> list[tuple]:
        assert (kind, sort) == ("blocks", True)
        return self._blocks


def _block(
    y0: float, text: str, block_type: int = 0, x0: float = 72, x1: float = 400, y1: float | None = None
):
    return (x0, y0, x1, y0 + 14 if y1 is None else y1, text, 0, block_type)


def test_extract_page_orders_text_and_tables_and_drops_table_text():
    table = FakeTable((72, 130, 372, 202), TABLE)
    blocks = [
        _block(72, "4.2. Posologie et mode d'administration"),
        _block(96, "Adulte : 1 comprimé toutes les 6 heures."),
        _block(140, "Poids Dose"),  # texte du tableau : déjà dans le Markdown
        _block(260, "Ne pas dépasser 3 g par jour."),
    ]
    items = _extract_page(FakePage([table], blocks))
    assert [kind for kind, _ in items] == ["text", "table", "text"]
    assert items[0][1] == "4.2. Posologie et mode d'administration\nAdulte : 1 comprimé toutes les 6 heures."
    assert items[1][1] == table_to_markdown(TABLE)
    assert items[2][1] == "Ne pas dépasser 3 g par jour."


def test_extract_page_ignores_layout_frame_images_and_blank_blocks():
    frame = FakeTable((28, 47, 567, 794), [["", "Toute la page", ""]])
    blocks = [
        _block(80, "4.3. Contre-indications"),
        _block(100, "   "),  # bloc vide
        _block(120, "<image>", block_type=1),  # image
        _block(140, "Insuffisance hépatique sévère."),
    ]
    assert _extract_page(FakePage([frame], blocks)) == [
        ("text", "4.3. Contre-indications\nInsuffisance hépatique sévère.")
    ]


def test_extract_page_zero_area_block_belongs_to_table_by_its_corner():
    table = FakeTable((72, 130, 372, 202), TABLE)
    flat = _block(150, "trait", x0=100, x1=100, y1=150)  # surface nulle, coin dans le tableau
    assert _extract_page(FakePage([table], [flat])) == [("table", table_to_markdown(TABLE))]


def test_extract_pdf_reads_every_page(tmp_path: Path, monkeypatch):
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    path = tmp_path / "x_rcp.pdf"
    doc.save(path)
    doc.close()
    monkeypatch.setattr(pdf_loader, "_extract_page", lambda page: [("text", f"page {page.number + 1}")])
    assert extract_pdf(path) == [[("text", "page 1")], [("text", "page 2")]]
