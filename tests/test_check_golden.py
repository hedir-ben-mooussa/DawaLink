import json
from pathlib import Path

import pymupdf
import pytest

from check_golden import check_file, check_lines, chunk_pdfs, distribution, index_documents, main


def _chunk(doc_id: str, num: str, page: int) -> dict:
    return {"doc_id": doc_id, "rubrique_num": num, "page": page}


# Corpus factice : un RCP (4.2 sur les pages 2-3, 4.6 page 5) et une notice (3 page 4)
DOCS = index_documents(
    [
        _chunk("paracetamol_rcp", "4.2", 2),
        _chunk("paracetamol_rcp", "4.2", 3),
        _chunk("paracetamol_rcp", "4.6", 5),
        _chunk("paracetamol_notice", "3", 4),
    ]
)


def _item(**overrides) -> dict:
    item = {
        "id": "q001",
        "question": "Posologie adulte du paracétamol ?",
        "medicament": "paracetamol",
        "expected": [
            {"doc_id": "paracetamol_rcp", "rubrique_num": "4.2"},
            {"doc_id": "paracetamol_notice", "rubrique_num": "3"},
        ],
        "reponse_attendue": "1 g par prise, 3 g par jour au maximum.",
        "page": 3,
    }
    item.update(overrides)
    return item


def _lines(*items: dict) -> list[str]:
    return [json.dumps(item, ensure_ascii=False) for item in items]


# --------------------------------------------------------------------------- index


def test_index_documents_groups_pages_by_rubrique():
    assert DOCS == {
        "paracetamol_rcp": {"4.2": {2, 3}, "4.6": {5}},
        "paracetamol_notice": {"3": {4}},
    }


def test_index_documents_normalizes_rubrique_num():
    assert index_documents([_chunk("x_rcp", "4.6.", 1)]) == {"x_rcp": {"4.6": {1}}}


# --------------------------------------------------------------------------- contrôles


def test_valid_item_has_no_error():
    assert check_lines(_lines(_item(), _item(id="q002", page=2)), DOCS) == []


def test_blank_lines_are_ignored():
    assert check_lines(["", *_lines(_item()), "   "], DOCS) == []


def test_invalid_json():
    errors = check_lines(['{"id": "q001",'], DOCS)
    assert len(errors) == 1 and "ligne 1 : JSON invalide" in errors[0]


def test_line_that_is_not_an_object():
    assert check_lines(["[1, 2]"], DOCS) == ["ligne 1 (?) : la ligne n'est pas un objet JSON"]


def test_missing_field():
    item = _item()
    del item["page"]
    assert check_lines(_lines(item), DOCS) == ["ligne 1 (q001) : champ manquant : page"]


def test_duplicate_id():
    errors = check_lines(_lines(_item(), _item()), DOCS)
    assert errors == ["ligne 2 (q001) : id déjà utilisé ligne 1"]


def test_empty_expected():
    assert check_lines(_lines(_item(expected=[])), DOCS) == [
        "ligne 1 (q001) : expected doit être une liste non vide"
    ]


def test_unknown_doc_id():
    item = _item(expected=[{"doc_id": "paracetamol_autre", "rubrique_num": "4.2"}])
    errors = check_lines(_lines(item), DOCS)
    assert errors == [
        "ligne 1 (q001) : doc_id paracetamol_autre : aucun PDF paracetamol_autre.pdf dans le corpus"
    ]


def test_unknown_rubrique_even_in_second_entry():
    item = _item(
        expected=[
            {"doc_id": "paracetamol_rcp", "rubrique_num": "4.2"},
            {"doc_id": "paracetamol_notice", "rubrique_num": "5"},
        ]
    )
    assert check_lines(_lines(item), DOCS) == ["ligne 1 (q001) : rubrique 5 absente de paracetamol_notice"]


def test_medicament_inconsistent_with_doc_id():
    errors = check_lines(_lines(_item(medicament="ibuprofene")), DOCS)
    assert errors == [
        "ligne 1 (q001) : medicament ibuprofene incohérent avec paracetamol_rcp",
        "ligne 1 (q001) : medicament ibuprofene incohérent avec paracetamol_notice",
    ]


def test_page_must_be_in_first_expected_rubrique():
    # page 4 = rubrique 3 de la notice, mais la première rubrique attendue est le RCP 4.2 (pages 2-3)
    errors = check_lines(_lines(_item(page=4)), DOCS)
    assert errors == ["ligne 1 (q001) : page 4 hors de paracetamol_rcp 4.2 (pages [2, 3])"]


def test_page_must_be_an_integer():
    errors = check_lines(_lines(_item(page="3")), DOCS)
    assert errors == ["ligne 1 (q001) : page doit être un entier : '3'"]


def test_rubrique_num_and_doc_id_are_normalized():
    item = _item(expected=[{"doc_id": "Paracetamol_RCP", "rubrique_num": "4.2."}])
    assert check_lines(_lines(item), DOCS) == []


def test_distribution_counts_first_expected_document():
    lines = _lines(
        _item(),
        _item(id="q002", expected=[{"doc_id": "paracetamol_notice", "rubrique_num": "3"}], page=4),
    )
    assert distribution(lines) == {"paracetamol": {"rcp": 1, "notice": 1}}


def test_check_file_reports_load_golden_errors(tmp_path: Path):
    # « expected » sans rubrique_num : refusé par nos contrôles ET par benchmark_chunking.load_golden
    path = tmp_path / "golden.jsonl"
    path.write_text(json.dumps(_item(expected=[{"doc_id": "paracetamol_rcp"}])) + "\n", encoding="utf-8")
    errors = check_file(path, DOCS)
    assert any("entrée de expected invalide" in e for e in errors)
    assert any("load_golden refuse le fichier" in e for e in errors)


# --------------------------------------------------------------------------- de bout en bout (petit PDF)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "4.2. Posologie et mode d'administration", fontsize=12)
    page1.insert_text((72, 96), "Adulte : 1 comprime toutes les 6 heures, 3 g par jour.", fontsize=11)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "4.3. Contre-indications", fontsize=12)
    page2.insert_text((72, 96), "Insuffisance hepatique severe et hypersensibilite.", fontsize=11)
    doc.save(raw / "paracetamol_rcp.pdf")
    doc.close()
    return raw


PAGES = [
    [("text", "4.2. Posologie et mode d'administration\nAdulte : 1 comprime toutes les 6 heures.")],
    [("text", "4.3. Contre-indications\nInsuffisance hepatique severe et hypersensibilite.")],
]


def fake_chunker(raw: Path) -> list[dict]:
    """chunk_pdfs sans PyMuPDF (détection de tableaux lente) : chaque PDF donne les pages PAGES."""
    return chunk_pdfs(raw, extractor=lambda _pdf: PAGES)


def test_chunk_pdfs_reads_rubriques_and_pages(raw_dir: Path):
    docs = index_documents(fake_chunker(raw_dir))
    assert docs == {"paracetamol_rcp": {"4.2": {1}, "4.3": {2}}}


@pytest.mark.slow
def test_chunk_pdfs_with_pymupdf(raw_dir: Path):
    docs = index_documents(chunk_pdfs(raw_dir))
    assert docs["paracetamol_rcp"]["4.2"] == {1}
    assert docs["paracetamol_rcp"]["4.3"] == {2}


@pytest.mark.slow
def test_real_golden_dataset_matches_real_pdfs(capsys):
    """Le Golden Dataset du dépôt contre les vrais PDF de data/raw (environ 1 min 20)."""
    assert main(["data/golden/golden_dataset.jsonl", "--raw-dir", "data/raw"]) == 0, capsys.readouterr().out


def _write(path: Path, *items: dict) -> Path:
    path.write_text("\n".join(_lines(*items)) + "\n", encoding="utf-8")
    return path


def test_main_ok(raw_dir: Path, tmp_path: Path, capsys):
    golden = _write(
        tmp_path / "golden.jsonl",
        _item(expected=[{"doc_id": "paracetamol_rcp", "rubrique_num": "4.3"}], page=2),
    )
    assert main([str(golden), "--raw-dir", str(raw_dir)], chunker=fake_chunker) == 0
    assert "OK : aucune erreur." in capsys.readouterr().out


def test_main_returns_1_on_error(raw_dir: Path, tmp_path: Path, capsys):
    golden = _write(
        tmp_path / "golden.jsonl",
        _item(expected=[{"doc_id": "paracetamol_rcp", "rubrique_num": "4.6"}], page=1),
    )
    assert main([str(golden), "--raw-dir", str(raw_dir)], chunker=fake_chunker) == 1
    assert "rubrique 4.6 absente de paracetamol_rcp" in capsys.readouterr().out


def test_main_missing_file(tmp_path: Path, capsys):
    assert main([str(tmp_path / "absent.jsonl")], chunker=lambda _raw: []) == 1
    assert "Fichier introuvable" in capsys.readouterr().out
