import uuid

from chunking import (
    build_splitter,
    chunk_document,
    normalize_text,
    parse_filename,
    point_id,
    split_into_sections,
    split_table,
    text_for_embedding,
)


def test_normalize_text_removes_non_breaking_spaces_and_blank_lines():
    text = "Dose maximale : 3 g\n\n\n\npar jour"
    assert normalize_text(text) == "Dose maximale : 3 g\n\npar jour"


def test_parse_filename_gives_medicament_and_category():
    assert parse_filename("ibuprofene_rcp.pdf") == ("ibuprofene", "rcp")
    assert parse_filename("Paracetamol_Notice.pdf") == ("paracetamol", "notice")
    assert parse_filename("document.pdf") == ("document", "autre")


def test_sections_follow_headings_and_carry_over_pages():
    page1 = (
        "4.5. Interactions\nAssociation déconseillée avec les AVK.\n"
        "4.6. Fertilité, grossesse et allaitement\nÀ partir"
    )
    sections, current = split_into_sections(page1, "0 En-tête du document")
    assert [s[0] for s in sections] == [
        "4.5 Interactions",
        "4.6 Fertilité, grossesse et allaitement",
    ]
    assert current == "4.6 Fertilité, grossesse et allaitement"

    page2 = "du 6e mois, l'ibuprofène est contre-indiqué."
    sections2, _ = split_into_sections(page2, current)
    assert sections2[0][0] == "4.6 Fertilité, grossesse et allaitement"


def test_quantities_are_not_taken_for_headings():
    sections, _ = split_into_sections("2 comprimés par jour\n1 sachet le soir", "4.2 Posologie")
    assert len(sections) == 1 and sections[0][0] == "4.2 Posologie"


def test_long_table_is_split_with_header_repeated():
    table = "| Poids | Dose |\n|---|---|\n" + "\n".join(
        f"| {k} kg | {k * 15} mg |" for k in range(10, 40)
    )
    pieces = split_table(table, max_len=120)
    assert len(pieces) > 1
    assert all(p.startswith("| Poids | Dose |\n|---|---|") for p in pieces)
    assert all(len(p) <= 120 for p in pieces)


def test_chunk_document_payload_page_and_rubrique():
    pages = [
        [("text", "4.2. Posologie et mode d'administration\n" + "Adulte : 1 comprimé. " * 40)],
        [
            ("table", "| Poids | Dose |\n|---|---|\n| 20 kg | 300 mg |"),
            ("text", "4.3. Contre-indications\nInsuffisance hépatique sévère."),
        ],
    ]
    chunks = chunk_document(pages, "paracetamol_rcp.pdf", build_splitter(200, 20), max_len=200)

    assert len(chunks) >= 3
    first = chunks[0]
    expected_keys = {"doc_id", "source", "medicament", "category", "rubrique", "rubrique_num", "page"}
    assert expected_keys | {"content", "chunk_id"} <= first.keys()
    assert first["medicament"] == "paracetamol" and first["category"] == "rcp"
    assert first["rubrique_num"] == "4.2" and first["page"] == 1

    table = next(c for c in chunks if c["is_table"])
    assert table["page"] == 2 and table["rubrique_num"] == "4.2"
    assert chunks[-1]["rubrique_num"] == "4.3" and chunks[-1]["page"] == 2
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(len(c["content"]) <= 200 for c in chunks)


def test_point_id_is_a_stable_uuid():
    pid = point_id("paracetamol_rcp", 3)
    assert pid == point_id("paracetamol_rcp", 3)
    assert pid != point_id("paracetamol_rcp", 4)
    assert uuid.UUID(pid)


def test_text_for_embedding_adds_context():
    chunk = {"medicament": "ibuprofene", "rubrique": "4.6 Grossesse", "content": "Contre-indiqué."}
    assert text_for_embedding(chunk).startswith("ibuprofene — 4.6 Grossesse\n")
