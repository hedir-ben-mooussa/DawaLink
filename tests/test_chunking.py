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


def _words(text: str) -> set[str]:
    return set(text.replace("|", " ").split()) - {"---"}


def test_table_without_data_row_is_kept():
    table = "| " + "Texte de toute une page imprimée dans un cadre. " * 20 + "|\n|---|"
    assert split_table(table, max_len=100) == [table]


def test_oversized_table_is_resplit_not_dropped():
    long_cell = " ".join(f"mot{i}" for i in range(400))
    table = f"| {long_cell} |\n|---|"
    chunks = chunk_document([[("table", table)]], "x_rcp.pdf", build_splitter(200, 20), max_len=200)

    assert chunks
    assert all(c["is_table"] for c in chunks)
    assert all(len(c["content"]) <= 200 for c in chunks)
    covered = set().union(*(_words(c["content"]) for c in chunks))
    assert _words(long_cell) <= covered


def test_long_single_data_row_is_resplit():
    table = "| Dose | Note |\n|---|---|\n| 1 g | " + "précaution importante " * 30 + "|"
    chunks = chunk_document([[("table", table)]], "x_rcp.pdf", build_splitter(150, 15), max_len=150)

    assert chunks and all(len(c["content"]) <= 150 for c in chunks)
    assert _words(table) <= set().union(*(_words(c["content"]) for c in chunks))


# Lignes réelles tirées des PDF de data/raw/
ADDRESSES = [
    "21 AGION ANARGYRON ST.",
    "56 ROUTE DE CHOISY",
    "37 RUE SAINT ROMAIN",
    "2 RUE DU PRESSOIR VERT",
    "31 RUE DES POISSONNIERS",
    "22 QUAI GALLIENI",
]


def test_addresses_are_not_headings():
    for line in ADDRESSES:
        sections, current = split_into_sections(f"Exploitant\n{line}\n92150 SURESNES", "6 CONTENU")
        assert current == "6 CONTENU", line
        assert [s[0] for s in sections] == ["6 CONTENU"]


def test_address_in_rcp_does_not_block_next_rubriques():
    text = (
        "7. TITULAIRE DE L’AUTORISATION DE MISE SUR LE MARCHE\nSUN PHARMA FRANCE\n"
        "31 RUE DES POISSONNIERS\n92200 NEUILLY SUR SEINE\n"
        "8. NUMERO(S) D’AUTORISATION DE MISE SUR LE MARCHE\n· 34009 269 530 2 7"
    )
    sections, _ = split_into_sections(text, "6.6 Précautions")
    assert [s[0].split()[0] for s in sections] == ["7", "8"]


def test_heading_numbers_must_increase():
    sections, current = split_into_sections(
        "6. DONNEES PHARMACEUTIQUES\nx\n1. DENOMINATION\ny", "5.3 Sécurité"
    )
    assert [s[0] for s in sections] == ["6 DONNEES PHARMACEUTIQUES"]
    assert "1. DENOMINATION" in sections[0][1]
    assert current == "6 DONNEES PHARMACEUTIQUES"


def test_notice_summary_does_not_open_rubriques():
    text = (
        "Que contient cette notice ?\n"
        "1. Qu'est-ce que DOLIPRANE 1000 mg, comprimé et dans quels cas est-il utilisé ?\n"
        "2. Quelles sont les informations à connaître avant de prendre DOLIPRANE 1000 mg, comprimé ?\n"
        "3. Comment prendre DOLIPRANE 1000 mg, comprimé ?\n"
        "4. Quels sont les effets indésirables éventuels ?\n"
        "5. Comment conserver DOLIPRANE 1000 mg, comprimé ?\n"
        "6. Contenu de l’emballage et autres informations.\n"
        "1. QU’EST-CE QUE DOLIPRANE 1000 mg, comprimé ET DANS QUELS\nCAS EST-IL UTILISE ?\n"
        "Ce médicament contient du paracétamol.\n"
        "2. QUELLES SONT LES INFORMATIONS A CONNAITRE AVANT DE\nPRENDRE DOLIPRANE 1000 mg, comprimé ?\n"
        "Ne prenez jamais DOLIPRANE.\n"
        "3. COMMENT PRENDRE DOLIPRANE 1000 mg, comprimé ?\nVeillez à toujours prendre ce médicament."
    )
    sections, current = split_into_sections(text, "0 En-tête du document")
    nums = [s[0].split()[0] for s in sections]
    assert nums == ["0", "1", "2", "3"]
    assert "6. Contenu de l’emballage" in sections[0][1]
    assert current.startswith("3 COMMENT PRENDRE")


def test_amoxicilline_advice_list_does_not_open_rubriques():
    text = (
        "6. CONTENU DE L’EMBALLAGE ET AUTRES INFORMATIONS\nCe que contient AMOXICILLINE EG.\n"
        "Conseils / éducation sanitaire\n"
        "1. Il est très important de respecter la dose d’antibiotique, le moment de la prise et la durée du\n"
        "traitement.\n"
        "2. Vous ne devez pas prendre un antibiotique à moins qu’il vous ait été spécifiquement prescrit\n"
        "5. S’il vous reste des antibiotiques à la fin de votre traitement prescrit par votre médecin, vous\n"
        "devez les rapporter à votre pharmacien."
    )
    sections, current = split_into_sections(text, "5 COMMENT CONSERVER")
    assert [s[0].split()[0] for s in sections] == ["6"]
    assert current.startswith("6 CONTENU DE L’EMBALLAGE")


def test_heading_cut_over_two_lines_is_joined():
    text = (
        "11. DOSIMETRIE\nSans objet.\n"
        "12. INSTRUCTIONS POUR LA PREPARATION DES\nRADIOPHARMACEUTIQUES\nSans objet."
    )
    _, current = split_into_sections(text, "10 DATE DE MISE A JOUR DU TEXTE")
    assert current == "12 INSTRUCTIONS POUR LA PREPARATION DES RADIOPHARMACEUTIQUES"


def test_heading_is_not_joined_with_following_name():
    text = "7. TITULAIRE DE L’AUTORISATION DE MISE SUR LE MARCHE\nMERCK SANTE S.A.S.\n37 RUE SAINT ROMAIN"
    _, current = split_into_sections(text, "6.6 Précautions")
    assert current == "7 TITULAIRE DE L’AUTORISATION DE MISE SUR LE MARCHE"
