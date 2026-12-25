import hashlib
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from qdrant_client import QdrantClient

import chunking
import ingest
from chunking import build_splitter, chunk_document
from ingest import ensure_collection, parse_args, run, token_length_fn, upsert_chunks

DIM = 8
COLLECTION = "test_collection"

# Qdrant local (":memory:") ignore les index de payload et le signale : attendu ici.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
PAYLOAD_KEYS = {
    "doc_id", "medicament", "category", "rubrique", "rubrique_num", "page",
    "is_table", "content", "chunk_id", "chunk_index", "ingested_at",
}  # fmt: skip


class FakeEmbedder:
    """Vecteurs déterministes et normalisés, dérivés du hash du texte."""

    dimension = DIM

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            raw = [b - 127.5 for b in digest[:DIM]]
            norm = math.sqrt(sum(x * x for x in raw))
            vectors.append([x / norm for x in raw])
        return vectors


class WordTokenizer:
    """Un token par mot : ce que l'ingestion utilise d'un tokenizer (encode), sans transformers."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [0] * len(text.split())
        return [101, *ids, 102] if add_special_tokens else ids


def hf_word_tokenizer():
    """Vrai tokenizer transformers construit en mémoire (un token par mot) : importe transformers (~1 s)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def make_chunks(n_sentences: int, source: str = "paracetamol_rcp.pdf") -> list[dict]:
    pages = [
        [("text", "4.2. Posologie et mode d'administration\n" + "Adulte : 1 comprimé. " * n_sentences)],
        [("text", "4.3. Contre-indications\nInsuffisance hépatique sévère.")],
    ]
    return chunk_document(pages, source, build_splitter(120, 10), max_len=120)


def count(client: QdrantClient, doc_id: str | None = None) -> int:
    flt = ingest.doc_filter(doc_id) if doc_id else None
    return client.count(COLLECTION, count_filter=flt, exact=True).count


@pytest.fixture
def client() -> QdrantClient:
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, COLLECTION, DIM)
    return qdrant


def test_reingesting_same_document_is_idempotent(client):
    chunks = make_chunks(40)
    assert upsert_chunks(client, COLLECTION, chunks, FakeEmbedder()) == len(chunks)
    upsert_chunks(client, COLLECTION, chunks, FakeEmbedder())
    assert count(client) == len(chunks)


def test_reingesting_with_fewer_chunks_leaves_no_orphans(client):
    long_version, short_version = make_chunks(40), make_chunks(2)
    other_doc = make_chunks(5, source="ibuprofene_rcp.pdf")
    assert len(short_version) < len(long_version)

    upsert_chunks(client, COLLECTION, long_version, FakeEmbedder())
    upsert_chunks(client, COLLECTION, other_doc, FakeEmbedder())
    upsert_chunks(client, COLLECTION, short_version, FakeEmbedder())

    assert count(client, "paracetamol_rcp") == len(short_version)
    assert count(client, "ibuprofene_rcp") == len(other_doc)


def test_payload_has_all_fields(client):
    now = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    upsert_chunks(client, COLLECTION, make_chunks(3), FakeEmbedder(), now=now)

    points, _ = client.scroll(COLLECTION, limit=100, with_vectors=True)
    for point in points:
        assert PAYLOAD_KEYS <= point.payload.keys()
        assert point.payload["ingested_at"] == "2026-12-16T12:00:00+00:00"
        assert point.id == ingest.point_id(point.payload["doc_id"], point.payload["chunk_index"])
        assert math.isclose(sum(x * x for x in point.vector), 1.0, rel_tol=1e-5)
    assert {p.payload["medicament"] for p in points} == {"paracetamol"}


def test_recreate_empties_the_collection(client):
    upsert_chunks(client, COLLECTION, make_chunks(3), FakeEmbedder())
    ensure_collection(client, COLLECTION, DIM)
    assert count(client) > 0
    ensure_collection(client, COLLECTION, DIM, recreate=True)
    assert count(client) == 0


def test_token_length_fn_ignores_special_tokens():
    assert token_length_fn(WordTokenizer())("trois mots ici") == 3


@pytest.mark.slow
def test_token_length_fn_with_a_real_transformers_tokenizer():
    assert token_length_fn(hf_word_tokenizer())("trois mots ici") == 3


def test_help_and_defaults_show_collection_and_setting(capsys):
    args = parse_args([])
    assert (args.collection, args.chunk_size, args.chunk_overlap) == (
        ingest.config.COLLECTION_NAME,
        ingest.config.CHUNK_SIZE,
        ingest.config.CHUNK_OVERLAP,
    )
    with pytest.raises(SystemExit):
        parse_args(["--help"])
    label = ingest.setting_label(args.collection, args.chunk_size, args.chunk_overlap)
    assert label in " ".join(capsys.readouterr().out.split())


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    for name in ("metformine_rcp.pdf", "paracetamol_rcp.pdf"):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "4.2. Posologie", fontsize=12)
        page.insert_text((72, 96), "Adulte : 1 comprimé matin et soir pendant le repas.", fontsize=11)
        doc.save(tmp_path / name)
        doc.close()
    (tmp_path / "broken_rcp.pdf").write_bytes(b"ceci n'est pas un PDF")
    return tmp_path


def fake_extract(path: Path) -> list[list[tuple[str, str]]]:
    """Remplace extract_pdf (détection de tableaux PyMuPDF, lente) ; un fichier non PDF échoue."""
    if not path.read_bytes().startswith(b"%PDF"):
        raise ValueError("pas un PDF")
    return [[("text", "4.2. Posologie\nAdulte : 1 comprimé matin et soir pendant le repas.")]]


@pytest.fixture
def fast_chunking(monkeypatch):
    """Découpage sans transformers ni PyMuPDF : longueurs en mots, pages factices."""
    monkeypatch.setattr(ingest, "extract_pdf", fake_extract)
    monkeypatch.setattr(
        ingest, "build_splitter", lambda size, overlap, _tok: chunking.build_splitter(size, overlap)
    )


def _boom(*_args):
    raise AssertionError("le dry-run ne doit charger ni le modèle ni Qdrant")


def test_dry_run_touches_neither_model_nor_qdrant(raw_dir, fast_chunking):
    args = parse_args(["--dry-run", "--raw-dir", str(raw_dir)])
    logs: list[str] = []
    report = run(
        args,
        tokenizer_loader=lambda _name: WordTokenizer(),
        embedder_loader=_boom,
        client_factory=_boom,
        log=logs.append,
    )
    assert report.chunks == {"metformine_rcp.pdf": 1, "paracetamol_rcp.pdf": 1}
    assert "broken_rcp.pdf" in report.errors
    assert "dry-run" in "\n".join(logs)


def test_run_ingests_and_continues_after_a_broken_pdf(raw_dir, fast_chunking):
    qdrant = QdrantClient(":memory:")
    embedder = FakeEmbedder(WordTokenizer())
    args = parse_args(
        ["--raw-dir", str(raw_dir), "--collection", COLLECTION, "--chunk-size", "64", "--chunk-overlap", "8"]
    )
    logs: list[str] = []
    report = run(
        args,
        tokenizer_loader=_boom,
        embedder_loader=lambda _name: embedder,
        client_factory=lambda: qdrant,
        log=logs.append,
    )

    assert list(report.errors) == ["broken_rcp.pdf"]
    assert count(qdrant) == sum(report.chunks.values()) == 2
    summary = "\n".join(logs)
    assert f"{COLLECTION} — 64/8" in summary
    assert "ERREUR broken_rcp.pdf" in summary


@pytest.mark.slow
def test_dry_run_end_to_end_with_real_pdfs_and_transformers_tokenizer(raw_dir):
    """Vrai extract_pdf (PyMuPDF) et vrai tokenizer transformers, construit en mémoire."""
    args = parse_args(["--dry-run", "--raw-dir", str(raw_dir)])
    report = run(args, tokenizer_loader=lambda _name: hf_word_tokenizer(), embedder_loader=_boom,
                 client_factory=_boom, log=lambda _msg: None)  # fmt: skip
    assert report.chunks == {"metformine_rcp.pdf": 1, "paracetamol_rcp.pdf": 1}
    assert "broken_rcp.pdf" in report.errors


# --------------------------------------------------------------------------- bords et chargeurs


def test_list_pdfs_single_file_by_name_or_path(raw_dir):
    assert ingest.list_pdfs(raw_dir, "paracetamol_rcp.pdf") == [raw_dir / "paracetamol_rcp.pdf"]
    assert ingest.list_pdfs(raw_dir, str(raw_dir / "metformine_rcp.pdf")) == [raw_dir / "metformine_rcp.pdf"]
    with pytest.raises(FileNotFoundError):
        ingest.list_pdfs(raw_dir, "absent.pdf")


def test_upsert_chunks_empty_or_several_documents(client):
    assert upsert_chunks(client, COLLECTION, [], FakeEmbedder()) == 0
    mixed = make_chunks(1) + make_chunks(1, source="ibuprofene_rcp.pdf")
    with pytest.raises(ValueError, match="un seul document"):
        upsert_chunks(client, COLLECTION, mixed, FakeEmbedder())


def test_parse_args_rejects_overlap_not_smaller_than_size(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--chunk-size", "64", "--chunk-overlap", "64"])
    assert "--chunk-overlap" in capsys.readouterr().err


class FakeSentenceTransformer:
    def __init__(self, name: str, dimension: int | None = 8) -> None:
        self.name, self._dimension, self.tokenizer = name, dimension, WordTokenizer()

    def get_embedding_dimension(self) -> int | None:
        return self._dimension

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        return SimpleNamespace(tolist=lambda: [[1.0, 0.0] for _ in texts])


def test_model_loaders_use_transformers_and_sentence_transformers(monkeypatch):
    """Chargeurs des vrais modèles, avec de faux modules : ni téléchargement ni import de torch."""
    auto = SimpleNamespace(from_pretrained=lambda name: ("tokenizer", name))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=auto))
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer))  # fmt: skip
    assert ingest.load_tokenizer("BAAI/bge-m3") == ("tokenizer", "BAAI/bge-m3")
    embedder = ingest.load_embedder("BAAI/bge-m3")
    assert embedder.dimension == 8 and isinstance(embedder.tokenizer, WordTokenizer)
    assert embedder.embed(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]


def test_embedder_without_dimension_is_rejected(monkeypatch):
    model = SimpleNamespace(SentenceTransformer=lambda name: FakeSentenceTransformer(name, dimension=None))
    monkeypatch.setitem(sys.modules, "sentence_transformers", model)
    with pytest.raises(ValueError, match="dimension"):
        ingest.SentenceTransformerEmbedder("x")


def test_connect_qdrant_and_main(monkeypatch, raw_dir):
    monkeypatch.setattr(ingest, "QdrantClient", lambda host, port: ("qdrant", host, port))
    assert ingest.connect_qdrant("h", 1) == ("qdrant", "h", 1)

    calls = []
    monkeypatch.setattr(
        ingest, "run", lambda args: calls.append(args) or ingest.Report("c", "s", errors={"x": "e"})
    )
    assert ingest.main(["--dry-run", "--raw-dir", str(raw_dir)]) == 1
    monkeypatch.setattr(ingest, "run", lambda args: ingest.Report("c", "s"))
    assert ingest.main([]) == 0
    assert calls[0].dry_run is True
