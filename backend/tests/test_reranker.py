from fakes import KeywordCrossEncoder, payload

from app.services.reranker import Reranker
from app.services.retrieval import Candidate


def candidates():
    return [
        Candidate("a", payload("metformine_rcp", "4.4 Mises en garde", "acidose lactique")),
        Candidate("b", payload("metformine_rcp", "4.9 Surdosage", "surdosage : acidose ; surdosage massif")),
        Candidate("c", payload("metformine_rcp", "4.6 Grossesse", "pas de surdosage décrit")),
        Candidate("d", payload("metformine_rcp", "4.8 Effets indésirables", "troubles digestifs")),
    ]


def test_rerank_orders_by_score_and_keeps_top_k():
    out = Reranker(KeywordCrossEncoder("surdosage")).rerank("surdosage ?", candidates(), top_k=2)
    assert [c.id for c in out.candidates] == ["b", "c"]
    assert [c.rerank_score for c in out.candidates] == [3.0, 1.0]
    assert out.elapsed_ms >= 0


def test_rerank_ties_keep_input_order():
    out = Reranker(KeywordCrossEncoder("absent")).rerank("q", candidates(), top_k=4)
    assert [c.id for c in out.candidates] == ["a", "b", "c", "d"]


def test_rerank_pairs_question_with_rubrique_and_content():
    model = KeywordCrossEncoder("x")
    Reranker(model).rerank("Que faire ?", candidates()[:1])
    assert model.pairs == [("Que faire ?", "4.4 Mises en garde\nacidose lactique")]


def test_rerank_empty_list():
    out = Reranker(KeywordCrossEncoder("x")).rerank("q", [])
    assert out.candidates == [] and out.elapsed_ms == 0.0
