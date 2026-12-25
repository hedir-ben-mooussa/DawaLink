import uuid

import pytest
from pydantic import ValidationError

from app.models import Citation
from app.schemas import QUESTION_MAX, CitationDTO, QueryRequest, StreamChunkDTO


def test_query_request_minimal_and_normalized():
    q = QueryRequest(question="  Dose max ?  ", medicament=" Ibuprofène ", category="RCP")
    assert (q.question, q.medicament, q.category, q.session_id) == ("Dose max ?", "ibuprofene", "rcp", None)


@pytest.mark.parametrize("question", ["", "   ", "ab", "x" * (QUESTION_MAX + 1)])
def test_query_request_rejects_bad_length(question):
    with pytest.raises(ValidationError):
        QueryRequest(question=question)


def test_query_request_length_bounds_are_inclusive():
    assert QueryRequest(question="abc").question == "abc"
    assert len(QueryRequest(question="x" * QUESTION_MAX).question) == QUESTION_MAX


@pytest.mark.parametrize("medicament", ["aspirine", "doliprane", "ibu"])
def test_query_request_rejects_unknown_medicament(medicament):
    with pytest.raises(ValidationError):
        QueryRequest(question="Dose max ?", medicament=medicament)


def test_query_request_empty_medicament_means_none():
    assert QueryRequest(question="Dose max ?", medicament="").medicament is None


def test_query_request_session_id_and_extra_fields():
    sid = uuid.uuid4()
    assert QueryRequest(question="Dose ?", session_id=str(sid)).session_id == sid
    with pytest.raises(ValidationError):
        QueryRequest(question="Dose ?", session_id="pas-un-uuid")
    with pytest.raises(ValidationError):
        QueryRequest(question="Dose ?", inconnu=1)
    with pytest.raises(ValidationError):
        QueryRequest(question="Dose ?", category="resume")


def test_citation_dto_from_citation_defaults_source_and_rounds_score():
    c = Citation(1, "c", "ibuprofene_rcp", "ibuprofene", "rcp", "4.6 Grossesse", "4.6", 12, "texte", 0.123456)
    dto = CitationDTO.from_citation(c)
    assert dto.source == "ibuprofene_rcp.pdf" and dto.rerank_score == 0.1235 and dto.page == 12


def test_stream_chunk_omits_empty_fields():
    assert StreamChunkDTO(type="token", content="Bon").to_sse() == '{"type":"token","content":"Bon"}'
    with pytest.raises(ValidationError):
        StreamChunkDTO(type="inconnu")
    with pytest.raises(ValidationError):
        StreamChunkDTO(type="done", ttft_ms=-1)
