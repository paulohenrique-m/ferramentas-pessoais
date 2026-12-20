import pytest

from rag_core import Chunk, Hit, VectorRetriever
from rag_debugger import debug_retrieval


def test_trace_has_score_position_and_rank():
    r = VectorRetriever.from_path("examples/docs", "hash", 400, 50)
    trace = debug_retrieval(r, "o que é top_p e temperature no sampling?", k=4)
    assert [h.rank for h in trace.hits] == [1, 2, 3, 4]
    assert trace.sources()[0] == "sampling.md"
    out = trace.format()
    assert "score" in out and "posição: sampling.md [" in out and "#1" in out


def test_trace_sorts_hits_from_any_retriever():
    chunk = lambda i: Chunk(f"d#{i}", "d.pdf", i, 0, 3, "abc")  # noqa: E731

    class Unordered:
        def search(self, query, k=5):
            return [Hit(2, 0.4, chunk(7)), Hit(1, 0.9, chunk(3))]

    trace = debug_retrieval(Unordered(), "q", 2)
    assert [h.rank for h in trace.hits] == [1, 2]
    assert "p.3" in trace.format()  # página do PDF aparece na posição


def test_empty_question_is_rejected():
    r = VectorRetriever.from_path("examples/docs", "hash")
    with pytest.raises(ValueError):
        debug_retrieval(r, "  ")
