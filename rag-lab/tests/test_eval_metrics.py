import json

import pytest

from rag_core import VectorRetriever
from rag_eval import (
    evaluate,
    evaluate_retrieved,
    load_questions,
    mean,
    parse_questions,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    rel = {"a", "b"}
    assert recall_at_k(["a", "x", "b"], rel, 1) == 0.5
    assert recall_at_k(["a", "x", "b"], rel, 2) == 0.5
    assert recall_at_k(["a", "x", "b"], rel, 3) == 1.0
    assert recall_at_k(["x", "y"], rel, 5) == 0.0
    assert recall_at_k(["a", "a", "a"], {"a"}, 3) == 1.0  # repetições contam uma vez


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0
    assert reciprocal_rank(["x", "y", "a"], {"a"}, k=2) == 0.0  # fora do corte
    assert reciprocal_rank(["x", "a", "b"], {"a", "b"}) == 0.5  # só o primeiro relevante conta


def test_metrics_validate_input():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 3)
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], set())
    with pytest.raises(ValueError):
        mean([])


def test_parse_questions_binary_and_graded():
    qs = parse_questions(
        [{"question": "q1", "relevant": ["a", "b"]}, {"question": "q2", "relevant": {"a": 3, "b": 0}}]
    )
    assert qs[0].grades == {"a": 1, "b": 1}
    assert qs[1].relevant == {"a"}  # grau 0 não é relevante
    with pytest.raises(ValueError):
        parse_questions([{"question": "q", "relevant": []}])
    with pytest.raises(ValueError):
        parse_questions([{"pergunta": "q"}])
    with pytest.raises(ValueError):
        parse_questions([])


def test_evaluate_retrieved_known_numbers():
    qs = parse_questions([{"question": "q1", "relevant": ["a"]}, {"question": "q2", "relevant": ["b"]}])
    res = evaluate_retrieved(qs, {"q1": ["a", "x"], "q2": ["x", "y", "b"]}, ks=(1, 3))
    assert res.recall == {1: 0.5, 3: 1.0}
    assert res.mrr == pytest.approx((1 + 1 / 3) / 2)
    assert "recall@3" in res.format() and "q2" in res.format(details=True)
    with pytest.raises(KeyError):
        evaluate_retrieved(qs, {"q1": ["a"]})


def test_evaluate_on_example_corpus():
    r = VectorRetriever.from_path("examples/docs", "hash", 400, 50)
    res = evaluate(r, load_questions("examples/questions.json"), ks=(1, 3, 5))
    s = res.summary()
    assert 0 <= s["recall@1"] <= s["recall@3"] <= s["recall@5"] <= 1  # recall nunca diminui com k
    assert s["recall@5"] > 0.7 and s["mrr"] > 0.5  # o corpus de exemplo é fácil para o retriever lexical


def test_chunk_level_evaluation(tmp_path):
    r = VectorRetriever.from_path("examples/docs", "hash", 400, 50)
    top = r.search("quanta memória o KV cache usa?", 1)[0].chunk.id
    q = parse_questions([{"question": "quanta memória o KV cache usa?", "relevant": [top]}])
    assert evaluate(r, q, ks=(1,), level="chunk").mrr == 1.0
    with pytest.raises(ValueError):
        evaluate(r, q, level="paragrafo")
    f = tmp_path / "q.json"
    f.write_text(json.dumps([{"question": "x", "relevant": ["a.md"]}]), encoding="utf-8")
    assert load_questions(f)[0].relevant == {"a.md"}
