import math

import pytest

from rag_eval import compare_configs, evaluate_retrieved, format_table, load_questions, ndcg_at_k, parse_questions, to_csv


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k(["a", "b", "x"], {"a": 1, "b": 1}, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y", "z"], {"a": 1}, 3) == 0.0


def test_ndcg_binary_penalizes_late_hits():
    early = ndcg_at_k(["a", "x", "y"], {"a": 1}, 3)
    late = ndcg_at_k(["x", "y", "a"], {"a": 1}, 3)
    assert early == 1.0
    assert late == pytest.approx((1 / math.log2(4)) / 1.0)  # 0.5


def test_ndcg_graded_known_value():
    # recuperados [b, a, x]; graus a=3, b=1; ganho 2^g - 1
    dcg = 1 / math.log2(2) + 7 / math.log2(3)
    ideal = 7 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["b", "a", "x"], {"a": 3, "b": 1}, 3) == pytest.approx(dcg / ideal)
    # ganho linear dá outro número
    lin = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a", "x"], {"a": 3, "b": 1}, 3, exponential=False) == pytest.approx(lin)


def test_ndcg_ideal_order_is_one_for_graded():
    assert ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], {"a": 3, "b": 1}, 2) < 1.0


def test_ndcg_duplicates_do_not_double_count_and_k_truncates():
    assert ndcg_at_k(["a", "a", "a"], {"a": 1}, 3) == 1.0
    assert ndcg_at_k(["a", "a", "b"], {"a": 1, "b": 1}, 3) < 1.0  # o 2º 'a' ocupa posição sem render ganho
    assert ndcg_at_k(["x", "a"], {"a": 1}, 1) == 0.0  # fora do corte


def test_ndcg_validates():
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 0}, 3)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1}, 0)


def test_evaluate_retrieved_includes_ndcg():
    qs = parse_questions([{"question": "q", "relevant": {"a": 3, "b": 1}}])
    res = evaluate_retrieved(qs, {"q": ["b", "a"]}, ks=(1, 2))
    assert res.ndcg[1] == pytest.approx(1 / 7)  # só b (ganho 1) contra ideal a (ganho 7)
    assert res.ndcg[2] < 1.0
    assert "ndcg@2" in res.summary() and "N@1" in res.format(details=True)


def test_compare_configs_table():
    qs = load_questions("examples/questions.json")
    rows = compare_configs("examples/docs", qs, chunk_sizes=(200, 600), overlaps=(0, 50), embedders=("hash", "hash:64"), ks=(1, 3))
    assert len(rows) == 8
    assert {r["embedder"] for r in rows} == {"hash:512", "hash:64"}
    assert all(0 <= r["mrr"] <= 1 and 0 <= r["ndcg@3"] <= 1 for r in rows)
    small = next(r for r in rows if r["chunk_size"] == 200 and r["overlap"] == 0 and r["embedder"] == "hash:512")
    big = next(r for r in rows if r["chunk_size"] == 600 and r["overlap"] == 0 and r["embedder"] == "hash:512")
    assert small["n_chunks"] > big["n_chunks"]  # chunk menor gera mais chunks
    table = format_table(rows)
    assert "ndcg@3" in table and "*" in table
    csv_text = to_csv(rows)
    assert csv_text.splitlines()[0].startswith("embedder,chunk_size,overlap,n_chunks")
    assert len(csv_text.splitlines()) == 9


def test_compare_skips_invalid_overlap_and_rejects_empty():
    qs = load_questions("examples/questions.json")
    rows = compare_configs("examples/docs", qs, chunk_sizes=(100, 300), overlaps=(150,), ks=(1,))
    assert [r["chunk_size"] for r in rows] == [300]  # 150 >= 100 é ignorado
    with pytest.raises(ValueError):
        compare_configs("examples/docs", qs, chunk_sizes=(100,), overlaps=(100,), ks=(1,))
