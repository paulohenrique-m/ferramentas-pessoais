"""Avaliação de retrieval: recall@k, MRR, nDCG@k e comparação de configurações."""

from .compare import compare_configs, format_table, to_csv
from .dataset import EvalQuestion, load_questions, parse_questions
from .evaluator import EvalResult, evaluate, evaluate_retrieved, hit_ids
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank

__all__ = [
    "EvalQuestion",
    "EvalResult",
    "compare_configs",
    "evaluate",
    "evaluate_retrieved",
    "format_table",
    "hit_ids",
    "load_questions",
    "mean",
    "ndcg_at_k",
    "parse_questions",
    "recall_at_k",
    "reciprocal_rank",
    "to_csv",
]
