"""Avaliação de retrieval: recall@k e MRR."""

from .dataset import EvalQuestion, load_questions, parse_questions
from .evaluator import EvalResult, evaluate, evaluate_retrieved, hit_ids
from .metrics import mean, recall_at_k, reciprocal_rank

__all__ = [
    "EvalQuestion",
    "EvalResult",
    "evaluate",
    "evaluate_retrieved",
    "hit_ids",
    "load_questions",
    "mean",
    "parse_questions",
    "recall_at_k",
    "reciprocal_rank",
]
