"""Avalia um retriever (ou uma lista já recuperada) contra um conjunto de perguntas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from rag_core import Hit, Retriever

from .dataset import EvalQuestion
from .metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank

DEFAULT_KS = (1, 3, 5)


def hit_ids(hits: Sequence[Hit], level: str = "source") -> list[str]:
    """Ids dos chunks recuperados: 'source' (nome do arquivo) ou 'chunk' (id do chunk)."""
    if level == "source":
        return [h.chunk.source for h in hits]
    if level == "chunk":
        return [h.chunk.id for h in hits]
    raise ValueError("level deve ser 'source' ou 'chunk'")


@dataclass
class QuestionResult:
    question: str
    retrieved: list[str]
    relevant: set[str]
    recall: dict[int, float]
    rr: float
    ndcg: dict[int, float]


@dataclass
class EvalResult:
    ks: tuple[int, ...]
    rows: list[QuestionResult] = field(default_factory=list)

    @property
    def recall(self) -> dict[int, float]:
        return {k: mean(r.recall[k] for r in self.rows) for k in self.ks}

    @property
    def mrr(self) -> float:
        return mean(r.rr for r in self.rows)

    @property
    def ndcg(self) -> dict[int, float]:
        return {k: mean(r.ndcg[k] for r in self.rows) for k in self.ks}

    def summary(self) -> dict[str, float]:
        out = {f"recall@{k}": v for k, v in self.recall.items()}
        out["mrr"] = self.mrr
        out.update({f"ndcg@{k}": v for k, v in self.ndcg.items()})
        return out

    def format(self, details: bool = False) -> str:
        lines = [f"Perguntas avaliadas: {len(self.rows)}"]
        for name, value in self.summary().items():
            lines.append(f"  {name:<10}{value:>7.3f}")
        if details:
            lines.append("")
            head = "  ".join(f"R@{k}" for k in self.ks)
            nd = "  ".join(f"N@{k}" for k in self.ks)
            lines.append(f"  {head}   RR     {nd}   pergunta")
            for r in self.rows:
                cols = "  ".join(f"{r.recall[k]:>3.1f}" for k in self.ks)
                ncols = "  ".join(f"{r.ndcg[k]:>3.1f}" for k in self.ks)
                lines.append(f"  {cols}   {r.rr:.2f}   {ncols}   {r.question[:60]}")
        return "\n".join(lines)


def evaluate_retrieved(
    questions: Sequence[EvalQuestion],
    retrieved: Mapping[str, Sequence[str]],
    ks: Sequence[int] = DEFAULT_KS,
) -> EvalResult:
    """Avalia listas já recuperadas: ``retrieved[pergunta]`` = ids na ordem do ranking."""
    result = EvalResult(tuple(ks))
    for q in questions:
        try:
            ids = list(retrieved[q.question])
        except KeyError:
            raise KeyError(f"sem resultado recuperado para a pergunta: {q.question!r}") from None
        rel = q.relevant
        result.rows.append(
            QuestionResult(
                q.question,
                ids,
                rel,
                {k: recall_at_k(ids, rel, k) for k in ks},
                reciprocal_rank(ids, rel),
                {k: ndcg_at_k(ids, q.grades, k) for k in ks},
            )
        )
    return result


def evaluate(
    retriever: Retriever,
    questions: Sequence[EvalQuestion],
    ks: Sequence[int] = DEFAULT_KS,
    level: str = "source",
) -> EvalResult:
    """Roda o retriever em cada pergunta (buscando max(ks) itens) e calcula recall@k, MRR e nDCG@k."""
    depth = max(ks)
    retrieved = {q.question: hit_ids(retriever.search(q.question, depth), level) for q in questions}
    return evaluate_retrieved(questions, retrieved, ks)
