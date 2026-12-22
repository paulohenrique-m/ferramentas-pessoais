"""Métricas de retrieval. Entrada: ids dos itens recuperados, na ordem do ranking, e o conjunto de relevantes.

Os ids podem ser documentos (``kv-cache.md``) ou chunks (``kv-cache.md#2``), desde que sejam do mesmo tipo
nos dois lados. Repetições na lista recuperada (vários chunks do mesmo documento) contam uma vez só.
"""

from __future__ import annotations

from typing import Iterable, Sequence


def _dedupe(ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fração dos relevantes que aparece entre os ``k`` primeiros recuperados."""
    if k <= 0:
        raise ValueError("k deve ser positivo")
    if not relevant:
        raise ValueError("a pergunta precisa de ao menos um item relevante")
    return len(relevant & set(retrieved[:k])) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str], k: int | None = None) -> float:
    """1 / posição do primeiro relevante (0 se nenhum aparece, ou se passa de ``k``). Posição conta chunks."""
    if not relevant:
        raise ValueError("a pergunta precisa de ao menos um item relevante")
    for pos, item in enumerate(retrieved[:k] if k else retrieved, start=1):
        if item in relevant:
            return 1.0 / pos
    return 0.0


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("não há valores para a média")
    return sum(vals) / len(vals)
