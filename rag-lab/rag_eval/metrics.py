"""Métricas de retrieval. Entrada: ids dos itens recuperados, na ordem do ranking, e o conjunto de relevantes.

Os ids podem ser documentos (``kv-cache.md``) ou chunks (``kv-cache.md#2``), desde que sejam do mesmo tipo
nos dois lados. Repetições na lista recuperada (vários chunks do mesmo documento) contam uma vez só.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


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


def dcg(gains: Sequence[float]) -> float:
    """Ganho acumulado com desconto logarítmico: posição 1 vale tudo, posição 2 vale 1/log2(3), etc."""
    return sum(g / math.log2(pos + 1) for pos, g in enumerate(gains, start=1))


def ndcg_at_k(retrieved: Sequence[str], grades: Mapping[str, int], k: int, exponential: bool = True) -> float:
    """nDCG@k com relevância graduada: 1.0 = ranking ideal, 0.0 = nenhum relevante nos ``k`` primeiros.

    ``grades`` mapeia id -> grau (> 0 relevante; ausente = 0). Com ``exponential`` o ganho é 2^grau - 1, que
    valoriza muito mais um resultado muito relevante; senão o ganho é o próprio grau. Um id repetido na lista
    só rende ganho na primeira aparição (mas as repetições ocupam posição).
    """
    if k <= 0:
        raise ValueError("k deve ser positivo")
    gain = (lambda g: 2**g - 1) if exponential else (lambda g: g)
    positives = {i: g for i, g in grades.items() if g > 0}
    if not positives:
        raise ValueError("a pergunta precisa de ao menos um item relevante")
    seen: set[str] = set()
    gains = []
    for item in retrieved[:k]:
        gains.append(gain(positives.get(item, 0)) if item not in seen else 0)
        seen.add(item)
    ideal = sorted((gain(g) for g in positives.values()), reverse=True)[:k]
    return dcg(gains) / dcg(ideal)


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("não há valores para a média")
    return sum(vals) / len(vals)
