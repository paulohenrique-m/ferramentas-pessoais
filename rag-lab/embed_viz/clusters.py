"""Agrupamento dos chunks (k-means no espaço original dos embeddings, não no 2D)."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from rag_core import Chunk


def cluster_embeddings(matrix: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Rótulo de cluster (0..k-1) de cada chunk. O agrupamento usa os vetores completos: o 2D só mostra."""
    try:
        from sklearn.cluster import KMeans
    except ImportError as e:  # pragma: no cover - depende do ambiente
        raise RuntimeError("clusters exigem scikit-learn: pip install scikit-learn") from e
    if not 1 <= k <= len(matrix):
        raise ValueError(f"k deve estar entre 1 e {len(matrix)} (número de chunks)")
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(matrix)


def cluster_summary(labels: Sequence[int], chunks: Sequence[Chunk]) -> str:
    """Composição de cada cluster por documento e pureza (fatia do documento dominante)."""
    lines = []
    for c in sorted(set(labels)):
        members = [ch.source for ch, lab in zip(chunks, labels) if lab == c]
        top, n = Counter(members).most_common(1)[0]
        mix = ", ".join(f"{s} x{m}" for s, m in Counter(members).most_common())
        lines.append(f"  cluster {c}: {len(members):>2} chunks, pureza {n / len(members):.0%} ({top})  [{mix}]")
    return "\n".join(lines)
