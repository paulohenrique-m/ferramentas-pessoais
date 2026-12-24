"""Gráfico de dispersão dos chunks em 2D, colorido por documento e anotado com os metadados."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from rag_core import Chunk


def plot_chunks(
    coords: np.ndarray,
    chunks: Sequence[Chunk],
    path: str | Path | None = None,
    title: str = "Embeddings dos chunks",
    axis_labels: tuple[str, str] = ("componente 1", "componente 2"),
    annotate: str = "index",
):
    """Desenha os chunks. ``annotate``: 'index' (nº do chunk no documento), 'id' (id completo) ou 'none'.

    Cada documento tem uma cor. Se ``path`` for dado, salva a figura (PNG/SVG); sempre devolve a Figure.
    """
    import matplotlib

    if path is not None:
        matplotlib.use("Agg", force=False)  # sem janela: permite gerar o gráfico em servidor/CI
    import matplotlib.pyplot as plt

    if len(coords) != len(chunks):
        raise ValueError("coords e chunks precisam ter o mesmo tamanho")
    if annotate not in {"index", "id", "none"}:
        raise ValueError("annotate deve ser 'index', 'id' ou 'none'")

    sources = list(dict.fromkeys(c.source for c in chunks))
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, src in enumerate(sources):
        idx = [j for j, c in enumerate(chunks) if c.source == src]
        ax.scatter(coords[idx, 0], coords[idx, 1], s=60, color=cmap(i % 10), label=src, alpha=0.85, edgecolors="white")
    if annotate != "none":
        for xy, c in zip(coords, chunks):
            text = c.id if annotate == "id" else "#" + c.id.rsplit("#", 1)[-1]
            ax.annotate(text, xy, xytext=(4, 4), textcoords="offset points", fontsize=7, color="#444")
    ax.set_title(title)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.grid(alpha=0.25)
    ax.legend(title="documento", fontsize=8, loc="best")
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140)
    return fig
