"""Gráfico de dispersão dos chunks em 2D, colorido por documento e anotado com os metadados."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from rag_core import Chunk, Hit


def plot_chunks(
    coords: np.ndarray,
    chunks: Sequence[Chunk],
    path: str | Path | None = None,
    title: str = "Embeddings dos chunks",
    axis_labels: tuple[str, str] = ("componente 1", "componente 2"),
    annotate: str = "index",
    cluster_labels: Sequence[int] | None = None,
    query_xy: Sequence[float] | None = None,
    query_text: str = "pergunta",
    hits: Sequence[Hit] = (),
    expected_sources: Sequence[str] = (),
):
    """Desenha os chunks. ``annotate``: 'index' (nº do chunk no documento), 'id' (id completo) ou 'none'.

    A cor indica o documento; com ``cluster_labels`` a cor passa a indicar o cluster e o documento vira o
    formato do marcador. Se ``path`` for dado, salva a figura (PNG/SVG); sempre devolve a Figure.

    Para explicar uma busca: ``query_xy`` põe a pergunta (estrela) no mesmo espaço, ``hits`` circula os chunks
    recuperados com posição no ranking e score do cosseno (a medida real; a distância no 2D é só uma sombra
    dela), e ``expected_sources`` destaca com anel tracejado os chunks do documento que deveria ter vindo.
    """
    import matplotlib

    if path is not None:
        matplotlib.use("Agg", force=False)  # sem janela: permite gerar o gráfico em servidor/CI
    import matplotlib.pyplot as plt

    if len(coords) != len(chunks):
        raise ValueError("coords e chunks precisam ter o mesmo tamanho")
    if annotate not in {"index", "id", "none"}:
        raise ValueError("annotate deve ser 'index', 'id' ou 'none'")

    if cluster_labels is not None and len(cluster_labels) != len(chunks):
        raise ValueError("cluster_labels e chunks precisam ter o mesmo tamanho")

    sources = list(dict.fromkeys(c.source for c in chunks))
    cmap = plt.get_cmap("tab10")
    markers = "osD^vP*X"
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, src in enumerate(sources):
        idx = [j for j, c in enumerate(chunks) if c.source == src]
        if cluster_labels is None:
            ax.scatter(coords[idx, 0], coords[idx, 1], s=60, color=cmap(i % 10), label=src, alpha=0.85, edgecolors="white")
        else:
            colors = [cmap(int(cluster_labels[j]) % 10) for j in idx]
            ax.scatter(coords[idx, 0], coords[idx, 1], s=70, c=colors, marker=markers[i % len(markers)],
                       label=src, alpha=0.85, edgecolors="white")
    if expected_sources:
        idx = [j for j, c in enumerate(chunks) if c.source in expected_sources]
        ax.scatter(coords[idx, 0], coords[idx, 1], s=240, facecolors="none", edgecolors="#2a9d3a",
                   linestyles="--", linewidths=1.4, label="documento esperado")
    if hits:
        pos = {c.id: j for j, c in enumerate(chunks)}
        for h in hits:
            j = pos.get(h.chunk.id)
            if j is None:
                continue
            ax.scatter(*coords[j], s=330, facecolors="none", edgecolors="black", linewidths=1.6, zorder=3)
            if query_xy is not None:
                ax.plot([query_xy[0], coords[j, 0]], [query_xy[1], coords[j, 1]], color="#999", lw=0.8, ls=":", zorder=1)
            ax.annotate(f"r{h.rank} ({h.score:.2f})", coords[j], xytext=(7, -13), textcoords="offset points",
                        fontsize=8, fontweight="bold", color="black")
    if query_xy is not None:
        ax.scatter([query_xy[0]], [query_xy[1]], marker="*", s=420, color="#e63946", edgecolors="black",
                   linewidths=1, zorder=5, label="pergunta")
        ax.annotate(query_text if len(query_text) <= 50 else query_text[:49] + "…", query_xy, xytext=(10, 10),
                    textcoords="offset points", fontsize=8, color="#e63946", fontweight="bold")
    if annotate != "none":
        for xy, c in zip(coords, chunks):
            text = c.id if annotate == "id" else "#" + c.id.rsplit("#", 1)[-1]
            ax.annotate(text, xy, xytext=(4, 4), textcoords="offset points", fontsize=7, color="#444")
    ax.set_title(title)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.grid(alpha=0.25)
    handles, names = ax.get_legend_handles_labels()
    if cluster_labels is not None:
        # No modo cluster a cor é do cluster: a legenda dos documentos mostra só o formato, em cinza.
        from matplotlib.lines import Line2D

        gray = {s: Line2D([], [], marker=markers[i % len(markers)], color="#777", linestyle="", markersize=8)
                for i, s in enumerate(sources)}
        handles = [gray.get(n, h) for h, n in zip(handles, names)]
    ax.legend(handles, names, title="documento (formato); cor = cluster" if cluster_labels is not None else "documento",
              fontsize=8, loc="best")
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140)
    return fig
