"""Visualização de embeddings de chunks em 2D."""

from .clusters import cluster_embeddings, cluster_summary
from .plot import plot_chunks
from .projection import PCAProjector, UMAPProjector, make_projector

__all__ = [
    "PCAProjector",
    "UMAPProjector",
    "cluster_embeddings",
    "cluster_summary",
    "make_projector",
    "plot_chunks",
]
