"""Visualização de embeddings de chunks em 2D."""

from .plot import plot_chunks
from .projection import PCAProjector

__all__ = ["PCAProjector", "plot_chunks"]
