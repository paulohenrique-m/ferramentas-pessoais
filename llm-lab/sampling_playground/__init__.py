"""Playground de sampling: compara temperature, top_p e top_k lado a lado."""

from .compare import PRESETS, SamplingConfig, SamplingResult, compare, compare_async, grid
from .display import format_side_by_side, to_html

__all__ = [
    "PRESETS",
    "SamplingConfig",
    "SamplingResult",
    "compare",
    "compare_async",
    "format_side_by_side",
    "grid",
    "to_html",
]
