"""Playground de sampling: compara temperature, top_p e top_k lado a lado, com as probabilidades dos tokens."""

from .compare import PRESETS, SamplingConfig, SamplingResult, compare, compare_async, grid
from .display import format_side_by_side, to_html
from .logprobs import (
    Alt,
    TokenInfo,
    answer_tokens,
    format_all_token_probs,
    format_token_probs,
    parse_logprobs,
    summarize,
    tokens_of,
)

__all__ = [
    "PRESETS",
    "Alt",
    "SamplingConfig",
    "SamplingResult",
    "TokenInfo",
    "answer_tokens",
    "compare",
    "compare_async",
    "format_all_token_probs",
    "format_side_by_side",
    "format_token_probs",
    "grid",
    "parse_logprobs",
    "summarize",
    "to_html",
    "tokens_of",
]
