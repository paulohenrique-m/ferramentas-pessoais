"""Calculadora de VRAM para LLMs locais: pesos, KV cache e comparação com a medição do pc-monitor."""

from .estimate import VramEstimate, estimate_vram
from .kv_cache import KV_BYTES, MODEL_ARCH, ModelArch, kv_cache_bytes, kv_cache_bytes_for
from .monitor import Comparison, compare_with_monitor, fetch_snapshot, parse_ollama_name
from .weights import MODEL_PARAMS_B, QUANT_BPW, bits_per_weight, weights_bytes, weights_table

__all__ = [
    "KV_BYTES",
    "MODEL_ARCH",
    "MODEL_PARAMS_B",
    "QUANT_BPW",
    "Comparison",
    "ModelArch",
    "VramEstimate",
    "bits_per_weight",
    "compare_with_monitor",
    "estimate_vram",
    "fetch_snapshot",
    "kv_cache_bytes",
    "kv_cache_bytes_for",
    "parse_ollama_name",
    "weights_bytes",
    "weights_table",
]
