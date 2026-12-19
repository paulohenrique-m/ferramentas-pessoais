"""Calculadora de VRAM para LLMs locais: pesos do modelo por quantização."""

from .weights import MODEL_PARAMS_B, QUANT_BPW, bits_per_weight, weights_bytes, weights_table

__all__ = ["MODEL_PARAMS_B", "QUANT_BPW", "bits_per_weight", "weights_bytes", "weights_table"]
