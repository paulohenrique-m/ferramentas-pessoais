"""KV cache: memória que cresce com o tamanho do contexto.

Para cada token do contexto, cada camada guarda um vetor K e um V por cabeça KV:

    bytes = 2 (K e V) x camadas x cabeças_KV x dimensão_da_cabeça x contexto x bytes_por_elemento

Modelos com GQA (grouped-query attention) têm poucas cabeças KV (4 a 8), o que reduz bastante essa conta
em relação às cabeças de atenção.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelArch:
    layers: int
    kv_heads: int
    head_dim: int
    max_context: int  # contexto máximo suportado pelo modelo


# Arquitetura dos mesmos modelos de weights.MODEL_PARAMS_B (valores dos config.json oficiais).
MODEL_ARCH: dict[str, ModelArch] = {
    "llama3.2-3b": ModelArch(28, 8, 128, 131072),
    "qwen2.5-7b": ModelArch(28, 4, 128, 32768),
    "mistral-7b": ModelArch(32, 8, 128, 32768),
    "llama3.1-8b": ModelArch(32, 8, 128, 131072),
    "qwen3-8b": ModelArch(36, 8, 128, 40960),
    "gemma2-9b": ModelArch(42, 8, 256, 8192),
    "qwen2.5-14b": ModelArch(48, 8, 128, 32768),
    "qwen3-14b": ModelArch(40, 8, 128, 40960),
    "qwen2.5-32b": ModelArch(64, 8, 128, 32768),
    "llama3.3-70b": ModelArch(80, 8, 128, 131072),
}

# Bytes por elemento de cada tipo de cache (OLLAMA_KV_CACHE_TYPE / --cache-type-k). Os quantizados
# guardam uma escala por bloco de 32: q8_0 = 34 bytes/32 elementos, q4_0 = 18 bytes/32.
KV_BYTES: dict[str, float] = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


def kv_cache_bytes(
    layers: int, kv_heads: int, head_dim: int, context: int, cache_type: str = "f16", batch: int = 1
) -> int:
    if min(layers, kv_heads, head_dim, context, batch) <= 0:
        raise ValueError("camadas, cabeças KV, dimensão, contexto e batch devem ser positivos")
    try:
        per_elem = KV_BYTES[cache_type.lower()]
    except KeyError:
        raise ValueError(f"tipo de cache desconhecido {cache_type!r}; use {', '.join(KV_BYTES)}") from None
    return round(2 * layers * kv_heads * head_dim * context * per_elem * batch)


def kv_cache_bytes_for(model: str, context: int, cache_type: str = "f16") -> int:
    try:
        a = MODEL_ARCH[model]
    except KeyError:
        raise ValueError(f"arquitetura de {model!r} desconhecida; conhecidos: {', '.join(MODEL_ARCH)}") from None
    return kv_cache_bytes(a.layers, a.kv_heads, a.head_dim, context, cache_type)
