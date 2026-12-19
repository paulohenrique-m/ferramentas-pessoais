"""Estimativa total de VRAM (pesos + KV cache + buffer de computação) para um modelo."""

from __future__ import annotations

from dataclasses import dataclass

from .kv_cache import MODEL_ARCH, kv_cache_bytes_for
from .weights import GIB, MODEL_PARAMS_B, weights_bytes

# Grafo de computação do llama.cpp (ativações, logits). Depende de batch e contexto; ~0,5 GiB é típico
# para modelos de 7B a 14B com n_batch=512. É o termo mais incerto da conta.
DEFAULT_COMPUTE_BUFFER_GIB = 0.5


@dataclass(frozen=True)
class VramEstimate:
    model: str
    quant: str
    context: int
    cache_type: str
    weights: int
    kv_cache: int
    compute: int

    @property
    def total(self) -> int:
        return self.weights + self.kv_cache + self.compute

    def format(self) -> str:
        rows = [("pesos", self.weights), ("KV cache", self.kv_cache), ("buffer de computação", self.compute)]
        lines = [f"{self.model} {self.quant}, contexto {self.context}, KV {self.cache_type}"]
        lines += [f"  {name:<22}{b / GIB:>8.2f} GiB" for name, b in rows]
        lines.append(f"  {'TOTAL':<22}{self.total / GIB:>8.2f} GiB")
        return "\n".join(lines)


def estimate_vram(
    model: str,
    quant: str,
    context: int,
    cache_type: str = "f16",
    compute_gib: float = DEFAULT_COMPUTE_BUFFER_GIB,
) -> VramEstimate:
    if model not in MODEL_PARAMS_B or model not in MODEL_ARCH:
        raise ValueError(f"modelo desconhecido {model!r}; conhecidos: {', '.join(MODEL_PARAMS_B)}")
    return VramEstimate(
        model=model,
        quant=quant.upper(),
        context=context,
        cache_type=cache_type.lower(),
        weights=weights_bytes(MODEL_PARAMS_B[model], quant),
        kv_cache=kv_cache_bytes_for(model, context, cache_type),
        compute=round(compute_gib * GIB),
    )
