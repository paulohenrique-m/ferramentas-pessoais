"""Memória ocupada pelos pesos: parâmetros x bits por peso da quantização.

Os valores de bits por peso (bpw) são os do arquivo GGUF *inteiro*, não do tipo puro do tensor: formatos
"K" misturam tipos (ex.: Q4_K_M guarda alguns tensores em Q6_K), então ficam acima do nome (4,89 e não 4).
São aproximações boas para decidir se o modelo cabe, com erro típico de poucos por cento.
"""

from __future__ import annotations

GIB = 1024**3

# bits por peso efetivos (média do arquivo GGUF); FP16/BF16/FP32 são exatos.
QUANT_BPW: dict[str, float] = {
    "F32": 32.0,
    "FP16": 16.0,
    "BF16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.56,
    "Q5_K_M": 5.70,
    "Q5_K_S": 5.54,
    "Q5_0": 5.5,
    "Q4_K_M": 4.89,
    "Q4_K_S": 4.67,
    "Q4_0": 4.5,
    "IQ4_XS": 4.25,
    "Q3_K_M": 3.91,
    "Q3_K_S": 3.50,
    "IQ3_M": 3.66,
    "Q2_K": 2.96,
}

# Contagem de parâmetros (em bilhões) de modelos comuns no Ollama.
MODEL_PARAMS_B: dict[str, float] = {
    "llama3.2-3b": 3.21,
    "qwen2.5-7b": 7.62,
    "mistral-7b": 7.24,
    "llama3.1-8b": 8.03,
    "qwen3-8b": 8.19,
    "gemma2-9b": 9.24,
    "qwen2.5-14b": 14.7,
    "qwen3-14b": 14.8,
    "qwen2.5-32b": 32.5,
    "llama3.3-70b": 70.6,
}


def bits_per_weight(quant: str) -> float:
    try:
        return QUANT_BPW[quant.upper()]
    except KeyError:
        raise ValueError(f"quantização desconhecida {quant!r}; disponíveis: {', '.join(QUANT_BPW)}") from None


def weights_bytes(params_b: float, quant: str) -> int:
    """Bytes dos pesos de um modelo de ``params_b`` bilhões de parâmetros na quantização ``quant``."""
    if params_b <= 0:
        raise ValueError("params_b deve ser positivo")
    return round(params_b * 1e9 * bits_per_weight(quant) / 8)


def weights_table(params_b: float, vram_gib: float | None = None) -> list[dict]:
    """Uma linha por quantização, da maior para a menor, indicando se os pesos cabem em ``vram_gib``."""
    rows = []
    for quant, bpw in sorted(QUANT_BPW.items(), key=lambda kv: -kv[1]):
        gib = weights_bytes(params_b, quant) / GIB
        rows.append(
            {
                "quant": quant,
                "bpw": bpw,
                "gib": gib,
                "fits": None if vram_gib is None else gib <= vram_gib,
            }
        )
    return rows
