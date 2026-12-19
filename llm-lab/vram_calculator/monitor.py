"""Lê do pc-monitor a VRAM realmente usada pelos modelos carregados no Ollama e compara com a estimativa.

O pc-monitor (../pc-monitor) expõe o último snapshot em ``/api/snapshot``. Dele sai, por modelo carregado,
``size_vram`` (bytes na GPU, informado pelo Ollama), ``context_length`` e o nome; e da GPU ``mem_used``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from .estimate import VramEstimate, estimate_vram
from .kv_cache import MODEL_ARCH
from .weights import GIB, MODEL_PARAMS_B, QUANT_BPW

MONITOR_URL = "http://127.0.0.1:8765"
DEFAULT_OLLAMA_QUANT = "Q4_K_M"  # quantização das tags sem sufixo explícito (ex.: qwen2.5:14b)


def fetch_snapshot(url: str = MONITOR_URL, timeout: float = 3.0) -> dict:
    try:
        r = httpx.get(f"{url.rstrip('/')}/api/snapshot", timeout=timeout)
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise RuntimeError(f"pc-monitor indisponível em {url} ({e}). Suba com: cd pc-monitor && uv run pc-monitor") from e
    return r.json()


def parse_ollama_name(name: str) -> tuple[str | None, str]:
    """'qwen2.5:14b-instruct-q5_K_M' -> ('qwen2.5-14b', 'Q5_K_M'). Modelo None se não for conhecido."""
    base, _, tag = name.lower().partition(":")
    size = re.match(r"\d+(?:\.\d+)?b", tag)
    key = f"{base}-{size.group(0)}" if size else base
    quant = DEFAULT_OLLAMA_QUANT
    for q in QUANT_BPW:
        if q.lower() in tag.replace("-", "_"):
            quant = q
            break
    return (key if key in MODEL_PARAMS_B and key in MODEL_ARCH else None), quant


@dataclass(frozen=True)
class Comparison:
    ollama_name: str
    estimate: VramEstimate
    measured: int  # size_vram do Ollama, em bytes
    gpu_used: int | None  # VRAM total em uso na GPU (todos os processos), se disponível

    @property
    def diff_pct(self) -> float:
        return 100 * (self.estimate.total - self.measured) / self.measured

    def format(self) -> str:
        e = self.estimate
        lines = [
            f"{self.ollama_name}  ->  {e.model} {e.quant}, contexto {e.context}",
            f"  estimado (pesos {e.weights / GIB:.2f} + KV {e.kv_cache / GIB:.2f} + buffer {e.compute / GIB:.2f})"
            f"{e.total / GIB:>8.2f} GiB",
            f"  medido pelo pc-monitor (size_vram){self.measured / GIB:>22.2f} GiB",
            f"  diferença{self.diff_pct:>+43.1f} %",
        ]
        if self.gpu_used is not None:
            lines.append(f"  (VRAM total em uso na GPU, com desktop e outros processos: {self.gpu_used / GIB:.2f} GiB)")
        return "\n".join(lines)


def compare_with_monitor(
    snapshot: dict | None = None,
    url: str = MONITOR_URL,
    cache_type: str = "f16",
    compute_gib: float | None = None,
) -> list[Comparison]:
    """Compara a estimativa com a medição de cada modelo carregado no Ollama. Ignora modelos sem preset."""
    snap = snapshot if snapshot is not None else fetch_snapshot(url)
    gpu_used = (snap.get("gpu") or {}).get("mem_used")
    out = []
    for m in (snap.get("ollama") or {}).get("models", []):
        key, quant = parse_ollama_name(m["name"])
        ctx = m.get("context_length")
        if key is None or not ctx or not m.get("size_vram"):
            continue
        kwargs = {} if compute_gib is None else {"compute_gib": compute_gib}
        est = estimate_vram(key, quant, ctx, cache_type, **kwargs)
        out.append(Comparison(m["name"], est, m["size_vram"], gpu_used))
    return out
