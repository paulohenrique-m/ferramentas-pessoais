"""Compara, lado a lado, as respostas de um mesmo prompt variando temperature, top_p e top_k no Ollama.

Todas as configurações usam a mesma semente: assim a diferença entre as colunas vem dos parâmetros de
sampling e não da sorte de cada sorteio. Para ver a variação "natural" de uma configuração, peça mais
amostras (``samples``): cada amostra usa uma semente diferente.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field
from typing import Sequence

import httpx

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_SEED = 42


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 40
    label: str = ""

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature não pode ser negativa")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p deve estar em (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k não pode ser negativo (0 desliga o filtro)")

    @property
    def name(self) -> str:
        return self.label or f"T={self.temperature:g} p={self.top_p:g} k={self.top_k}"

    def options(self) -> dict:
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k}


PRESETS: dict[str, SamplingConfig] = {
    "determinístico": SamplingConfig(0.0, 1.0, 1, "determinístico"),
    "equilibrado": SamplingConfig(0.7, 0.9, 40, "equilibrado"),
    "criativo": SamplingConfig(1.2, 0.95, 100, "criativo"),
}


def grid(temperatures: Sequence[float], top_ps: Sequence[float], top_ks: Sequence[int]) -> list[SamplingConfig]:
    """Todas as combinações (produto cartesiano) dos valores dados."""
    return [SamplingConfig(t, p, k) for t, p, k in itertools.product(temperatures, top_ps, top_ks)]


@dataclass
class SamplingResult:
    config: SamplingConfig
    sample: int  # 1..samples
    seed: int
    text: str = ""
    thinking: str = ""
    wall_ms: float | None = None
    completion_tokens: int | None = None
    tokens_per_s: float | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)  # espaço para dados opcionais (ex.: logprobs)


def build_body(
    model: str, prompt: str, config: SamplingConfig, seed: int, num_predict: int, think=None, logprobs: int | None = None
) -> dict:
    body = {"model": model, "prompt": prompt, "stream": False, "options": {**config.options(), "seed": seed, "num_predict": num_predict}}
    if think is not None:
        body["think"] = think
    if logprobs:
        if not 1 <= logprobs <= 20:
            raise ValueError("logprobs (top_logprobs) deve estar entre 1 e 20")
        body["logprobs"] = True
        body["top_logprobs"] = logprobs
    return body


async def _one(client: httpx.AsyncClient, sem: asyncio.Semaphore, body: dict, config: SamplingConfig, sample: int, seed: int) -> SamplingResult:
    res = SamplingResult(config, sample, seed)
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.post("/api/generate", json=body)
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as e:
            res.wall_ms = (time.perf_counter() - t0) * 1000
            res.error = f"{type(e).__name__}: {e}"
            return res
    res.wall_ms = (time.perf_counter() - t0) * 1000
    res.text = (data.get("response") or "").strip()
    res.thinking = (data.get("thinking") or "").strip()
    res.completion_tokens = data.get("eval_count")
    if data.get("eval_duration") and data.get("eval_count"):
        res.tokens_per_s = data["eval_count"] / (data["eval_duration"] / 1e9)
    res.extra = {k: data[k] for k in ("logprobs",) if k in data}
    return res


async def compare_async(
    model: str,
    prompt: str,
    configs: Sequence[SamplingConfig],
    samples: int = 1,
    seed: int = DEFAULT_SEED,
    num_predict: int = 256,
    think: str | bool | None = None,
    base_url: str = DEFAULT_URL,
    max_parallel: int | None = None,
    client: httpx.AsyncClient | None = None,
    logprobs: int | None = None,
) -> list[SamplingResult]:
    """Dispara todas as chamadas ao mesmo tempo (limitadas por ``max_parallel``) e devolve na ordem
    configuração x amostra. O Ollama pode enfileirar internamente se OLLAMA_NUM_PARALLEL for baixo.

    ``logprobs=N`` (1 a 20) pede as probabilidades dos tokens gerados e das N alternativas mais prováveis em
    cada passo; elas chegam em ``resultado.extra["logprobs"]`` (veja logprobs.py para interpretar)."""
    if not configs:
        raise ValueError("nenhuma configuração para comparar")
    if samples < 1:
        raise ValueError("samples deve ser >= 1")
    own = client is None
    client = client or httpx.AsyncClient(base_url=base_url, timeout=600)
    sem = asyncio.Semaphore(max_parallel or len(configs) * samples)
    if logprobs:  # valida antes de abrir qualquer conexão
        build_body(model, prompt, configs[0], seed, num_predict, think, logprobs)
    try:
        jobs = [
            _one(client, sem, build_body(model, prompt, cfg, seed + i, num_predict, think, logprobs), cfg, i + 1, seed + i)
            for cfg in configs
            for i in range(samples)
        ]
        return list(await asyncio.gather(*jobs))
    finally:
        if own:
            await client.aclose()


def compare(*args, **kwargs) -> list[SamplingResult]:
    """Versão síncrona de compare_async."""
    return asyncio.run(compare_async(*args, **kwargs))
