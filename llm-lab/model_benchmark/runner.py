"""Executa as tarefas em cada modelo do Ollama (/api/generate) e registra latência e resposta."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import httpx

from .prompts import Task

DEFAULT_URL = "http://127.0.0.1:11434"
# Temperatura 0 e semente fixa: a mesma pergunta deve dar a mesma resposta, senão não há o que comparar.
DEFAULT_OPTIONS = {"temperature": 0, "seed": 0, "num_predict": 512}


@dataclass
class RunRecord:
    model: str
    task_id: str
    run: int  # repetição (1..repeats)
    response: str = ""
    thinking: str = ""  # raciocínio separado, em modelos que o expõem (ex.: gpt-oss)
    wall_ms: float | None = None  # relógio da chamada completa (inclui rede e carga do modelo)
    total_ms: float | None = None  # total_duration reportado pelo Ollama
    load_ms: float | None = None  # tempo carregando o modelo (alto só na primeira chamada)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_s: float | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def installed_models(client: httpx.Client) -> set[str]:
    r = client.get("/api/tags")
    r.raise_for_status()
    names = set()
    for m in r.json().get("models", []):
        names.add(m["name"])
        if m["name"].endswith(":latest"):
            names.add(m["name"].removesuffix(":latest"))
    return names


def run_one(client: httpx.Client, model: str, task: Task, run: int, options: dict, think: str | bool | None) -> RunRecord:
    rec = RunRecord(model, task.id, run)
    body = {"model": model, "prompt": task.prompt, "stream": False, "options": options}
    if think is not None:
        body["think"] = think
    t0 = time.perf_counter()
    try:
        r = client.post("/api/generate", json=body)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        rec.wall_ms = (time.perf_counter() - t0) * 1000
        rec.error = f"{type(e).__name__}: {e}"
        return rec
    rec.wall_ms = (time.perf_counter() - t0) * 1000
    rec.response = (data.get("response") or "").strip()
    rec.thinking = (data.get("thinking") or "").strip()
    ns = lambda key: data[key] / 1e6 if data.get(key) is not None else None  # noqa: E731
    rec.total_ms, rec.load_ms = ns("total_duration"), ns("load_duration")
    rec.prompt_tokens, rec.completion_tokens = data.get("prompt_eval_count"), data.get("eval_count")
    if data.get("eval_duration") and data.get("eval_count"):
        rec.tokens_per_s = data["eval_count"] / (data["eval_duration"] / 1e9)
    return rec


def run_benchmark(
    models: Sequence[str],
    tasks: Sequence[Task],
    base_url: str = DEFAULT_URL,
    repeats: int = 1,
    options: dict | None = None,
    think: str | bool | None = None,
    client: httpx.Client | None = None,
    on_record: Callable[[RunRecord], None] | None = None,
) -> list[RunRecord]:
    """Roda todas as tarefas em cada modelo, um modelo por vez (evita recarregar o modelo a cada chamada).

    Modelos não instalados geram um registro com ``error`` em vez de abortar a execução inteira.
    """
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    own = client is None
    client = client or httpx.Client(base_url=base_url, timeout=600)
    records: list[RunRecord] = []
    try:
        try:
            available = installed_models(client)
        except httpx.HTTPError as e:
            raise RuntimeError(f"Ollama indisponível em {base_url} ({e}). Inicie com: ollama serve") from e
        for model in models:
            if model not in available:
                rec = RunRecord(model, "*", 0, error="modelo não instalado (ollama pull " + model + ")")
                records.append(rec)
                if on_record:
                    on_record(rec)
                continue
            for task in tasks:
                for n in range(1, repeats + 1):
                    rec = run_one(client, model, task, n, opts, think)
                    records.append(rec)
                    if on_record:
                        on_record(rec)
    finally:
        if own:
            client.close()
    return records
