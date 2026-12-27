"""Armazenamento SQLite das requisições capturadas pelo proxy, dos benchmarks e funções de percentil."""

import math
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

DB_PATH = Path(os.environ.get("LLM_INSPECTOR_DB", Path(__file__).parent / "data" / "requests.db"))

SCHEMA = """
create table if not exists requests (
    id                integer primary key autoincrement,
    ts                real    not null,
    path              text,
    model             text,
    status            integer,
    total_ms          real,
    ttft_ms           real,
    load_ms           real,
    prompt_tokens     integer,
    completion_tokens integer,
    tokens_per_s      real,
    tool_calls        text,
    request_body      text,
    response_text     text
)
"""

# Execuções do mini-benchmark (llm-lab/model_benchmark): um prompt fixo rodado em um modelo, com o resultado
# da checagem por regra. `batch` agrupa as linhas de uma mesma execução do benchmark.
BENCHMARK_SCHEMA = """
create table if not exists benchmark_runs (
    id                integer primary key autoincrement,
    ts                real    not null,
    batch             text    not null,
    model             text    not null,
    task_id           text    not null,
    kind              text,
    run               integer,
    prompt            text,
    response          text,
    thinking          text,
    passed            integer,
    check_detail      text,
    wall_ms           real,
    total_ms          real,
    load_ms           real,
    prompt_tokens     integer,
    completion_tokens integer,
    tokens_per_s      real,
    error             text
)
"""
BENCHMARK_COLUMNS = (
    "batch", "model", "task_id", "kind", "run", "prompt", "response", "thinking", "passed", "check_detail",
    "wall_ms", "total_ms", "load_ms", "prompt_tokens", "completion_tokens", "tokens_per_s", "error",
)


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    con.execute(BENCHMARK_SCHEMA)
    return con


def insert(record: dict) -> None:
    record = {"ts": time.time(), **record}
    cols = ", ".join(record)
    marks = ", ".join(f":{k}" for k in record)
    with closing(connect()) as con, con:
        con.execute(f"insert into requests ({cols}) values ({marks})", record)


def insert_benchmark(rows: list[dict]) -> int:
    """Grava execuções do benchmark. Cada linha precisa de batch, model e task_id; o resto é opcional."""
    now = time.time()
    params = []
    for row in rows:
        missing = [c for c in ("batch", "model", "task_id") if not row.get(c)]
        if missing:
            raise ValueError(f"linha de benchmark sem {', '.join(missing)}")
        params.append({"ts": row.get("ts", now), **{c: row.get(c) for c in BENCHMARK_COLUMNS}})
    cols = ", ".join(["ts", *BENCHMARK_COLUMNS])
    marks = ", ".join(f":{c}" for c in ["ts", *BENCHMARK_COLUMNS])
    with closing(connect()) as con, con:
        con.executemany(f"insert into benchmark_runs ({cols}) values ({marks})", params)
    return len(params)


def load_benchmark(limit: int = 20000) -> list[dict]:
    with closing(connect()) as con:
        cur = con.execute("select * from benchmark_runs order by id desc limit ?", (limit,))
        return [dict(r) for r in cur.fetchall()]


def load_rows(limit: int = 5000) -> list[dict]:
    with closing(connect()) as con:
        cur = con.execute("select * from requests order by id desc limit ?", (limit,))
        return [dict(r) for r in cur.fetchall()]


def percentile(values, p: float):
    """Percentil pelo método nearest-rank: o menor valor tal que p% dos dados são <= ele."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = max(1, math.ceil(p / 100 * len(vals)))
    return vals[k - 1]
