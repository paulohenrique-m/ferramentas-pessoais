"""Gravação dos resultados: no banco do llm-inspector, se a pasta estiver ao lado; senão, em SQLite local.

O llm-inspector é carregado pelo caminho do arquivo ``db.py`` (sem instalá-lo), então o esquema da tabela
``benchmark_runs`` tem uma única fonte de verdade, a dele. O SQLite local só entra quando ele não existe e
usa um esquema equivalente (um teste garante que os dois não divergem).
"""

from __future__ import annotations

import importlib.util
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .checks import ScoredRun

LAB_DIR = Path(__file__).resolve().parents[1]
LOCAL_DB = LAB_DIR / "data" / "benchmark.db"
COLUMNS = (
    "batch", "model", "task_id", "kind", "run", "prompt", "response", "thinking", "passed", "check_detail",
    "wall_ms", "total_ms", "load_ms", "prompt_tokens", "completion_tokens", "tokens_per_s", "error",
)
LOCAL_SCHEMA = """
create table if not exists benchmark_runs (
    id integer primary key autoincrement, ts real not null, batch text not null, model text not null,
    task_id text not null, kind text, run integer, prompt text, response text, thinking text, passed integer,
    check_detail text, wall_ms real, total_ms real, load_ms real, prompt_tokens integer, completion_tokens integer,
    tokens_per_s real, error text
)
"""


def new_batch_id() -> str:
    return time.strftime("bench-%Y%m%d-%H%M%S")


def find_inspector_db_module(inspector_dir: str | Path | None = None) -> Path | None:
    """Caminho do db.py do llm-inspector (variável LLM_INSPECTOR_DIR, ou a pasta irmã), se existir."""
    base = Path(inspector_dir or os.environ.get("LLM_INSPECTOR_DIR") or LAB_DIR.parent / "llm-inspector")
    path = base / "db.py"
    return path if path.is_file() else None


def _load_inspector_db(path: Path):
    spec = importlib.util.spec_from_file_location("llm_inspector_db", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_rows(scored: list[ScoredRun], batch: str) -> list[dict]:
    rows = []
    for s in scored:
        r = s.record
        rows.append(
            {
                "batch": batch,
                "model": r.model,
                "task_id": r.task_id,
                "kind": s.task.kind if s.task else None,
                "run": r.run,
                "prompt": s.task.prompt if s.task else None,
                "response": r.response,
                "thinking": r.thinking,
                "passed": None if s.passed is None else int(s.passed),
                "check_detail": s.detail,
                "wall_ms": r.wall_ms,
                "total_ms": r.total_ms,
                "load_ms": r.load_ms,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "tokens_per_s": r.tokens_per_s,
                "error": r.error,
            }
        )
    return rows


def save_results(
    scored: list[ScoredRun],
    batch: str | None = None,
    inspector_dir: str | Path | None = None,
    local_db: str | Path | None = None,
) -> tuple[str, str, int]:
    """Grava e devolve (destino, batch, nº de linhas). Com ``local_db`` explícito, ignora o llm-inspector."""
    batch = batch or new_batch_id()
    rows = to_rows(scored, batch)
    inspector = None if local_db else find_inspector_db_module(inspector_dir)
    if inspector:
        module = _load_inspector_db(inspector)
        module.insert_benchmark(rows)
        return f"llm-inspector ({module.DB_PATH})", batch, len(rows)
    path = Path(local_db or LOCAL_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(LOCAL_SCHEMA)
        cols = ", ".join(["ts", *COLUMNS])
        marks = ", ".join(f":{c}" for c in ["ts", *COLUMNS])
        con.executemany(f"insert into benchmark_runs ({cols}) values ({marks})", [{"ts": now, **r} for r in rows])
    return f"SQLite local ({path})", batch, len(rows)
