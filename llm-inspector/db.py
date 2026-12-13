"""Armazenamento SQLite das requisições capturadas pelo proxy e funções de percentil."""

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


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    return con


def insert(record: dict) -> None:
    record = {"ts": time.time(), **record}
    cols = ", ".join(record)
    marks = ", ".join(f":{k}" for k in record)
    with closing(connect()) as con, con:
        con.execute(f"insert into requests ({cols}) values ({marks})", record)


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
