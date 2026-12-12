"""Cache local de metadados do schema.

Guarda só nomes de tabelas, colunas, tipos e chaves, nunca dados de linhas.
O arquivo fica em ~/.cache/dbq (ou em DBQ_CACHE_DIR) e expira após ttl_seconds.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

from dbq.model import Schema

if TYPE_CHECKING:
    from dbq.adapters.base import Adapter


def default_cache_dir(env: dict[str, str], home: Path) -> Path:
    override = env.get("DBQ_CACHE_DIR")
    return Path(override) if override else home / ".cache" / "dbq"


def cache_file(cache_dir: Path, profile: str, schema: str | None) -> Path:
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{profile}__{schema or 'default'}")
    return cache_dir / f"{key}.json"


def _read_fresh(path: Path, ttl: int, now: float) -> Schema | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if now - float(data["saved_at"]) >= ttl:
            return None
        return Schema.from_dict(data["schema"])
    except (ValueError, KeyError, TypeError):
        return None  # arquivo corrompido: ignora e recarrega


def _write(path: Path, schema: Schema, now: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"saved_at": now, "schema": schema.to_dict()}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def get_schema(
    adapter: Adapter,
    *,
    profile: str,
    schema: str | None,
    ttl: int,
    refresh: bool,
    cache_dir: Path,
    now: float | None = None,
) -> Schema:
    moment = time.time() if now is None else now
    path = cache_file(cache_dir, profile, schema)
    if ttl > 0 and not refresh:
        cached = _read_fresh(path, ttl, moment)
        if cached is not None:
            return cached
    loaded = adapter.load_schema(schema)
    if ttl > 0:
        _write(path, loaded, moment)
    return loaded
