"""Escolhe o adaptador pelo esquema da URL e cria o engine já em modo somente-leitura."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from dbq.adapters.base import Adapter
from dbq.adapters.mysql import MySQLAdapter
from dbq.adapters.oracle import OracleAdapter
from dbq.adapters.postgres import PostgresAdapter
from dbq.adapters.sqlite import SQLiteAdapter

# esquema informado pelo usuário -> driver do SQLAlchemy
DRIVERS: dict[str, str] = {
    "postgresql": "postgresql+psycopg",
    "postgres": "postgresql+psycopg",
    "mysql": "mysql+pymysql",
    "mariadb": "mysql+pymysql",
    "oracle": "oracle+oracledb",
    "sqlite": "sqlite",
}

_ADAPTERS: dict[str, type[Adapter]] = {
    "postgresql": PostgresAdapter,
    "mysql": MySQLAdapter,
    "oracle": OracleAdapter,
    "sqlite": SQLiteAdapter,
}


def create_adapter(url: str) -> Adapter:
    parsed = make_url(url)
    scheme = parsed.drivername.split("+")[0]
    if scheme not in DRIVERS:
        supported = ", ".join(sorted(DRIVERS))
        raise ValueError(f'Banco não suportado: "{scheme}". Suportados: {supported}.')

    canonical = {"postgres": "postgresql", "mariadb": "mysql"}.get(scheme, scheme)
    adapter_cls = _ADAPTERS[canonical]

    if canonical == "sqlite":
        return adapter_cls(_sqlite_engine(parsed.database))

    engine = create_engine(parsed.set(drivername=DRIVERS[scheme]), poolclass=NullPool)
    return adapter_cls(engine)


def _sqlite_engine(database: str | None):
    if not database or database == ":memory:":
        raise ValueError("SQLite precisa de um arquivo: sqlite:///caminho/banco.db")
    path = Path(database).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo SQLite não encontrado: {path}")
    uri = f"{path.as_uri()}?mode=ro"
    return create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(uri, uri=True),
        poolclass=NullPool,
    )
