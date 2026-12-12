"""SQLite: o arquivo é aberto em modo somente-leitura (mode=ro) e com query_only."""

from __future__ import annotations

from dbq.adapters.base import Adapter


class SQLiteAdapter(Adapter):
    dialect = "sqlite"
    session_setup_sql = "PRAGMA query_only = ON"
    # "SCAN tabela" sem "USING INDEX" é varredura completa.
    full_scan_pattern = r"\bSCAN\b(?![^\n]*USING)"

    def explain_sql(self, sql: str) -> str:
        return f"EXPLAIN QUERY PLAN {sql}"
