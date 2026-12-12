"""MySQL e MariaDB (driver PyMySQL)."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dbq.adapters.base import Adapter


class MySQLAdapter(Adapter):
    dialect = "mysql"
    session_setup_sql = "SET SESSION TRANSACTION READ ONLY"
    # Na saída de EXPLAIN, a coluna "type" com valor ALL indica varredura completa.
    full_scan_pattern = r"\bALL\b"

    def estimated_rows(self, conn: Connection, schema: str | None) -> dict[str, int | None]:
        rows = conn.execute(
            text(
                """
                SELECT table_name AS name, table_rows AS n
                  FROM information_schema.tables
                 WHERE table_schema = COALESCE(CAST(:schema AS char), DATABASE())
                """
            ),
            {"schema": schema},
        ).all()
        return {r.name: (int(r.n) if r.n is not None else None) for r in rows}
