"""PostgreSQL (driver psycopg 3)."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dbq.adapters.base import Adapter


class PostgresAdapter(Adapter):
    dialect = "postgresql"
    session_setup_sql = "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY"
    full_scan_pattern = r"Seq Scan"

    def estimated_rows(self, conn: Connection, schema: str | None) -> dict[str, int | None]:
        rows = conn.execute(
            text(
                """
                SELECT c.relname AS name, CAST(c.reltuples AS bigint) AS n
                  FROM pg_class c
                  JOIN pg_namespace ns ON ns.oid = c.relnamespace
                 WHERE ns.nspname = COALESCE(CAST(:schema AS text), 'public')
                   AND c.relkind IN ('r', 'p')
                """
            ),
            {"schema": schema},
        ).all()
        # reltuples é -1 quando a tabela nunca foi analisada: não há estimativa.
        return {r.name: (r.n if r.n is not None and r.n >= 0 else None) for r in rows}
