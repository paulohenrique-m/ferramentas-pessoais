"""Oracle (driver python-oracledb, modo thin: não precisa do Instant Client).

Limitação: EXPLAIN não é suportado nesta versão. O Oracle grava o plano na
PLAN_TABLE, o que exige escrita e conflita com a sessão somente-leitura.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import Connection

from dbq.adapters.base import Adapter


class OracleAdapter(Adapter):
    dialect = "oracle"
    # Precisa ser a primeira instrução da transação, por isso não é sessão.
    txn_setup_sql = "SET TRANSACTION READ ONLY"
    full_scan_pattern = r"TABLE ACCESS FULL"

    def limit_sql(self, sql: str, n: int) -> str:
        return f"SELECT * FROM (\n{sql}\n) dbq_result FETCH FIRST {n} ROWS ONLY"

    def explain(self, sql: str) -> list[str]:
        raise NotImplementedError(
            "explain ainda não é suportado para Oracle (exige escrita em PLAN_TABLE)."
        )

    def estimated_rows(self, conn: Connection, schema: str | None) -> dict[str, int | None]:
        rows = conn.execute(
            text(
                """
                SELECT table_name AS name, num_rows AS n
                  FROM all_tables
                 WHERE owner = COALESCE(:schema, USER)
                """
            ),
            {"schema": schema},
        ).all()
        return {r.name: (int(r.n) if r.n is not None else None) for r in rows}
