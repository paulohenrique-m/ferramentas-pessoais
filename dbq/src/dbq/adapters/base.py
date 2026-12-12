"""Contrato dos adaptadores de banco.

Tudo que é igual entre bancos fica aqui (metadados via SQLAlchemy, execução,
limite, validação). Cada subclasse declara só o que muda: como deixar a sessão
somente-leitura, como aplicar LIMIT, como estimar linhas e como pedir o plano.
"""

from __future__ import annotations

import re
from abc import ABC
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from sqlalchemy import event, inspect
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import NoSuchTableError

from dbq import guard
from dbq.model import Column, ForeignKey, Index, Schema, Table


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool


class Adapter(ABC):
    dialect: str = "generic"
    # Executado em cada conexão nova, fora de qualquer transação.
    session_setup_sql: str | None = None
    # Executado como primeira instrução da transação (quando a sessão não basta).
    txn_setup_sql: str | None = None
    # Regex que indica varredura completa no plano de execução.
    full_scan_pattern: str | None = None

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        if self.session_setup_sql:
            statement = self.session_setup_sql

            def _apply(dbapi_connection: Any, _record: Any) -> None:
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute(statement)
                finally:
                    cursor.close()

            event.listen(engine, "connect", _apply)

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        with self.engine.connect() as conn:
            try:
                if self.txn_setup_sql:
                    conn.exec_driver_sql(self.txn_setup_sql)
                yield conn
            finally:
                conn.rollback()

    # --- diferenças de dialeto (sobrescritas pelos adaptadores) -------------

    def limit_sql(self, sql: str, n: int) -> str:
        # A quebra de linha evita que um "-- comentário" final engula o LIMIT.
        return f"SELECT * FROM (\n{sql}\n) AS dbq_result LIMIT {n}"

    def explain_sql(self, sql: str) -> str:
        return f"EXPLAIN {sql}"

    def estimated_rows(self, conn: Connection, schema: str | None) -> dict[str, int | None]:
        return {}

    # --- utilidades --------------------------------------------------------

    def quote(self, name: str) -> str:
        return self.engine.dialect.identifier_preparer.quote(name)

    def qualified(self, table: str, schema: str | None) -> str:
        if schema:
            return f"{self.quote(schema)}.{self.quote(table)}"
        return self.quote(table)

    # --- metadados ---------------------------------------------------------

    def table_names(self, schema: str | None = None) -> list[str]:
        with self.connect() as conn:
            return sorted(inspect(conn).get_table_names(schema=schema))

    def load_table(self, name: str, schema: str | None = None) -> Table:
        with self.connect() as conn:
            insp = inspect(conn)
            try:
                columns = insp.get_columns(name, schema=schema)
            except NoSuchTableError as exc:
                raise LookupError(f'Tabela "{name}" não encontrada.') from exc
            if not columns:
                raise LookupError(f'Tabela "{name}" não encontrada.')
            pk = insp.get_pk_constraint(name, schema=schema)
            fks = insp.get_foreign_keys(name, schema=schema)
            indexes = insp.get_indexes(name, schema=schema)
            estimated = self.estimated_rows(conn, schema).get(name)
        return _build_table(name, columns, pk, fks, indexes, estimated)

    def load_schema(self, schema: str | None = None) -> Schema:
        # Usa as versões "multi" do inspector: uma consulta de catálogo por tipo
        # de metadado, em vez de uma por tabela.
        with self.connect() as conn:
            insp = inspect(conn)
            names = insp.get_table_names(schema=schema)
            columns = _by_name(insp.get_multi_columns(schema=schema))
            pks = _by_name(insp.get_multi_pk_constraint(schema=schema))
            fks = _by_name(insp.get_multi_foreign_keys(schema=schema))
            indexes = _by_name(insp.get_multi_indexes(schema=schema))
            estimated = self.estimated_rows(conn, schema)

        tables = {
            name: _build_table(
                name,
                columns.get(name, []),
                pks.get(name, {}),
                fks.get(name, []),
                indexes.get(name, []),
                estimated.get(name),
            )
            for name in sorted(names)
        }
        return Schema(tables)

    # --- consultas ---------------------------------------------------------

    def run(self, sql: str, limit: int) -> QueryResult:
        statement = guard.check(sql)
        selectable = guard.is_selectable(statement)
        executed = self.limit_sql(statement, limit + 1) if selectable else statement

        with self.connect() as conn:
            result = conn.exec_driver_sql(executed)
            if not result.returns_rows:
                return QueryResult(columns=[], rows=[], truncated=False)
            columns = list(result.keys())
            fetched = result.fetchmany(limit + 1)

        rows = [dict(zip(columns, values)) for values in fetched[:limit]]
        return QueryResult(columns=columns, rows=rows, truncated=len(fetched) > limit)

    def sample(self, table: str, schema: str | None, n: int) -> QueryResult:
        return self.run(f"SELECT * FROM {self.qualified(table, schema)}", n)

    def explain(self, sql: str) -> list[str]:
        statement = guard.check(sql)
        if not guard.is_selectable(statement):
            raise guard.GuardError("EXPLAIN aceita apenas SELECT ou WITH.")
        with self.connect() as conn:
            rows = conn.exec_driver_sql(self.explain_sql(statement)).fetchall()
        return [" | ".join("" if v is None else str(v) for v in row) for row in rows]

    def has_full_scan(self, plan_lines: list[str]) -> bool:
        if not self.full_scan_pattern:
            return False
        return any(re.search(self.full_scan_pattern, line) for line in plan_lines)


def _by_name(multi: dict[Any, Any]) -> dict[str, Any]:
    # As chaves de get_multi_* são (schema, nome_da_tabela).
    return {key[-1]: value for key, value in multi.items()}


def _build_table(
    name: str,
    columns: list[dict[str, Any]],
    pk: dict[str, Any] | None,
    fks: list[dict[str, Any]],
    indexes: list[dict[str, Any]],
    estimated: int | None,
) -> Table:
    return Table(
        name=name,
        columns=[
            Column(
                name=c["name"],
                type=str(c["type"]),
                nullable=bool(c.get("nullable", True)),
                default=None if c.get("default") is None else str(c["default"]),
                comment=c.get("comment"),
            )
            for c in columns
        ],
        primary_key=tuple((pk or {}).get("constrained_columns") or ()),
        foreign_keys=[
            ForeignKey(
                name=f.get("name"),
                columns=tuple(f["constrained_columns"]),
                ref_table=f["referred_table"],
                ref_columns=tuple(f["referred_columns"]),
            )
            for f in fks
        ],
        indexes=[
            Index(
                name=i.get("name"),
                columns=tuple(c for c in (i.get("column_names") or []) if c),
                unique=bool(i.get("unique")),
            )
            for i in indexes
        ],
        estimated_rows=estimated,
    )
