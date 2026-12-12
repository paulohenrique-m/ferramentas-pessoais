"""Comandos da CLI. Cada função recebe dados já carregados e devolve texto."""

from __future__ import annotations

import re
from dataclasses import dataclass

from dbq.adapters.base import Adapter
from dbq.formatting import format_rows
from dbq.masking import Masker
from dbq.model import Schema, Table


@dataclass(frozen=True)
class Output:
    text: str
    note: str | None = None  # vai para stderr, para não poluir CSV/JSON


def cmd_tables(adapter: Adapter, schema: str | None, pattern: str | None, limit: int) -> Output:
    names = adapter.table_names(schema)
    if pattern:
        names = [n for n in names if pattern.lower() in n.lower()]
    if not names:
        return Output("(nenhuma tabela)")
    shown = names[:limit]
    note = None
    if len(names) > limit:
        note = f"+{len(names) - limit} tabelas. Use --filter ou --limit para ver mais."
    return Output("\n".join(shown), note)


def render_table_details(table: Table) -> str:
    header = f"Tabela: {table.name}"
    if table.estimated_rows is not None:
        header += f"  (~{table.estimated_rows} linhas estimadas)"

    fk_columns = {c for f in table.foreign_keys for c in f.columns}
    rows = []
    for column in table.columns:
        marks = []
        if column.name in table.primary_key:
            marks.append("PK")
        if column.name in fk_columns:
            marks.append("FK")
        rows.append(
            {
                "coluna": column.name,
                "tipo": column.type,
                "nulo": "sim" if column.nullable else "não",
                "padrão": column.default or "",
                "chave": ", ".join(marks),
            }
        )

    lines = [header, format_rows(rows, ["coluna", "tipo", "nulo", "padrão", "chave"], "table")]
    if table.foreign_keys:
        lines += ["", "Chaves estrangeiras:"]
        lines += [
            f"  ({', '.join(f.columns)}) -> {f.ref_table}({', '.join(f.ref_columns)})"
            for f in table.foreign_keys
        ]
    if table.indexes:
        lines += ["", "Índices:"]
        for index in table.indexes:
            prefix = "UNIQUE " if index.unique else ""
            lines.append(f"  {prefix}{index.name or '(sem nome)'} ({', '.join(index.columns)})")
    return "\n".join(lines)


def cmd_search(schema: Schema, term: str) -> Output:
    needle = term.lower()
    found: list[str] = []
    for name, table in sorted(schema.tables.items()):
        if needle in name.lower():
            found.append(f"tabela   {name}")
        for column in table.columns:
            if needle in column.name.lower():
                found.append(f"coluna   {name}.{column.name}  ({column.type})")
    if not found:
        return Output(f'Nada encontrado para "{term}".')
    return Output("\n".join(found))


def cmd_relations(schema: Schema, table_name: str) -> Output:
    table = schema.tables.get(table_name)
    if table is None:
        raise LookupError(f'Tabela "{table_name}" não encontrada.')

    lines: list[str] = []
    for fk in table.foreign_keys:
        lines.append(
            f"-> {table_name}({', '.join(fk.columns)}) aponta para {fk.ref_table}({', '.join(fk.ref_columns)})"
        )
    for other in sorted(schema.tables.values(), key=lambda t: t.name):
        for fk in other.foreign_keys:
            if fk.ref_table == table_name:
                lines.append(
                    f"<- {other.name}({', '.join(fk.columns)}) aponta para {table_name}({', '.join(fk.ref_columns)})"
                )
    return Output("\n".join(lines) if lines else "Sem relacionamentos.")


def cmd_sample(adapter: Adapter, table: str, schema: str | None, n: int, masker: Masker) -> Output:
    result = adapter.sample(table, schema, n)
    rows = masker.mask_rows(result.rows, result.columns)
    note = f"(amostra limitada a {n} linhas)" if result.truncated else None
    return Output(format_rows(rows, result.columns, "table"), note)


def cmd_query(adapter: Adapter, sql: str, limit: int, fmt: str, masker: Masker) -> Output:
    result = adapter.run(sql, limit)
    rows = masker.mask_rows(result.rows, result.columns)
    note = f"(resultado truncado em {limit} linhas; use --limit para ver mais)" if result.truncated else None
    return Output(format_rows(rows, result.columns, fmt), note)


def cmd_explain(adapter: Adapter, sql: str) -> Output:
    lines = adapter.explain(sql)
    text = "\n".join(lines)
    if adapter.has_full_scan(lines):
        text += (
            "\n\nAVISO: varredura completa detectada. A consulta lê a tabela inteira; "
            "considere um índice ou um filtro mais restrito."
        )
    return Output(text)


def cmd_diff(a: Schema, b: Schema, label_a: str, label_b: str) -> Output:
    lines = [f"Comparando {label_a} -> {label_b}"]
    only_a = sorted(set(a.tables) - set(b.tables))
    only_b = sorted(set(b.tables) - set(a.tables))
    lines += [f"- {name}  (só em {label_a})" for name in only_a]
    lines += [f"+ {name}  (só em {label_b})" for name in only_b]

    for name in sorted(set(a.tables) & set(b.tables)):
        cols_a = {c.name: c for c in a.tables[name].columns}
        cols_b = {c.name: c for c in b.tables[name].columns}
        lines += [f"- {name}.{c}  (coluna só em {label_a})" for c in sorted(set(cols_a) - set(cols_b))]
        lines += [
            f"+ {name}.{c} ({cols_b[c].type})  (coluna só em {label_b})"
            for c in sorted(set(cols_b) - set(cols_a))
        ]
        for col in sorted(set(cols_a) & set(cols_b)):
            before, after = cols_a[col], cols_b[col]
            if before.type != after.type or before.nullable != after.nullable:
                lines.append(
                    f"~ {name}.{col}: {_describe_col(before.type, before.nullable)} -> "
                    f"{_describe_col(after.type, after.nullable)}"
                )

    if len(lines) == 1:
        lines.append("Schemas idênticos (tabelas, colunas, tipos e nulidade).")
    lines.append("Obs.: chaves estrangeiras e índices não são comparados nesta versão.")
    return Output("\n".join(lines))


def _describe_col(type_name: str, nullable: bool) -> str:
    return f"{type_name} {'NULL' if nullable else 'NOT NULL'}"


def cmd_erd(schema: Schema, only_table: str | None = None) -> Output:
    tables = schema.tables
    if only_table is not None:
        if only_table not in tables:
            raise LookupError(f'Tabela "{only_table}" não encontrada.')
        keep = {only_table}
        keep.update(fk.ref_table for fk in tables[only_table].foreign_keys)
        keep.update(t.name for t in tables.values() if any(f.ref_table == only_table for f in t.foreign_keys))
    else:
        keep = set(tables)

    lines = ["erDiagram"]
    for name in sorted(keep & set(tables)):
        table = tables[name]
        fk_columns = {c for f in table.foreign_keys for c in f.columns}
        lines.append(f"    {_ident(name)} {{")
        for column in table.columns:
            marks = []
            if column.name in table.primary_key:
                marks.append("PK")
            if column.name in fk_columns:
                marks.append("FK")
            suffix = f" {','.join(marks)}" if marks else ""
            lines.append(f"        {_ident(column.type) or 'TEXT'} {_ident(column.name)}{suffix}")
        lines.append("    }")

    for name in sorted(keep & set(tables)):
        for fk in tables[name].foreign_keys:
            if fk.ref_table in keep:
                lines.append(
                    f'    {_ident(fk.ref_table)} ||--o{{ {_ident(name)} : "{",".join(fk.columns)}"'
                )
    return Output("\n".join(lines))


def _ident(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text)
