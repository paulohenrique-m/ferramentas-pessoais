"""Formatação da saída: tabela de texto, JSON e CSV."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

Row = dict[str, Any]
FORMATS = ("table", "json", "csv")
_MAX_CELL = 60


def format_rows(rows: Sequence[Row], columns: Sequence[str], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(list(rows), ensure_ascii=False, indent=2, default=str)
    if fmt == "csv":
        return to_csv(rows, columns)
    if fmt == "table":
        return to_table(rows, columns)
    raise ValueError(f"Formato desconhecido: {fmt}. Use {', '.join(FORMATS)}.")


def to_table(rows: Sequence[Row], columns: Sequence[str]) -> str:
    if not columns:
        return "(sem colunas)"
    cells = [[_text(row.get(c), null="NULL") for c in columns] for row in rows]
    widths = [
        min(_MAX_CELL, max([len(c)] + [len(r[i]) for r in cells])) for i, c in enumerate(columns)
    ]

    def line(values: Sequence[str]) -> str:
        return "  ".join(_fit(v, w).ljust(w) for v, w in zip(values, widths)).rstrip()

    out = [line(list(columns)), "  ".join("-" * w for w in widths)]
    out.extend(line(r) for r in cells)
    return "\n".join(out)


def to_csv(rows: Sequence[Row], columns: Sequence[str]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_text(row.get(c), null="") for c in columns])
    return buffer.getvalue().rstrip("\n")


def _text(value: Any, *, null: str) -> str:
    if value is None:
        return null
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _fit(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."
