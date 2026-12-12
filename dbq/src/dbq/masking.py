"""Mascaramento de colunas sensíveis na saída (sample e query).

A checagem é feita sobre o nome da coluna sem separadores e em minúsculas:
`user_email` vira `useremail`, que termina em `email`.

Limitação: o sufixo `rg` também casa com nomes como `org`. Prefira renomear
colunas ou ajustar os padrões em dbq.toml quando houver falso positivo.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

DEFAULT_PATTERNS: tuple[str, ...] = (
    r"senha|passw|pwd|token|secret|apikey|credencial|cartao|cvv",
    r"(cpf|cnpj|rg|email|telefone|phone|pin)\d*$",
)
MASK = "***"


class Masker:
    def __init__(self, extra_patterns: Iterable[str] = ()) -> None:
        self._patterns = [re.compile(p) for p in (*DEFAULT_PATTERNS, *extra_patterns)]

    def is_sensitive(self, column: str) -> bool:
        compact = re.sub(r"[^a-z0-9]", "", column.lower())
        return any(p.search(compact) for p in self._patterns)

    def mask_rows(self, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> list[dict[str, Any]]:
        hidden = {c for c in columns if self.is_sensitive(c)}
        if not hidden:
            return list(rows)
        return [
            {k: (MASK if k in hidden and v is not None else v) for k, v in row.items()} for row in rows
        ]
