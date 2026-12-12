"""Validação somente-leitura de consultas.

Esta é a primeira barreira. A segunda é a sessão do próprio banco, configurada
como somente-leitura (ver adapters). Mesmo que esta validação deixe passar algo,
o banco recusa a escrita.

A validação ignora o conteúdo de strings e comentários antes de procurar
palavras proibidas. Assim `SELECT 'a;b'` é aceito, mas `SELECT 'x\\'; DROP ...`
não passa, porque o `;` fora da string é detectado.
"""

from __future__ import annotations

import re


class GuardError(ValueError):
    """Consulta recusada pela validação."""


_ALLOWED_START = frozenset({"select", "with", "show", "explain"})
_SELECTABLE = frozenset({"select", "with"})

_FORBIDDEN = (
    "insert", "update", "delete", "merge", "drop", "alter", "create", "truncate",
    "grant", "revoke", "call", "exec", "execute", "into", "lock", "copy",
    "attach", "detach", "pragma", "vacuum", "reindex", "rename", "commit",
    "rollback", "begin", "savepoint", "prepare", "deallocate", "set",
)
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN) + r")\b", re.IGNORECASE)
_FIRST_WORD_RE = re.compile(r"\s*\(?\s*([A-Za-z]+)")


def strip_code(sql: str) -> str:
    """Remove o conteúdo de strings, identificadores entre aspas e comentários.

    Substitui cada trecho removido por um espaço, para que palavras não se colem.
    Não trata barra invertida como escape: no padrão SQL ela é literal, e tratar
    de outro jeito poderia esconder código real dentro de uma string.
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            end = sql.find("\n", i)
            i = n if end == -1 else end
            out.append(" ")
            continue
        if ch == "/" and nxt == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
            continue
        if ch in "'\"`":
            i += 1
            while i < n:
                if sql[i] == ch:
                    if i + 1 < n and sql[i + 1] == ch:
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check(sql: str) -> str:
    """Valida a consulta e devolve a versão limpa, sem ponto e vírgula final.

    Levanta GuardError se a consulta não for somente-leitura.
    """
    if "/*!" in sql:
        raise GuardError("Comentários executáveis do MySQL (/*! ... */) não são permitidos.")

    code = strip_code(sql).strip()
    while code.endswith(";"):
        code = code[:-1].rstrip()

    if not code:
        raise GuardError("Consulta vazia.")
    if ";" in code:
        raise GuardError("Envie apenas uma instrução por vez (ponto e vírgula no meio da consulta).")

    match = _FIRST_WORD_RE.match(code)
    first = match.group(1).lower() if match else ""
    if first not in _ALLOWED_START:
        raise GuardError("Somente SELECT, WITH, SHOW e EXPLAIN são permitidos.")

    forbidden = _FORBIDDEN_RE.search(code)
    if forbidden:
        raise GuardError(
            f"Palavra-chave não permitida em consulta somente-leitura: {forbidden.group(1).upper()}."
        )

    cleaned = sql.strip()
    while cleaned.endswith(";") or cleaned.endswith(" ") or cleaned.endswith("\n"):
        cleaned = cleaned[:-1]
    return cleaned


def is_selectable(statement: str) -> bool:
    """True para SELECT e WITH, que podem receber LIMIT."""
    match = _FIRST_WORD_RE.match(statement)
    return bool(match) and match.group(1).lower() in _SELECTABLE
