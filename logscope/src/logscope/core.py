"""Núcleo do logscope: detecção de nível, normalização em templates e agrupamento.

Ideia central: trocar valores variáveis (números, UUIDs, IPs, hashes) por marcadores,
para que "User 1234 failed login" e "User 99 failed login" caiam no mesmo grupo:
"User <NUM> failed login".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Iterator

LEVELS = ("DEBUG", "INFO", "WARN", "ERROR", "FATAL")

_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL)\b", re.IGNORECASE)
_LEVEL_ALIASES = {"WARNING": "WARN", "CRITICAL": "FATAL"}

# Ordem importa: padrões mais específicos primeiro.
_TEMPLATE_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b[0-9a-fA-F]{16,}\b"), "<HEX>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"), "<TS>"),
    (re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?"), "<NUM>"),
]

# Timestamp no início da linha: removido antes de agrupar.
_LEADING_TS_RE = re.compile(r"^\s*\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?\s*")


@dataclass(frozen=True)
class LogLine:
    raw: str
    level: str | None
    message: str


def normalize_level(value: str) -> str:
    upper = value.upper()
    return _LEVEL_ALIASES.get(upper, upper)


def parse_line(raw: str) -> LogLine:
    """Interpreta uma linha. Aceita JSON por linha (campos level/severity/msg/message) e texto livre."""
    stripped = raw.rstrip("\n")
    if stripped.lstrip().startswith("{"):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            level_value = data.get("level") or data.get("severity")
            level = normalize_level(str(level_value)) if level_value else None
            message = str(data.get("msg") or data.get("message") or stripped)
            return LogLine(raw=stripped, level=level, message=message)

    body = _LEADING_TS_RE.sub("", stripped, count=1)
    match = _LEVEL_RE.search(body)
    if match:
        level = normalize_level(match.group(1))
        # Remove o nível da mensagem: ele já é parte da chave de agrupamento.
        message = (body[: match.start()] + body[match.end():]).strip()
        message = re.sub(r"\s{2,}", " ", message)
    else:
        level = None
        message = body.strip()
    return LogLine(raw=stripped, level=level, message=message)


def to_template(message: str) -> str:
    """Substitui valores variáveis por marcadores."""
    template = message
    for pattern, placeholder in _TEMPLATE_RULES:
        template = pattern.sub(placeholder, template)
    return template


@dataclass
class Group:
    level: str | None
    template: str
    count: int = 0
    first_example: str = ""
    lines: list[str] = field(default_factory=list, repr=False)


@dataclass
class Report:
    total_lines: int
    unparsed_levels: int
    groups: list[Group]


def analyze(
    lines: Iterable[str],
    *,
    min_level: str | None = None,
    pattern: re.Pattern[str] | None = None,
) -> Report:
    """Agrupa linhas por (nível, template). Filtros são aplicados antes do agrupamento."""
    min_rank = LEVELS.index(normalize_level(min_level)) if min_level else None
    groups: dict[tuple[str | None, str], Group] = {}
    total = 0
    without_level = 0

    for raw in lines:
        if not raw.strip():
            continue
        parsed = parse_line(raw)
        total += 1
        if parsed.level is None:
            without_level += 1

        if min_rank is not None:
            if parsed.level is None or parsed.level not in LEVELS or LEVELS.index(parsed.level) < min_rank:
                continue
        if pattern is not None and not pattern.search(parsed.raw):
            continue

        template = to_template(parsed.message)
        key = (parsed.level, template)
        group = groups.get(key)
        if group is None:
            group = Group(level=parsed.level, template=template, first_example=parsed.message)
            groups[key] = group
        group.count += 1

    ordered = sorted(groups.values(), key=lambda g: g.count, reverse=True)
    return Report(total_lines=total, unparsed_levels=without_level, groups=ordered)


def iter_file(path: str) -> Iterator[str]:
    with open(path, encoding="utf-8", errors="replace") as handle:
        yield from handle


def level_counts(lines: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for raw in lines:
        if raw.strip():
            counts[parse_line(raw).level or "SEM_NIVEL"] += 1
    return counts
