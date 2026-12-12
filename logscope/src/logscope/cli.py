"""CLI do logscope.

Exemplos:
    logscope app.log --level error --top 10
    cat app.log | logscope - --pattern "timeout"
    logscope app.log --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Iterable, Sequence, TextIO

from logscope.core import LEVELS, Report, analyze, iter_file, normalize_level


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="logscope",
        description="Agrupa linhas de log por padrão e mostra os mais frequentes.",
    )
    parser.add_argument("file", help="arquivo de log, ou '-' para ler da entrada padrão")
    parser.add_argument(
        "--level",
        type=lambda v: normalize_level(v),
        choices=LEVELS,
        help="mostra apenas linhas deste nível ou acima (ex.: error)",
    )
    parser.add_argument("--pattern", help="regex; mantém só linhas que casam com ela")
    parser.add_argument("--top", type=int, default=10, help="quantidade de grupos a mostrar (padrão: 10)")
    parser.add_argument("--json", action="store_true", help="saída em JSON")
    return parser


def read_lines(path: str, stdin: TextIO) -> Iterable[str]:
    if path == "-":
        return stdin
    return iter_file(path)


def render_text(report: Report, top: int) -> str:
    out = [f"{report.total_lines} linhas analisadas, {len(report.groups)} padrões distintos", ""]
    for index, group in enumerate(report.groups[:top], start=1):
        level = group.level or "SEM_NIVEL"
        out.append(f"{index:>3}. [{group.count:>6}] {level:<6} {group.template}")
    if not report.groups:
        out.append("Nenhuma linha correspondente.")
    return "\n".join(out)


def render_json(report: Report, top: int) -> str:
    payload = {
        "total_lines": report.total_lines,
        "groups": [
            {"level": g.level, "count": g.count, "template": g.template, "example": g.first_example}
            for g in report.groups[:top]
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main(argv: Sequence[str] | None = None, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    args = build_parser().parse_args(argv)

    try:
        pattern = re.compile(args.pattern) if args.pattern else None
    except re.error as exc:
        print(f"logscope: regex inválida: {exc}", file=sys.stderr)
        return 2

    try:
        lines = read_lines(args.file, stdin)
        report = analyze(lines, min_level=args.level, pattern=pattern)
    except FileNotFoundError:
        print(f"logscope: arquivo não encontrado: {args.file}", file=sys.stderr)
        return 1

    output = render_json(report, args.top) if args.json else render_text(report, args.top)
    stdout.write(output + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
