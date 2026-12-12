"""CLI do dbq."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TextIO

from sqlalchemy.exc import SQLAlchemyError

from dbq.adapters.base import Adapter
from dbq.adapters.registry import create_adapter
from dbq.cache import default_cache_dir, get_schema
from dbq.commands import (
    Output,
    cmd_diff,
    cmd_erd,
    cmd_explain,
    cmd_query,
    cmd_relations,
    cmd_sample,
    cmd_search,
    cmd_tables,
    render_table_details,
)
from dbq.config import Config, load_config, resolve_url
from dbq.formatting import FORMATS
from dbq.masking import Masker
from dbq.model import Schema


def _add_common(target: argparse.ArgumentParser, *, suppress: bool) -> None:
    # Nos subcomandos, SUPPRESS evita que o padrão sobrescreva a opção dada antes do comando.
    default = argparse.SUPPRESS if suppress else None
    target.add_argument("--profile", default=default, help="perfil do dbq.toml (sem perfil, usa DATABASE_URL)")
    target.add_argument("--schema", default=default, help="schema a inspecionar (padrão: o do banco)")
    target.add_argument(
        "--refresh", action="store_true", default=argparse.SUPPRESS if suppress else False,
        help="ignora o cache de metadados",
    )
    target.add_argument("--config", type=Path, default=default, help="caminho do dbq.toml")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    _add_common(common, suppress=True)

    parser = argparse.ArgumentParser(
        prog="dbq",
        description="Consulta somente-leitura a bancos PostgreSQL, MySQL/MariaDB, Oracle e SQLite.",
    )
    _add_common(parser, suppress=False)
    sub = parser.add_subparsers(dest="command", required=True, metavar="comando")

    tables = sub.add_parser("tables", parents=[common], help="lista tabelas")
    tables.add_argument("--filter", dest="pattern", help="mostra só nomes que contêm este texto")
    tables.add_argument("--limit", type=int, default=50)

    describe = sub.add_parser("describe", parents=[common], help="colunas, chaves, índices e estimativa")
    describe.add_argument("table")

    search = sub.add_parser("search", parents=[common], help="procura tabelas e colunas pelo nome")
    search.add_argument("term")

    relations = sub.add_parser("relations", parents=[common], help="chaves estrangeiras de entrada e saída")
    relations.add_argument("table")

    sample = sub.add_parser("sample", parents=[common], help="amostra de linhas, com mascaramento")
    sample.add_argument("table")
    sample.add_argument("--n", type=int, default=5)

    query = sub.add_parser("query", parents=[common], help="executa uma consulta de leitura")
    query.add_argument("sql")
    query.add_argument("--limit", type=int, default=100)
    query.add_argument("--format", choices=FORMATS, default="table")

    explain = sub.add_parser("explain", parents=[common], help="plano de execução de um SELECT")
    explain.add_argument("sql")

    diff = sub.add_parser("diff", parents=[common], help="compara o schema de dois perfis")
    diff.add_argument("profile_a")
    diff.add_argument("profile_b")

    erd = sub.add_parser("erd", parents=[common], help="diagrama ER em Mermaid")
    erd.add_argument("--table", help="inclui só esta tabela e seus vizinhos por chave estrangeira")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    home: Path | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    env = os.environ if env is None else env
    cwd = Path.cwd() if cwd is None else cwd
    home = Path.home() if home is None else home
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr

    args = build_parser().parse_args(argv)
    cache_dir = default_cache_dir(dict(env), home)

    try:
        config = load_config(args.config, cwd, home)
        masker = Masker(config.masking_patterns)

        if args.command == "diff":
            output = _run_diff(args, config, env, cache_dir)
        else:
            adapter = create_adapter(resolve_url(args.profile, config, env))
            try:
                output = _run_command(args, adapter, config, masker, cache_dir)
            finally:
                adapter.engine.dispose()
    except SQLAlchemyError as exc:
        stderr.write(f"dbq: erro do banco: {getattr(exc, 'orig', None) or exc}\n")
        return 1
    except NotImplementedError as exc:
        stderr.write(f"dbq: {exc}\n")
        return 1
    except (ValueError, LookupError, FileNotFoundError) as exc:
        stderr.write(f"dbq: {exc}\n")
        return 1

    stdout.write(output.text + "\n")
    if output.note:
        stderr.write(output.note + "\n")
    return 0


def _run_command(
    args: argparse.Namespace,
    adapter: Adapter,
    config: Config,
    masker: Masker,
    cache_dir: Path,
) -> Output:
    profile_label = args.profile or "DATABASE_URL"

    def schema_snapshot() -> Schema:
        return get_schema(
            adapter,
            profile=profile_label,
            schema=args.schema,
            ttl=config.cache_ttl,
            refresh=args.refresh,
            cache_dir=cache_dir,
        )

    match args.command:
        case "tables":
            return cmd_tables(adapter, args.schema, args.pattern, args.limit)
        case "describe":
            return Output(render_table_details(adapter.load_table(args.table, args.schema)))
        case "search":
            return cmd_search(schema_snapshot(), args.term)
        case "relations":
            return cmd_relations(schema_snapshot(), args.table)
        case "sample":
            return cmd_sample(adapter, args.table, args.schema, args.n, masker)
        case "query":
            return cmd_query(adapter, args.sql, args.limit, args.format, masker)
        case "explain":
            return cmd_explain(adapter, args.sql)
        case "erd":
            return cmd_erd(schema_snapshot(), args.table)
    raise ValueError(f"Comando desconhecido: {args.command}")


def _run_diff(
    args: argparse.Namespace,
    config: Config,
    env: Mapping[str, str],
    cache_dir: Path,
) -> Output:
    snapshots = []
    for profile in (args.profile_a, args.profile_b):
        adapter = create_adapter(resolve_url(profile, config, env))
        try:
            snapshots.append(
                get_schema(
                    adapter,
                    profile=profile,
                    schema=args.schema,
                    ttl=config.cache_ttl,
                    refresh=args.refresh,
                    cache_dir=cache_dir,
                )
            )
        finally:
            adapter.engine.dispose()
    return cmd_diff(snapshots[0], snapshots[1], args.profile_a, args.profile_b)
