"""dbq: consulta somente-leitura a bancos de dados pelo terminal."""

from dbq.cli import main as _cli_main

__version__ = "0.1.0"


def main() -> None:
    """Ponto de entrada do comando `dbq`."""
    raise SystemExit(_cli_main())


__all__ = ["main", "__version__"]
