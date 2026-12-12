"""logscope: agrupa e resume logs pelo terminal."""

from logscope import cli as _cli
from logscope.core import analyze, parse_line, to_template

__all__ = ["analyze", "main", "parse_line", "to_template"]
__version__ = "0.1.0"


def main() -> None:
    """Ponto de entrada do comando `logscope`."""
    raise SystemExit(_cli.main())
