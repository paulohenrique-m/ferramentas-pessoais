"""CLI: python -m tokenization_explorer "texto" [--tokenizer SPEC] [--show-tokens]"""

import argparse
import sys
from pathlib import Path

from .counter import DEFAULT_SPEC, load_tokenizer, token_pieces


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tokenization_explorer", description="Conta tokens de um texto.")
    ap.add_argument("text", nargs="?", help="texto a contar (ou use --file / stdin)")
    ap.add_argument("--file", "-f", type=Path, help="lê o texto de um arquivo")
    ap.add_argument("--tokenizer", "-t", default=DEFAULT_SPEC, help=f"spec do tokenizer (padrão {DEFAULT_SPEC})")
    ap.add_argument("--show-tokens", action="store_true", help="mostra cada token e seu id")
    args = ap.parse_args(argv)

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    else:
        text = sys.stdin.read()

    tok = load_tokenizer(args.tokenizer)
    pieces = token_pieces(text, tok)
    print(f"tokenizer : {tok.name}")
    print(f"caracteres: {len(text)}")
    print(f"tokens    : {len(pieces)}  ({len(text) / max(len(pieces), 1):.2f} caracteres/token)")
    if args.show_tokens:
        print()
        for tid, piece in pieces:
            print(f"{tid:>8}  {piece!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
