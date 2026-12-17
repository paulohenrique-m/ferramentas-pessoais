"""CLI do explorador de tokenização.

    python -m tokenization_explorer "texto" [-t SPEC] [--show-tokens]
    python -m tokenization_explorer chat --user "pergunta" [--system "..."] [--assistant "..."] \\
        [--template chatml|llama3|gemma] [--window 8192]
"""

import argparse
import sys
from pathlib import Path

from .chat_template import CONTEXT_WINDOWS, TEMPLATES, Message, context_report, render_chat, render_text
from .counter import DEFAULT_SPEC, load_tokenizer, token_pieces


def _read_text(value: str | None, file: Path | None) -> str:
    if file:
        return file.read_text(encoding="utf-8")
    return value if value is not None else sys.stdin.read()


def cmd_count(args) -> int:
    text = _read_text(args.text, args.file)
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


def cmd_chat(args) -> int:
    messages = []
    if args.system:
        messages.append(Message("system", _read_text(args.system, None)))
    messages.append(Message("user", _read_text(args.user, args.user_file)))
    if args.assistant:
        messages.append(Message("assistant", args.assistant))
    windows = tuple(args.window) if args.window else CONTEXT_WINDOWS
    # Com --assistant a conversa já tem a resposta; sem ela, acrescenta o início do turno do assistente.
    report = context_report(
        messages, args.tokenizer, args.template, windows, add_generation_prompt=not args.assistant
    )
    if args.show_prompt:
        print(render_text(render_chat(messages, args.template, not args.assistant)))
        print("-" * 60)
    print(report.format())
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="tokenization_explorer", description="Explora a tokenização de textos e prompts.")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--tokenizer", "-t", default=DEFAULT_SPEC, help=f"spec do tokenizer (padrão {DEFAULT_SPEC})")

    count = sub.add_parser("count", help="conta tokens de um texto (comando padrão)")
    count.add_argument("text", nargs="?", help="texto (ou use --file / stdin)")
    count.add_argument("--file", "-f", type=Path)
    count.add_argument("--show-tokens", action="store_true", help="mostra cada token e seu id")
    common(count)
    count.set_defaults(fn=cmd_count)

    chat = sub.add_parser("chat", help="tokens por parte de um prompt de chat e contexto restante")
    chat.add_argument("--system", help="mensagem de sistema")
    chat.add_argument("--user", help="mensagem do usuário (omita para ler do stdin)")
    chat.add_argument("--user-file", type=Path, help="lê a mensagem do usuário de um arquivo")
    chat.add_argument("--assistant", help="resposta do assistente, se já houver")
    chat.add_argument("--template", choices=sorted(TEMPLATES), default="chatml")
    chat.add_argument("--window", type=int, action="append", help="janela de contexto (repetível; padrão 4096/8192/32768)")
    chat.add_argument("--show-prompt", action="store_true", help="imprime o prompt renderizado")
    common(chat)
    chat.set_defaults(fn=cmd_chat)

    # Compatibilidade: sem subcomando, `python -m tokenization_explorer "texto"` equivale a `count`.
    if not argv or argv[0] not in {"count", "chat", "-h", "--help"}:
        argv.insert(0, "count")
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
