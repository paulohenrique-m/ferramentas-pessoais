"""CLI do playground de sampling.

    python -m sampling_playground -m gpt-oss:20b -p "Escreva um slogan para uma cafeteria."
    python -m sampling_playground -m gpt-oss:20b -p "..." --temperature 0 0.7 1.3 --top-p 0.9 --top-k 40
    python -m sampling_playground -m gpt-oss:20b -p "..." --samples 3 --html out/sampling.html
"""

import argparse
from pathlib import Path

from .compare import DEFAULT_SEED, DEFAULT_URL, PRESETS, compare, grid
from .display import format_side_by_side, to_html


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sampling_playground", description="Compara sampling lado a lado no Ollama.")
    ap.add_argument("--model", "-m", required=True)
    ap.add_argument("--prompt", "-p", required=True)
    ap.add_argument("--temperature", "-t", type=float, nargs="+", help="uma ou mais temperaturas")
    ap.add_argument("--top-p", type=float, nargs="+", default=[0.9])
    ap.add_argument("--top-k", type=int, nargs="+", default=[40])
    ap.add_argument("--samples", type=int, default=1, help="amostras por configuração (sementes diferentes)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--think", help="nível de raciocínio, para modelos que suportam (ex.: low)")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--width", type=int, help="largura total da exibição (padrão: a do terminal)")
    ap.add_argument("--html", type=Path, help="também grava uma página HTML")
    args = ap.parse_args(argv)

    configs = grid(args.temperature, args.top_p, args.top_k) if args.temperature else list(PRESETS.values())
    print(f"{args.model} · {len(configs)} configurações x {args.samples} amostra(s) · semente {args.seed}\n")
    results = compare(args.model, args.prompt, configs, args.samples, args.seed, args.num_predict, args.think, args.url)
    print(format_side_by_side(results, args.width))
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(to_html(results, args.model, args.prompt), encoding="utf-8")
        print(f"\nHTML gravado em {args.html}")
    return 1 if all(r.error for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
