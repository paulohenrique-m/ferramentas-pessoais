"""CLI: python -m model_benchmark --models gpt-oss:20b qwen2.5:7b [--tasks json exact regex] [--repeats 2]"""

import argparse
import json
from pathlib import Path

from .prompts import TASKS, select_tasks
from .runner import DEFAULT_URL, RunRecord, run_benchmark


def _fmt(rec: RunRecord) -> str:
    if rec.error:
        return f"{rec.model:<22}{rec.task_id:<16}ERRO  {rec.error[:80]}"
    text = " ".join(rec.response.split())
    text = text if len(text) <= 48 else text[:47] + "…"
    tps = f"{rec.tokens_per_s:>6.1f}" if rec.tokens_per_s else "     -"
    return f"{rec.model:<22}{rec.task_id:<16}{rec.wall_ms:>8.0f} ms {tps} tok/s  {text!r}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="model_benchmark", description="Executa prompts fixos em vários modelos do Ollama.")
    ap.add_argument("--models", "-m", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", help=f"ids ou tipos (json, exact, regex); padrão: todas ({len(TASKS)})")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--think", help="nível de raciocínio para modelos que suportam (ex.: low, medium, high)")
    ap.add_argument("--num-predict", type=int, help="máximo de tokens gerados (padrão 512)")
    ap.add_argument("--out", type=Path, help="grava as execuções em JSON")
    args = ap.parse_args(argv)

    options = {"num_predict": args.num_predict} if args.num_predict else None
    print(f"{'modelo':<22}{'tarefa':<16}{'latência':>11} {'vel.':>13}  resposta")
    records = run_benchmark(
        args.models, select_tasks(args.tasks), args.url, args.repeats, options, args.think, on_record=lambda r: print(_fmt(r), flush=True)
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([r.as_dict() for r in records], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n{len(records)} execuções gravadas em {args.out}")
    return 1 if all(r.error for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
