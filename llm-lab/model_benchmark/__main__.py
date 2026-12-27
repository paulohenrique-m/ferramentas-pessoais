"""CLI: python -m model_benchmark --models gpt-oss:20b qwen2.5:7b [--tasks json exact regex] [--repeats 2]

Os resultados vão para o banco do llm-inspector (pasta ../llm-inspector) ou, se ela não existir, para
llm-lab/data/benchmark.db. Use --no-save para não gravar ou --db ARQUIVO para forçar um SQLite local.
"""

import argparse
import json
from pathlib import Path

from .checks import score, summarize
from .prompts import TASKS, select_tasks
from .runner import DEFAULT_URL, RunRecord, run_benchmark
from .storage import save_results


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
    ap.add_argument("--no-save", action="store_true", help="não grava no banco")
    ap.add_argument("--db", type=Path, help="grava neste SQLite local em vez do banco do llm-inspector")
    args = ap.parse_args(argv)

    options = {"num_predict": args.num_predict} if args.num_predict else None
    print(f"{'modelo':<22}{'tarefa':<16}{'latência':>11} {'vel.':>13}  resposta")
    tasks = select_tasks(args.tasks)
    records = run_benchmark(
        args.models, tasks, args.url, args.repeats, options, args.think, on_record=lambda r: print(_fmt(r), flush=True)
    )
    scored = score(records, tasks)
    print("\nResultado por modelo (checagem por regra):")
    for model, m in summarize(scored).items():
        kinds = "  ".join(f"{k} {v:.0%}" for k, v in sorted(m["by_kind"].items()))
        print(f"  {model:<22}{m['passed']}/{m['total']} ({m['rate']:.0%})   {kinds}")
    for s in scored:
        if s.passed is False:
            print(f"  falhou: {s.record.model} / {s.record.task_id}: {s.detail}")
    if not args.no_save:
        where, batch, n = save_results(scored, local_db=args.db)
        print(f"\n{n} linhas gravadas em {where} (execução {batch})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([r.as_dict() for r in records], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n{len(records)} execuções gravadas em {args.out}")
    return 1 if all(r.error for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
