"""CLI do avaliador de RAG.

    python -m rag_eval --docs examples/docs --questions examples/questions.json -k 1 3 5 --details
    python -m rag_eval compare --docs examples/docs --questions examples/questions.json \\
        --chunk-sizes 200 400 800 --overlaps 0 50 --embedders hash hash:128 [--csv out/compare.csv]
"""

import argparse
import sys
from pathlib import Path

from rag_core import VectorRetriever

from .compare import compare_configs, format_table, to_csv
from .dataset import load_questions
from .evaluator import evaluate


def cmd_run(args) -> int:
    retriever = VectorRetriever.from_path(args.docs, args.embedder, args.chunk_size, args.overlap)
    result = evaluate(retriever, load_questions(args.questions), args.k, args.level)
    print(f"embedder={retriever.embedder.name} chunk={args.chunk_size} overlap={args.overlap} chunks={len(retriever.chunks)}")
    print(result.format(args.details))
    return 0


def cmd_compare(args) -> int:
    rows = compare_configs(
        args.docs, load_questions(args.questions), args.chunk_sizes, args.overlaps, args.embedders, args.k, args.level
    )
    print(format_table(rows))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        args.csv.write_text(to_csv(rows), encoding="utf-8")
        print(f"\nCSV gravado em {args.csv}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="rag_eval", description="Avalia o retrieval (recall@k, MRR, nDCG@k).")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--docs", required=True)
        p.add_argument("--questions", required=True, help="JSON com perguntas e documentos relevantes")
        p.add_argument("-k", type=int, nargs="+", default=[1, 3, 5])
        p.add_argument("--level", choices=["source", "chunk"], default="source")

    run = sub.add_parser("run", help="avalia uma configuração (comando padrão)")
    common(run)
    run.add_argument("--embedder", default="hash")
    run.add_argument("--chunk-size", type=int, default=500)
    run.add_argument("--overlap", type=int, default=80)
    run.add_argument("--details", action="store_true", help="mostra o resultado de cada pergunta")
    run.set_defaults(fn=cmd_run)

    cmp_ = sub.add_parser("compare", help="compara chunk size, overlap e embeddings")
    common(cmp_)
    cmp_.add_argument("--chunk-sizes", type=int, nargs="+", default=[200, 400, 800])
    cmp_.add_argument("--overlaps", type=int, nargs="+", default=[0, 50])
    cmp_.add_argument("--embedders", nargs="+", default=["hash"], help="hash[:dim] ou ollama:<modelo>")
    cmp_.add_argument("--csv", type=Path, help="grava a tabela em CSV")
    cmp_.set_defaults(fn=cmd_compare)

    if not argv or argv[0] not in {"run", "compare", "-h", "--help"}:
        argv.insert(0, "run")
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
