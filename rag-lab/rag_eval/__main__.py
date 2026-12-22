"""CLI: python -m rag_eval --docs examples/docs --questions examples/questions.json -k 1 3 5"""

import argparse

from rag_core import VectorRetriever

from .dataset import load_questions
from .evaluator import evaluate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_eval", description="Avalia o retrieval com recall@k e MRR.")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--questions", required=True, help="JSON com perguntas e documentos relevantes")
    ap.add_argument("-k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--level", choices=["source", "chunk"], default="source")
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--details", action="store_true", help="mostra o resultado de cada pergunta")
    args = ap.parse_args(argv)

    retriever = VectorRetriever.from_path(args.docs, args.embedder, args.chunk_size, args.overlap)
    result = evaluate(retriever, load_questions(args.questions), args.k, args.level)
    print(f"embedder={retriever.embedder.name} chunk={args.chunk_size} overlap={args.overlap} chunks={len(retriever.chunks)}")
    print(result.format(args.details))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
