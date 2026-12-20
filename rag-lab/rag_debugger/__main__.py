"""CLI: python -m rag_debugger --docs examples/docs --query "como o contexto afeta a memória?" -k 4"""

import argparse

from rag_core import VectorRetriever

from .retrieval import debug_retrieval


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_debugger", description="Inspeciona o retrieval de uma pergunta.")
    ap.add_argument("--docs", required=True, help="arquivo ou pasta (.txt, .md, .pdf)")
    ap.add_argument("--query", "-q", required=True)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--embedder", default="hash", help="hash[:dim] ou ollama:<modelo> (padrão hash)")
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=80)
    args = ap.parse_args(argv)

    retriever = VectorRetriever.from_path(args.docs, args.embedder, args.chunk_size, args.overlap)
    print(debug_retrieval(retriever, args.query, args.k).format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
