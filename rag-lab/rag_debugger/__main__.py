"""CLI do depurador de RAG.

    python -m rag_debugger --docs examples/docs -q "quanta memória o KV cache usa?" -k 4
    python -m rag_debugger --docs examples/docs -q "..." --prompt --expect kv-cache.md
    python -m rag_debugger --docs examples/docs -q "..." --generate qwen2.5:7b --expect kv-cache.md
"""

import argparse

from rag_core import VectorRetriever

from .prompt import DEFAULT_SYSTEM, debug_rag, ollama_chat
from .retrieval import debug_retrieval


def _token_counter():
    """Conta tokens com tiktoken se estiver instalado (aproximação para modelos que não são da OpenAI)."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return lambda text: len(enc.encode(text, disallowed_special=()))
    except Exception:  # sem tiktoken ou sem vocabulário offline: segue sem a contagem
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rag_debugger", description="Inspeciona o retrieval e o prompt de uma pergunta.")
    ap.add_argument("--docs", required=True, help="arquivo ou pasta (.txt, .md, .pdf)")
    ap.add_argument("--query", "-q", required=True)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--embedder", default="hash", help="hash[:dim] ou ollama:<modelo> (padrão hash)")
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--prompt", action="store_true", help="mostra o prompt completo enviado ao modelo")
    ap.add_argument("--generate", metavar="MODELO", help="envia o prompt a um modelo do Ollama e mostra a resposta")
    ap.add_argument("--expect", action="append", help="documento que deveria ser recuperado (repetível)")
    ap.add_argument("--system", default=DEFAULT_SYSTEM, help="mensagem de sistema")
    args = ap.parse_args(argv)

    retriever = VectorRetriever.from_path(args.docs, args.embedder, args.chunk_size, args.overlap)
    if not (args.prompt or args.generate or args.expect):
        print(debug_retrieval(retriever, args.query, args.k).format())
        return 0

    generate = (lambda m: ollama_chat(args.generate, m)) if args.generate else None
    report = debug_rag(
        retriever, args.query, args.k, args.system, args.expect, generate, _token_counter()
    )
    print(report.format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
