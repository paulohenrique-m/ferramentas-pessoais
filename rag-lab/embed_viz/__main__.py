"""CLI: python -m embed_viz --docs examples/docs --out out/chunks_pca.png"""

import argparse

from rag_core import VectorRetriever

from .plot import plot_chunks
from .projection import PCAProjector


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="embed_viz", description="Projeta embeddings de chunks em 2D.")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", default="out/chunks_pca.png", help="arquivo de saída (PNG/SVG)")
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--annotate", choices=["index", "id", "none"], default="index")
    args = ap.parse_args(argv)

    retriever = VectorRetriever.from_path(args.docs, args.embedder, args.chunk_size, args.overlap)
    pca = PCAProjector().fit(retriever.matrix)
    coords = pca.transform(retriever.matrix)
    ev = pca.explained_variance_ratio_
    plot_chunks(
        coords,
        retriever.chunks,
        args.out,
        title=f"PCA dos chunks ({retriever.embedder.name}, {len(retriever.chunks)} chunks)",
        axis_labels=(f"PC1 ({ev[0]:.0%} da variância)", f"PC2 ({ev[1]:.0%} da variância)"),
        annotate=args.annotate,
    )
    print(f"{len(retriever.chunks)} chunks de {len({c.source for c in retriever.chunks})} documentos; "
          f"variância explicada pelos 2 eixos: {ev.sum():.1%}")
    print(f"gráfico salvo em {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
