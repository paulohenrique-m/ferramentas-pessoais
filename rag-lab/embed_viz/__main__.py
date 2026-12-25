"""CLI do visualizador de embeddings.

    python -m embed_viz --docs examples/docs --method pca --out out/chunks_pca.png
    python -m embed_viz --docs examples/docs --method umap --clusters 5 --out out/chunks_umap.png
    python -m embed_viz --docs examples/docs --method umap -q "Por que o top_p importa?" -k 3 --expect sampling.md
"""

import argparse

from rag_core import VectorRetriever

from .clusters import cluster_embeddings, cluster_summary
from .plot import plot_chunks
from .projection import PCAProjector, make_projector


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="embed_viz", description="Projeta embeddings de chunks em 2D.")
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", default=None, help="arquivo de saída (padrão out/chunks_<método>.png)")
    ap.add_argument("--method", choices=["pca", "umap"], default="pca")
    ap.add_argument("--embedder", default="hash")
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--annotate", choices=["index", "id", "none"], default="index")
    ap.add_argument("--clusters", type=int, metavar="K", help="agrupa os chunks em K clusters (k-means) e colore por cluster")
    ap.add_argument("--query", "-q", help="mostra a posição da pergunta e dos chunks recuperados")
    ap.add_argument("-k", type=int, default=3, help="quantos chunks recuperados destacar com --query")
    ap.add_argument("--expect", action="append", default=[], help="documento que deveria ser recuperado (repetível)")
    args = ap.parse_args(argv)

    retriever = VectorRetriever.from_path(args.docs, args.embedder, args.chunk_size, args.overlap)
    proj = make_projector(args.method)
    coords = proj.fit_transform(retriever.matrix)

    labels = cluster_embeddings(retriever.matrix, args.clusters) if args.clusters else None

    query_xy, hits = None, ()
    if args.query:
        qvec = retriever.embedder.embed([args.query])
        query_xy = proj.transform(qvec)[0]
        hits = retriever.search(args.query, args.k)

    if isinstance(proj, PCAProjector):
        ev = proj.explained_variance_ratio_
        axes = (f"PC1 ({ev[0]:.0%} da variância)", f"PC2 ({ev[1]:.0%} da variância)")
        note = f"variância explicada pelos 2 eixos: {ev.sum():.1%}"
    else:
        axes, note = ("UMAP 1", "UMAP 2"), "UMAP: só a vizinhança local é confiável"
    out = args.out or f"out/chunks_{args.method}.png"
    plot_chunks(
        coords, retriever.chunks, out,
        title=f"{args.method.upper()} dos chunks ({retriever.embedder.name}, {len(retriever.chunks)} chunks)",
        axis_labels=axes, annotate=args.annotate, cluster_labels=labels,
        query_xy=query_xy, query_text=args.query or "", hits=hits, expected_sources=args.expect,
    )

    print(f"{len(retriever.chunks)} chunks de {len({c.source for c in retriever.chunks})} documentos; {note}")
    if labels is not None:
        print(cluster_summary(labels, retriever.chunks))
    if hits:
        print("recuperados: " + ", ".join(f"r{h.rank} {h.chunk.id} ({h.score:.3f})" for h in hits))
        missing = [e for e in args.expect if e not in {h.chunk.source for h in hits}]
        if missing:
            print(f"AVISO: {', '.join(missing)} não está entre os {args.k} recuperados")
    print(f"gráfico salvo em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
