"""Compara configurações do pipeline (tamanho de chunk, overlap, modelo de embedding) em uma tabela."""

from __future__ import annotations

import csv
import io
import itertools
from pathlib import Path
from typing import Sequence

from rag_core import VectorRetriever, chunk_pages, load_embedder, load_pages

from .dataset import EvalQuestion
from .evaluator import DEFAULT_KS, evaluate


def compare_configs(
    docs: str | Path,
    questions: Sequence[EvalQuestion],
    chunk_sizes: Sequence[int] = (200, 400, 800),
    overlaps: Sequence[int] = (0, 50),
    embedders: Sequence[str] = ("hash",),
    ks: Sequence[int] = DEFAULT_KS,
    level: str = "source",
) -> list[dict]:
    """Avalia todas as combinações e devolve uma linha numérica por configuração.

    Combinações com overlap >= chunk_size são ignoradas. Cada linha tem embedder, chunk_size, overlap,
    n_chunks, recall@k, mrr e ndcg@k.
    """
    pages = load_pages(docs)
    rows = []
    for emb_spec in embedders:
        embedder = load_embedder(emb_spec)
        for size, overlap in itertools.product(chunk_sizes, overlaps):
            if overlap >= size:
                continue
            retriever = VectorRetriever(chunk_pages(pages, size, overlap), embedder)
            summary = evaluate(retriever, questions, ks, level).summary()
            rows.append(
                {"embedder": embedder.name, "chunk_size": size, "overlap": overlap, "n_chunks": len(retriever.chunks), **summary}
            )
    if not rows:
        raise ValueError("nenhuma combinação válida (overlap precisa ser menor que o chunk_size)")
    return rows


METRIC_PREFIXES = ("recall@", "mrr", "ndcg@")


def _metric_cols(rows: list[dict]) -> list[str]:
    return [c for c in rows[0] if c.startswith(METRIC_PREFIXES)]


def format_table(rows: list[dict]) -> str:
    """Tabela alinhada; o melhor valor de cada métrica leva '*'."""
    metrics = _metric_cols(rows)
    best = {m: max(r[m] for r in rows) for m in metrics}
    head = ["embedder", "chunk", "overlap", "chunks", *metrics]
    body = []
    for r in rows:
        cells = [r["embedder"], str(r["chunk_size"]), str(r["overlap"]), str(r["n_chunks"])]
        cells += [f"{r[m]:.3f}" + ("*" if r[m] == best[m] else " ") for m in metrics]
        body.append(cells)
    widths = [max(len(row[i]) for row in [head, *body]) for i in range(len(head))]
    fmt = lambda row: "  ".join(c.ljust(w) if i < 4 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths)))  # noqa: E731
    return "\n".join([fmt(head), "  ".join("-" * w for w in widths), *map(fmt, body), "", "* = melhor valor da coluna"])


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
