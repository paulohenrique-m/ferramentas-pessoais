"""Retriever vetorial mínimo: embeddings normalizados + similaridade do cosseno."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .chunking import Chunk, chunk_pages
from .documents import load_pages
from .embeddings import Embedder, load_embedder


@dataclass(frozen=True)
class Hit:
    rank: int  # 1 = mais relevante
    score: float  # similaridade do cosseno
    chunk: Chunk


class Retriever(Protocol):
    """Contrato que o depurador e o avaliador esperam de qualquer retriever (inclusive o do seu pipeline)."""

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


class VectorRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        if not chunks:
            raise ValueError("nenhum chunk para indexar")
        self.chunks, self.embedder = chunks, embedder
        self.matrix = embedder.embed([c.text for c in chunks])

    @classmethod
    def from_path(
        cls, path, embedder: Embedder | str = "hash", chunk_size: int = 500, overlap: int = 80
    ) -> "VectorRetriever":
        emb = load_embedder(embedder) if isinstance(embedder, str) else embedder
        return cls(chunk_pages(load_pages(path), chunk_size, overlap), emb)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [Hit(rank, float(scores[i]), self.chunks[i]) for rank, i in enumerate(top, start=1)]
