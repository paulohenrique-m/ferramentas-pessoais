"""Pipeline de RAG mínimo e substituível: documentos -> chunks -> embeddings -> busca."""

from .chunking import Chunk, chunk_page, chunk_pages
from .documents import Page, load_pages
from .embeddings import Embedder, HashingEmbedder, OllamaEmbedder, load_embedder
from .retriever import Hit, Retriever, VectorRetriever

__all__ = [
    "Chunk",
    "Embedder",
    "HashingEmbedder",
    "Hit",
    "OllamaEmbedder",
    "Page",
    "Retriever",
    "VectorRetriever",
    "chunk_page",
    "chunk_pages",
    "load_embedder",
    "load_pages",
]
