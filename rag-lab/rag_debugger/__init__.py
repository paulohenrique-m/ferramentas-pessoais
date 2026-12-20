"""Depurador de RAG: o que foi recuperado e o que foi enviado ao modelo."""

from .retrieval import RetrievalTrace, debug_retrieval

__all__ = ["RetrievalTrace", "debug_retrieval"]
