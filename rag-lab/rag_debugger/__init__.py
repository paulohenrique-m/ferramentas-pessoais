"""Depurador de RAG: o que foi recuperado e o que foi enviado ao modelo."""

from .prompt import (
    DEFAULT_SYSTEM,
    DebugReport,
    Diagnosis,
    build_messages,
    debug_rag,
    diagnose,
    ollama_chat,
    render_messages,
)
from .retrieval import RetrievalTrace, debug_retrieval

__all__ = [
    "DEFAULT_SYSTEM",
    "DebugReport",
    "Diagnosis",
    "RetrievalTrace",
    "build_messages",
    "debug_rag",
    "debug_retrieval",
    "diagnose",
    "ollama_chat",
    "render_messages",
]
