"""Depurador de retrieval: mostra o que o retriever trouxe para uma pergunta, com score e posição."""

from __future__ import annotations

from dataclasses import dataclass

from rag_core import Hit, Retriever


@dataclass(frozen=True)
class RetrievalTrace:
    question: str
    k: int
    hits: list[Hit]

    @property
    def scores(self) -> list[float]:
        return [h.score for h in self.hits]

    def sources(self) -> list[str]:
        """Arquivos dos chunks recuperados, na ordem do ranking e sem repetir."""
        seen: list[str] = []
        for h in self.hits:
            if h.chunk.source not in seen:
                seen.append(h.chunk.source)
        return seen

    def format(self, preview: int = 160) -> str:
        lines = [f"Pergunta: {self.question}", f"Chunks recuperados: {len(self.hits)} (k={self.k})", ""]
        for h in self.hits:
            text = " ".join(h.chunk.text.split())
            if len(text) > preview:
                text = text[: preview - 1] + "…"
            lines += [
                f"#{h.rank}  score {h.score:.4f}  {h.chunk.id}",
                f"    posição: {h.chunk.location}",
                f"    {text}",
            ]
        if self.hits:
            gap = self.hits[0].score - self.hits[-1].score
            lines += ["", f"Faixa de scores: {self.hits[-1].score:.4f} a {self.hits[0].score:.4f} (amplitude {gap:.4f})"]
        return "\n".join(lines)


def debug_retrieval(retriever: Retriever, question: str, k: int = 5) -> RetrievalTrace:
    """Roda o retriever do pipeline e devolve os chunks com score, posição no documento e ordem do ranking.

    Funciona com qualquer objeto que tenha ``search(query, k) -> list[Hit]``, não só o VectorRetriever.
    """
    if not question.strip():
        raise ValueError("a pergunta está vazia")
    hits = retriever.search(question, k)
    # Garante a ordem do ranking mesmo que o retriever do pipeline devolva fora de ordem.
    hits = sorted(hits, key=lambda h: h.rank)
    return RetrievalTrace(question, k, hits)
