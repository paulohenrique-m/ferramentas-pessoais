"""Monta o prompt exatamente como o modelo o recebe e ajuda a separar falha de busca de falha de geração."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import httpx

from rag_core import Hit, Retriever

from .retrieval import RetrievalTrace, debug_retrieval

DEFAULT_SYSTEM = (
    "Responda à pergunta usando apenas o contexto fornecido. "
    "Se a resposta não estiver no contexto, diga que não sabe. "
    "Cite a fonte de cada informação entre colchetes, como [1]."
)

Messages = list[dict[str, str]]


def build_messages(question: str, hits: list[Hit], system: str = DEFAULT_SYSTEM) -> Messages:
    """Mensagens (formato /api/chat) com os chunks numerados pela ordem do ranking e a pergunta no fim."""
    blocks = [f"[{h.rank}] ({h.chunk.location})\n{h.chunk.text.strip()}" for h in hits]
    context = "\n\n".join(blocks) if blocks else "(nenhum trecho recuperado)"
    user = f"Contexto:\n{context}\n\nPergunta: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_messages(messages: Messages) -> str:
    return "\n\n".join(f"--- {m['role']} ---\n{m['content']}" for m in messages)


def ollama_chat(model: str, messages: Messages, base_url: str = "http://127.0.0.1:11434", **options) -> str:
    try:
        r = httpx.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={"model": model, "messages": messages, "stream": False, "options": options},
            timeout=300,
        )
        r.raise_for_status()
    except httpx.HTTPError as e:
        raise RuntimeError(f"falha ao gerar a resposta com {model} no Ollama: {e}") from e
    return r.json()["message"]["content"]


@dataclass(frozen=True)
class Diagnosis:
    verdict: str  # "busca" | "geracao" | "indefinido"
    detail: str


def diagnose(trace: RetrievalTrace, expected_sources: list[str]) -> Diagnosis:
    """Se nenhum documento esperado foi recuperado, a falha está na busca; senão, investigue a geração."""
    if not expected_sources:
        return Diagnosis("indefinido", "informe os documentos esperados (--expect) para localizar a falha.")
    got = trace.sources()
    found = [s for s in expected_sources if s in got]
    if not found:
        return Diagnosis(
            "busca",
            f"nenhum dos documentos esperados ({', '.join(expected_sources)}) está entre os {len(trace.hits)} "
            f"recuperados ({', '.join(got) or 'nenhum'}). Teste outro k, chunk size ou embedding.",
        )
    best = min(h.rank for h in trace.hits if h.chunk.source in found)
    detail = f"{', '.join(found)} foi recuperado (melhor posição: #{best}); o trecho certo chegou ao prompt."
    if len(found) < len(expected_sources):
        missing = [s for s in expected_sources if s not in found]
        detail += f" Faltou: {', '.join(missing)}."
    return Diagnosis("geracao", detail + " Confira se o modelo usou esse contexto.")


@dataclass
class DebugReport:
    trace: RetrievalTrace
    messages: Messages
    answer: str | None = None
    diagnosis: Diagnosis | None = None
    prompt_tokens: int | None = None
    extra: dict = field(default_factory=dict)

    def format(self) -> str:
        prompt = render_messages(self.messages)
        size = f"{len(prompt)} caracteres" + (f", {self.prompt_tokens} tokens" if self.prompt_tokens is not None else "")
        parts = [self.trace.format(), "", "=" * 70, f"PROMPT ENVIADO AO MODELO ({size})", "=" * 70, prompt]
        if self.answer is not None:
            parts += ["", "=" * 70, "RESPOSTA DO MODELO", "=" * 70, self.answer]
        if self.diagnosis is not None:
            title = {
                "busca": "FALHA NA BUSCA",
                "geracao": "BUSCA OK (se a resposta está errada, a falha é na geração)",
                "indefinido": "INDEFINIDO",
            }[self.diagnosis.verdict]
            parts += ["", f"DIAGNÓSTICO: {title}", self.diagnosis.detail]
        return "\n".join(parts)


def debug_rag(
    retriever: Retriever,
    question: str,
    k: int = 5,
    system: str = DEFAULT_SYSTEM,
    expected_sources: list[str] | None = None,
    generate: Callable[[Messages], str] | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> DebugReport:
    """Executa retrieval, monta o prompt e, opcionalmente, gera a resposta e diagnostica onde está a falha.

    ``generate`` recebe as mensagens e devolve o texto (ex.: ``lambda m: ollama_chat("qwen2.5:7b", m)``).
    """
    trace = debug_retrieval(retriever, question, k)
    messages = build_messages(question, trace.hits, system)
    report = DebugReport(trace, messages)
    if count_tokens:
        report.prompt_tokens = count_tokens(render_messages(messages))
    if generate:
        report.answer = generate(messages)
    if expected_sources is not None:
        report.diagnosis = diagnose(trace, expected_sources)
    return report
