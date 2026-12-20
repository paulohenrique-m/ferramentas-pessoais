"""Modelos de embedding: Ollama (real) e hashing (determinístico, offline, para testes e demos)."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Matriz (n, dim) com um vetor por texto."""
        ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


# Palavras funcionais que não carregam assunto; sem removê-las, chunks curtos cheios de "o", "que" e "do"
# parecem relevantes para qualquer pergunta.
STOPWORDS = frozenset(
    """a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre e ou mas que se
    como quando onde qual quais quanto quanta é são foi ser está estão há ao aos à às pelo pela pelos pelas
    isso isto esse essa este esta seu sua seus suas mais muito já não também então
    the of and or to in on for with is are was be it this that an as by at from""".split()
)


class HashingEmbedder:
    """Saco de palavras projetado por hash em ``dim`` dimensões. Não entende sinônimos, só sobreposição lexical,
    mas é rápido, determinístico e dispensa modelo: serve para testar o pipeline sem GPU."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash:{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                if w in STOPWORDS:
                    continue
                h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "big")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0  # sinal aleatório reduz colisões
        return _normalize(out)


class OllamaEmbedder:
    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://127.0.0.1:11434", batch: int = 32):
        self.model, self.base_url, self.batch = model, base_url.rstrip("/"), batch
        self.name = f"ollama:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            try:
                r = httpx.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": texts[i : i + self.batch]},
                    timeout=120,
                )
                r.raise_for_status()
            except httpx.HTTPError as e:
                raise RuntimeError(f"falha ao gerar embeddings com {self.model} no Ollama: {e}") from e
            vecs += r.json()["embeddings"]
        return _normalize(np.asarray(vecs, dtype=np.float32))


def load_embedder(spec: str = "hash") -> Embedder:
    """'hash', 'hash:256' ou 'ollama:<modelo>'."""
    kind, _, arg = spec.partition(":")
    if kind == "hash":
        return HashingEmbedder(int(arg) if arg else 512)
    if kind == "ollama":
        return OllamaEmbedder(arg or "nomic-embed-text")
    raise ValueError(f"embedder desconhecido {spec!r}; use 'hash[:dim]' ou 'ollama:<modelo>'")
