"""Conjunto de avaliação: perguntas com os documentos (ou chunks) que deveriam ser recuperados.

Formato JSON — ``relevant`` pode ser uma lista (todos com relevância 1) ou um objeto com graus
(``{"kv-cache.md": 3, "tokens.md": 1}``; maior = mais relevante), usado pelo nDCG:

    [{"question": "Quanta memória o KV cache usa?", "relevant": ["kv-cache.md"]}]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    grades: dict[str, int]  # id do documento/chunk -> grau de relevância (> 0)

    @property
    def relevant(self) -> set[str]:
        return {i for i, g in self.grades.items() if g > 0}


def parse_questions(raw: list[dict]) -> list[EvalQuestion]:
    out = []
    for n, item in enumerate(raw, start=1):
        try:
            question, rel = item["question"], item["relevant"]
        except (KeyError, TypeError) as e:
            raise ValueError(f"item {n} inválido: precisa de 'question' e 'relevant'") from e
        grades = {r: 1 for r in rel} if isinstance(rel, list) else dict(rel)
        if not any(g > 0 for g in grades.values()):
            raise ValueError(f"item {n} ({question[:40]!r}) não tem nenhum documento relevante")
        out.append(EvalQuestion(question, {str(k): int(v) for k, v in grades.items()}))
    if not out:
        raise ValueError("o conjunto de avaliação está vazio")
    return out


def load_questions(path: str | Path) -> list[EvalQuestion]:
    return parse_questions(json.loads(Path(path).read_text(encoding="utf-8")))
