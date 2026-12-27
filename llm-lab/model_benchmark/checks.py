"""Checagens por regra das respostas: JSON válido com os campos esperados, igualdade exata e regex.

Todas exigem que a resposta seja *só* o que foi pedido ("responda apenas com..."): texto extra falha.
Isso é intencional, já que seguir o formato é justamente o que o benchmark mede.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .prompts import Task
from .runner import RunRecord


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    detail: str


_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_fence(text: str) -> str:
    """Tolera o bloco markdown ```json ... ``` em volta do JSON (o conteúdo continua sendo validado)."""
    m = _FENCE.match(text.strip())
    return m.group(1).strip() if m else text.strip()


def _same(got, want) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and abs(got - want) < 1e-9
    if isinstance(want, str):
        return isinstance(got, str) and got.strip().casefold() == want.strip().casefold()
    return got == want


def check_json(response: str, expect: dict) -> CheckResult:
    try:
        data = json.loads(_strip_fence(response))
    except json.JSONDecodeError as e:
        return CheckResult(False, f"JSON inválido: {e.msg} (posição {e.pos})")
    if not isinstance(data, dict):
        return CheckResult(False, f"esperava um objeto JSON, veio {type(data).__name__}")
    problems = []
    for key in expect.get("required", []):
        if key not in data:
            problems.append(f"falta a chave {key!r}")
    for key, want in expect.get("fields", {}).items():
        if key not in data:
            problems.append(f"falta a chave {key!r}")
        elif not _same(data[key], want):
            problems.append(f"{key}: esperado {want!r}, veio {data[key]!r}")
    return CheckResult(not problems, "; ".join(problems) or "JSON válido com os campos esperados")


def _normalize(text: str) -> str:
    return text.strip().strip("`'\"").strip().rstrip(".").strip().casefold()


def check_exact(response: str, expect: dict) -> CheckResult:
    got, want = _normalize(response), _normalize(expect["answer"])
    if got == want:
        return CheckResult(True, "resposta igual à esperada")
    return CheckResult(False, f"esperado {expect['answer']!r}, veio {response.strip()[:80]!r}")


def check_regex(response: str, expect: dict) -> CheckResult:
    text = response.strip().strip("`")
    if re.fullmatch(expect["pattern"], text):
        return CheckResult(True, "formato correto")
    return CheckResult(False, f"{text[:80]!r} não casa com /{expect['pattern']}/")


CHECKS = {"json": check_json, "exact": check_exact, "regex": check_regex}


def run_check(task: Task, response: str) -> CheckResult:
    if not response.strip():
        return CheckResult(False, "resposta vazia")
    try:
        check = CHECKS[task.kind]
    except KeyError:
        raise ValueError(f"tipo de tarefa sem checagem: {task.kind!r}") from None
    return check(response, task.expect)


@dataclass
class ScoredRun:
    record: RunRecord
    task: Task | None
    passed: bool | None  # None = a execução falhou (erro), não há o que checar
    detail: str


def score(records: list[RunRecord], tasks: list[Task]) -> list[ScoredRun]:
    by_id = {t.id: t for t in tasks}
    out = []
    for rec in records:
        task = by_id.get(rec.task_id)
        if rec.error or task is None:
            out.append(ScoredRun(rec, task, None, rec.error or f"tarefa desconhecida {rec.task_id!r}"))
            continue
        res = run_check(task, rec.response)
        out.append(ScoredRun(rec, task, res.passed, res.detail))
    return out


def summarize(scored: list[ScoredRun]) -> dict[str, dict]:
    """Por modelo: acertos, total válido, taxa e taxa por tipo de tarefa (ignora execuções com erro)."""
    out: dict[str, dict] = {}
    for s in scored:
        if s.passed is None:
            continue
        m = out.setdefault(s.record.model, {"passed": 0, "total": 0, "by_kind": {}})
        k = m["by_kind"].setdefault(s.task.kind, [0, 0])
        m["total"] += 1
        k[1] += 1
        if s.passed:
            m["passed"] += 1
            k[0] += 1
    for m in out.values():
        m["rate"] = m["passed"] / m["total"]
        m["by_kind"] = {kind: p / t for kind, (p, t) in m["by_kind"].items()}
    return out
