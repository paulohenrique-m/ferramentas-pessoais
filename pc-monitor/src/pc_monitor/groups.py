"""Classifica processos em grupos (IA local, projetos, navegador...) a partir do groups.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

OTHER = "Sistema e outros"


@dataclass(frozen=True)
class ProcInfo:
    """O que o classificador precisa saber de um processo (fácil de montar nos testes)."""

    pid: int
    name: str
    cmdline: str = ""
    cwd: str | None = None
    user: str | None = None
    compose_project: str | None = None


@dataclass
class Rule:
    name: str
    slot: int | None = None
    names: set[str] = field(default_factory=set)
    cmdline: list[str] = field(default_factory=list)
    cwd_under: list[str] = field(default_factory=list)
    compose: set[str] = field(default_factory=set)
    users: set[str] = field(default_factory=set)

    def matches(self, p: ProcInfo) -> bool:
        if p.compose_project and p.compose_project in self.compose:
            return True
        if p.name in self.names:
            return True
        if p.user and p.user in self.users:
            return True
        if p.cwd and any(p.cwd == d or p.cwd.startswith(d + os.sep) for d in self.cwd_under):
            return True
        return bool(p.cmdline) and any(s in p.cmdline for s in self.cmdline)


def _expand(path: str) -> str:
    return os.path.normpath(os.path.expanduser(path))


class Classifier:
    def __init__(self, rules: list[Rule]):
        self.rules = rules
        # Slot fixo por grupo: a cor segue o grupo, nunca a posição no ranking.
        self.slots: dict[str, int | None] = {r.name: r.slot for r in rules}
        self.slots[OTHER] = None

    @classmethod
    def from_toml(cls, path: Path) -> "Classifier":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        rules = []
        for g in data.get("group", []):
            rules.append(
                Rule(
                    name=g["name"],
                    slot=g.get("slot"),
                    names=set(g.get("names", [])),
                    cmdline=list(g.get("cmdline", [])),
                    cwd_under=[_expand(d) for d in g.get("cwd_under", [])],
                    compose=set(g.get("compose", [])),
                    users=set(g.get("users", [])),
                )
            )
        return cls(rules)

    def classify(self, p: ProcInfo) -> str:
        for rule in self.rules:
            if rule.matches(p):
                return rule.name
        return OTHER

    def group_names(self) -> list[str]:
        return [r.name for r in self.rules] + [OTHER]
