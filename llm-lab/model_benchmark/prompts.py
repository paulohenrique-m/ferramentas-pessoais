"""Conjunto fixo de prompts do benchmark. Cada tarefa traz a verificação esperada (aplicada em checks.py).

Os prompts são curtos e têm resposta verificável por regra, sem precisar de outro modelo como juiz.
Mudar um prompt invalida a comparação com execuções antigas: acrescente tarefas novas em vez de editar.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    id: str
    kind: str  # "json" | "exact" | "regex"
    prompt: str
    expect: dict = field(default_factory=dict)  # json: {"fields": {...}}; exact: {"answer": ...}; regex: {"pattern": ...}


TASKS: tuple[Task, ...] = (
    # --- extração em JSON
    Task(
        "json_pessoa",
        "json",
        "Extraia os dados do texto e responda APENAS com um objeto JSON com as chaves "
        '"nome", "idade" (número) e "cidade".\n\nTexto: Marina Souza tem 34 anos e mora em Recife.',
        {"fields": {"nome": "Marina Souza", "idade": 34, "cidade": "Recife"}},
    ),
    Task(
        "json_pedido",
        "json",
        "Converta o pedido em um objeto JSON com as chaves "
        '"produto" (texto), "quantidade" (número) e "preco_unitario" (número, em reais). '
        "Responda APENAS com o JSON.\n\nPedido: 3 canetas azuis a R$ 2,50 cada.",
        {"fields": {"quantidade": 3, "preco_unitario": 2.5}, "required": ["produto"]},
    ),
    # --- resposta exata
    Task("exato_conta", "exact", "Quanto é 17 x 23? Responda apenas com o número.", {"answer": "391"}),
    Task("exato_capital", "exact", "Qual é a capital da Austrália? Responda com uma única palavra.", {"answer": "Canberra"}),
    Task("exato_inverso", "exact", 'Escreva a palavra "banana" de trás para frente. Responda apenas com a palavra.', {"answer": "ananab"}),
    # --- formato por regex
    Task(
        "regex_email",
        "regex",
        "Invente um endereço de e-mail fictício. Responda apenas com o endereço, sem mais nenhum texto.",
        {"pattern": r"[A-Za-z0-9._+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+"},
    ),
    Task(
        "regex_data",
        "regex",
        "Escreva a data 25 de dezembro de 2026 no formato AAAA-MM-DD. Responda apenas com a data.",
        {"pattern": r"2026-12-25"},
    ),
    Task(
        "regex_telefone",
        "regex",
        "Invente um telefone celular brasileiro fictício no formato (XX) 9XXXX-XXXX. Responda apenas com o número.",
        {"pattern": r"\(\d{2}\) 9\d{4}-\d{4}"},
    ),
)


def select_tasks(ids: list[str] | None = None) -> list[Task]:
    """Todas as tarefas ou só as pedidas (por id ou por tipo: json, exact, regex)."""
    if not ids or ids == ["all"]:
        return list(TASKS)
    chosen = [t for t in TASKS if t.id in ids or t.kind in ids]
    known = {t.id for t in TASKS} | {t.kind for t in TASKS}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"tarefa desconhecida: {', '.join(unknown)}; disponíveis: {', '.join(t.id for t in TASKS)}")
    return chosen
