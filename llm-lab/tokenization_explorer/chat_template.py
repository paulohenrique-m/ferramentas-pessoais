"""Chat templates (system + user + assistant) e quanto da janela de contexto cada parte consome.

O prompt real enviado ao modelo não é só o texto das mensagens: o template acrescenta marcadores
(``<|im_start|>``, ``<|eot_id|>``...) que também gastam tokens. Aqui o prompt é montado como uma lista de
segmentos rotulados (``system``, ``user``, ``assistant`` ou ``template``) para contar cada parte.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .counter import DEFAULT_SPEC, Tokenizer, load_tokenizer

CONTEXT_WINDOWS = (4096, 8192, 32768)


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class Segment:
    label: str  # "system" | "user" | "assistant" | "template"
    text: str


# --------------------------------------------------------------------------- templates
def _chatml(messages: list[Message], add_generation_prompt: bool) -> list[Segment]:
    """Qwen, Yi, muitos fine-tunes: <|im_start|>papel\\nconteúdo<|im_end|>."""
    segs: list[Segment] = []
    for m in messages:
        segs += [
            Segment("template", f"<|im_start|>{m.role}\n"),
            Segment(m.role, m.content),
            Segment("template", "<|im_end|>\n"),
        ]
    if add_generation_prompt:
        segs.append(Segment("template", "<|im_start|>assistant\n"))
    return segs


def _llama3(messages: list[Message], add_generation_prompt: bool) -> list[Segment]:
    segs = [Segment("template", "<|begin_of_text|>")]
    for m in messages:
        segs += [
            Segment("template", f"<|start_header_id|>{m.role}<|end_header_id|>\n\n"),
            Segment(m.role, m.content),
            Segment("template", "<|eot_id|>"),
        ]
    if add_generation_prompt:
        segs.append(Segment("template", "<|start_header_id|>assistant<|end_header_id|>\n\n"))
    return segs


def _gemma(messages: list[Message], add_generation_prompt: bool) -> list[Segment]:
    """Gemma não tem papel 'system': o texto vai no início do primeiro turno do usuário."""
    segs = [Segment("template", "<bos>")]
    system = [m for m in messages if m.role == "system"]
    pending_system = "\n\n".join(m.content for m in system)
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        segs.append(Segment("template", f"<start_of_turn>{role}\n"))
        if pending_system and m.role == "user":
            segs += [Segment("system", pending_system), Segment("template", "\n\n")]
            pending_system = ""
        segs += [Segment(m.role, m.content), Segment("template", "<end_of_turn>\n")]
    if add_generation_prompt:
        segs.append(Segment("template", "<start_of_turn>model\n"))
    return segs


TEMPLATES: dict[str, Callable[[list[Message], bool], list[Segment]]] = {
    "chatml": _chatml,
    "llama3": _llama3,
    "gemma": _gemma,
}


def render_chat(messages: list[Message], template: str = "chatml", add_generation_prompt: bool = True) -> list[Segment]:
    try:
        fn = TEMPLATES[template]
    except KeyError:
        raise ValueError(f"template desconhecido {template!r}; disponíveis: {', '.join(TEMPLATES)}") from None
    return fn(messages, add_generation_prompt)


def render_text(segments: list[Segment]) -> str:
    return "".join(s.text for s in segments)


# --------------------------------------------------------------------------- relatório
@dataclass
class ContextReport:
    tokenizer: str
    template: str
    by_label: dict[str, int] = field(default_factory=dict)  # tokens por parte do prompt
    total: int = 0  # tokens do prompt completo, contado de uma vez
    windows: list[dict] = field(default_factory=list)

    def format(self) -> str:
        lines = [f"tokenizer: {self.tokenizer}   template: {self.template}", ""]
        for label in ("system", "user", "assistant", "template"):
            if label in self.by_label:
                lines.append(f"  {label:<10}{self.by_label[label]:>8} tokens")
        lines.append(f"  {'TOTAL':<10}{self.total:>8} tokens")
        lines.append("")
        lines.append(f"  {'janela':>8}  {'usado':>7}  {'restante':>9}")
        for w in self.windows:
            flag = "  ESTOURA" if w["remaining"] < 0 else ""
            lines.append(f"  {w['window']:>8}  {w['used_pct']:>6.1f}%  {w['remaining']:>9}{flag}")
        return "\n".join(lines)


def context_report(
    messages: list[Message],
    tokenizer: Tokenizer | str = DEFAULT_SPEC,
    template: str = "chatml",
    windows: tuple[int, ...] = CONTEXT_WINDOWS,
    add_generation_prompt: bool = True,
) -> ContextReport:
    """Tokens por parte do prompt e quanto resta de cada janela de contexto.

    As partes são contadas separadamente (por isso a soma pode diferir um pouco do total, já que o
    tokenizer pode juntar tokens na fronteira entre elas); o total é contado sobre o texto inteiro.
    """
    tok = load_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    segments = render_chat(messages, template, add_generation_prompt)
    by_label: dict[str, int] = {}
    for seg in segments:
        by_label[seg.label] = by_label.get(seg.label, 0) + len(tok.encode(seg.text))
    total = len(tok.encode(render_text(segments)))
    rows = [
        {"window": w, "used": total, "remaining": w - total, "used_pct": 100 * total / w} for w in windows
    ]
    return ContextReport(tok.name, template, by_label, total, rows)
