"""Exibição lado a lado: colunas no terminal e página HTML."""

from __future__ import annotations

import html
import shutil
import textwrap

from .compare import SamplingResult
from .logprobs import tokens_of


def _stats(r: SamplingResult) -> str:
    bits = []
    if r.completion_tokens is not None:
        bits.append(f"{r.completion_tokens} tok")
    if r.tokens_per_s:
        bits.append(f"{r.tokens_per_s:.0f} tok/s")
    if r.wall_ms is not None:
        bits.append(f"{r.wall_ms / 1000:.1f}s")
    return " · ".join(bits)


def _title(r: SamplingResult, multi: bool) -> str:
    return r.config.name + (f" #{r.sample}" if multi else "")


def _column(r: SamplingResult, width: int, multi: bool = False) -> list[str]:
    head = _title(r, multi)
    body = f"ERRO: {r.error}" if r.error else (r.text or "(resposta vazia)")
    lines = [head, _stats(r), "-" * width]
    for para in body.splitlines() or [""]:
        lines += textwrap.wrap(para, width) or [""]
    return [ln[:width] for ln in lines]


def format_side_by_side(results: list[SamplingResult], total_width: int | None = None, per_row: int | None = None) -> str:
    """Uma coluna por resultado; se não couberem na largura do terminal, quebra em várias faixas."""
    if not results:
        return ""
    total = total_width or shutil.get_terminal_size((120, 24)).columns
    gap = 3
    n = per_row or max(1, min(len(results), (total + gap) // (28 + gap)))
    width = max(20, (total - gap * (n - 1)) // n)
    multi = any(r.sample > 1 for r in results)  # só rotula "#n" quando há mais de uma amostra
    blocks = []
    for start in range(0, len(results), n):
        cols = [_column(r, width, multi) for r in results[start : start + n]]
        height = max(len(c) for c in cols)
        rows = [
            (" | ").join((c[i] if i < len(c) else "").ljust(width) for c in cols).rstrip() for i in range(height)
        ]
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


def _token_spans(result: SamplingResult) -> str:
    """Texto gerado com cada token pintado pela improbabilidade (mais vermelho = menos provável)."""
    spans = []
    for t in tokens_of(result):
        alts = " | ".join(f"{a.token!r} {a.prob:.1%}" for a in t.alternatives[:5])
        tip = html.escape(f"{t.token!r}: {t.prob:.1%}" + (f"\nalternativas: {alts}" if alts else ""))
        mark = "outline:1px solid #222;" if not t.is_top else ""
        spans.append(f'<span style="background:rgba(230,57,70,{1 - t.prob:.2f});{mark}" title="{tip}">{html.escape(t.token)}</span>')
    return f"<div class=tok>{''.join(spans)}</div>" if spans else ""


def to_html(results: list[SamplingResult], model: str, prompt: str) -> str:
    cards = []
    multi = any(r.sample > 1 for r in results)
    for r in results:
        if r.error:
            body = f"<p class=err>ERRO: {html.escape(r.error)}</p>"
        else:
            body = _token_spans(r) or f"<pre>{html.escape(r.text or '(resposta vazia)')}</pre>"
        title = html.escape(_title(r, multi))
        cards.append(f"<section><h2>{title}</h2><small>{html.escape(_stats(r))}</small>{body}</section>")
    return (
        "<!doctype html><meta charset=utf-8><title>Sampling playground</title>"
        "<style>body{font:15px system-ui;margin:1.5rem}header{margin-bottom:1rem}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}"
        "section{border:1px solid #ccc;border-radius:8px;padding:.8rem 1rem}h2{margin:.1rem 0;font-size:1rem}"
        "small{color:#666}.tok{white-space:pre-wrap;word-break:break-word;line-height:1.7}.tok span{padding:1px 0}pre{white-space:pre-wrap;word-break:break-word;font:inherit}.err{color:#b00020}</style>"
        f"<header><b>{html.escape(model)}</b><br><i>{html.escape(prompt)}</i></header><div class=grid>{''.join(cards)}</div>"
    )
