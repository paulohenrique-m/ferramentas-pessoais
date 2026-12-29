"""Probabilidades dos tokens gerados (logprobs / top_logprobs do Ollama).

Importante: o Ollama informa a distribuição *bruta* do modelo naquele passo, a mesma para qualquer
``temperature``, ``top_k`` ou ``top_p`` (verificado com gpt-oss:20b, Ollama 0.40: probabilidades idênticas com
T=0, 0,5 e 1, com e sem filtros). O sampling só decide *qual* token dessa distribuição é sorteado. Por isso,
em cada passo mostramos a probabilidade do token escolhido e das alternativas; um token escolhido que não é o
mais provável (``*``) é o efeito visível de temperature alta e de top_p/top_k abertos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .compare import SamplingResult

MAX_TOP_LOGPROBS = 20


@dataclass(frozen=True)
class Alt:
    token: str
    logprob: float

    @property
    def prob(self) -> float:
        return math.exp(self.logprob)


@dataclass(frozen=True)
class TokenInfo:
    token: str
    logprob: float
    alternatives: tuple[Alt, ...] = field(default_factory=tuple)  # ordenadas da mais para a menos provável
    channel: str | None = None  # "analysis", "final"... em modelos com canais (formato harmony do gpt-oss)

    @property
    def prob(self) -> float:
        return math.exp(self.logprob)

    @property
    def is_top(self) -> bool:
        """O token escolhido é o mais provável entre as alternativas conhecidas?"""
        return not self.alternatives or self.logprob >= self.alternatives[0].logprob - 1e-9

    @property
    def is_special(self) -> bool:
        return self.token.startswith("<|") and self.token.endswith("|>")


def validate_top_logprobs(n: int) -> int:
    if not 1 <= n <= MAX_TOP_LOGPROBS:
        raise ValueError(f"top_logprobs deve estar entre 1 e {MAX_TOP_LOGPROBS}")
    return n


_END_MARKERS = {"<|end|>", "<|return|>", "<|start|>"}


def parse_logprobs(raw: Sequence[dict] | None) -> list[TokenInfo]:
    """Converte a lista ``logprobs`` da resposta do Ollama e marca o canal de cada token, se houver.

    No formato harmony (gpt-oss) a saída é ``<|channel|>NOME<|message|>texto<|end|>``: o raciocínio vem no
    canal ``analysis`` e a resposta no ``final``. Só os tokens do texto de cada mensagem recebem canal; os
    marcadores e o nome do canal ficam com ``channel=None``. Modelos sem esses marcadores não têm canais.
    """
    out: list[TokenInfo] = []
    channel: str | None = None
    state: str | None = None  # None | "name" (próximo token é o nome) | "header" (até <|message|>) | "body"
    for item in raw or []:
        tok = item["token"]
        alts = tuple(sorted((Alt(a["token"], a["logprob"]) for a in item.get("top_logprobs") or []), key=lambda a: -a.logprob))
        current = None
        if tok == "<|channel|>":
            state, channel = "name", None
        elif state == "name":
            channel, state = tok.strip(), "header"
        elif tok == "<|message|>":
            state = "body" if channel else None
        elif tok in _END_MARKERS:
            state, channel = None, None
        elif state == "body":
            current = channel
        out.append(TokenInfo(tok, item["logprob"], alts, current))
    return out


def answer_tokens(tokens: Sequence[TokenInfo], include_all: bool = False) -> list[TokenInfo]:
    """Só os tokens da resposta. Com canais (gpt-oss), descarta o raciocínio e os marcadores; sem canais,
    devolve tudo. ``include_all`` mantém tudo, inclusive raciocínio e tokens especiais."""
    if include_all:
        return list(tokens)
    if any(t.channel for t in tokens):
        return [t for t in tokens if t.channel == "final" and not t.is_special]
    return [t for t in tokens if not t.is_special]


def tokens_of(result: SamplingResult, include_all: bool = False) -> list[TokenInfo]:
    return answer_tokens(parse_logprobs(result.extra.get("logprobs")), include_all)


@dataclass(frozen=True)
class LogprobSummary:
    n_tokens: int
    mean_logprob: float
    perplexity: float
    off_top: int  # quantos tokens não eram o mais provável
    weakest: TokenInfo  # o token de menor probabilidade (onde o modelo mais "arriscou")


def summarize(tokens: Sequence[TokenInfo]) -> LogprobSummary | None:
    if not tokens:
        return None
    mean = sum(t.logprob for t in tokens) / len(tokens)
    return LogprobSummary(len(tokens), mean, math.exp(-mean), sum(not t.is_top for t in tokens), min(tokens, key=lambda t: t.logprob))


def _show(token: str) -> str:
    """Token legível numa linha: escapa quebras de linha e caracteres invisíveis (ex.: \\u202f)."""
    return repr(token)[1:-1].replace("\\'", "'") or "∅"


def format_token_probs(result: SamplingResult, top: int = 3, max_tokens: int = 40, include_all: bool = False) -> str:
    tokens = tokens_of(result, include_all)
    head = f"{result.config.name}" + (f" #{result.sample}" if result.sample > 1 else "")
    if not tokens:
        if result.extra.get("logprobs"):
            return f"{head}\n  (nenhum token de resposta: o limite de tokens acabou durante o raciocínio; aumente --num-predict ou use --all-tokens)"
        return f"{head}\n  (sem logprobs na resposta; peça com --logprobs N e use um Ollama que os suporte)"
    s = summarize(tokens)
    lines = [
        head,
        f"  {s.n_tokens} tokens · prob. média geométrica {math.exp(s.mean_logprob):.1%} · perplexidade {s.perplexity:.2f} "
        f"· {s.off_top} fora do mais provável (*) · menor: '{_show(s.weakest.token)}' ({s.weakest.prob:.1%})",
        f"  {'token':<16}{'prob':>7}  {'':<10} alternativas",
    ]
    for t in tokens[:max_tokens]:
        bar = "█" * round(t.prob * 10)
        alts = [a for a in t.alternatives if a.token != t.token][: max(top, 0)]
        alt_txt = "  ".join(f"'{_show(a.token)}' {a.prob:.1%}" for a in alts)
        lines.append(f"  {_show(t.token)[:15]:<16}{t.prob:>6.1%}  {bar:<10} {alt_txt}{' *' if not t.is_top else ''}")
    if len(tokens) > max_tokens:
        lines.append(f"  … mais {len(tokens) - max_tokens} tokens")
    return "\n".join(lines)


def format_all_token_probs(results: Sequence[SamplingResult], **kwargs) -> str:
    return "\n\n".join(format_token_probs(r, **kwargs) for r in results if not r.error)
