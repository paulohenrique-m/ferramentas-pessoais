import asyncio
import json
import math

import httpx
import pytest

from sampling_playground import (
    SamplingConfig,
    compare_async,
    format_token_probs,
    parse_logprobs,
    summarize,
    to_html,
    tokens_of,
)
from sampling_playground.__main__ import main
from sampling_playground.compare import SamplingResult, build_body


def lp(token, p, alts=()):
    """Item no formato do Ollama: token escolhido com prob p e alternativas [(token, prob)]."""
    return {
        "token": token,
        "logprob": math.log(p),
        "bytes": list(token.encode()),
        "top_logprobs": [{"token": t, "logprob": math.log(q), "bytes": list(t.encode())} for t, q in alts],
    }


HARMONY = [
    lp("<|channel|>", 1.0), lp("analysis", 0.99), lp("<|message|>", 1.0),
    lp("Pensando", 0.6), lp(" alto", 0.5), lp("<|end|>", 0.9), lp("<|start|>", 1.0), lp("assistant", 1.0),
    lp("<|channel|>", 1.0), lp("final", 0.99), lp("<|message|>", 1.0),
    lp("Paris", 0.8, [("Paris", 0.8), ("Lyon", 0.1)]),
    lp(".", 0.3, [("!", 0.5), (".", 0.3), ("?", 0.1)]),  # sorteou o 2º mais provável
]


def result_with(raw):
    r = SamplingResult(SamplingConfig(1.4, 0.95, 100), 1, 42, text="Paris.")
    r.extra = {"logprobs": raw}
    return r


def test_body_requests_logprobs_within_limits():
    body = build_body("m", "p", SamplingConfig(), 1, 10, logprobs=20)
    assert body["logprobs"] is True and body["top_logprobs"] == 20
    assert "logprobs" not in build_body("m", "p", SamplingConfig(), 1, 10)
    for bad in (21, -1):
        with pytest.raises(ValueError):
            build_body("m", "p", SamplingConfig(), 1, 10, logprobs=bad)


def test_parse_marks_channels_and_filters_answer():
    toks = parse_logprobs(HARMONY)
    channels = {t.token: t.channel for t in toks if t.channel}
    assert channels == {"Pensando": "analysis", " alto": "analysis", "Paris": "final", ".": "final"}
    assert [t.token for t in tokens_of(result_with(HARMONY))] == ["Paris", "."]  # sem raciocínio, marcadores e nomes
    assert len(tokens_of(result_with(HARMONY), include_all=True)) == len(HARMONY)


def test_models_without_channels_keep_all_regular_tokens():
    raw = [lp("Olá", 0.9), lp(" mundo", 0.4), lp("<|im_end|>", 1.0)]
    assert [t.token for t in tokens_of(result_with(raw))] == ["Olá", " mundo"]  # especiais saem; o resto fica


def test_token_probabilities_and_off_top_flag():
    paris, dot = [t for t in parse_logprobs(HARMONY) if t.channel == "final"]
    assert paris.prob == pytest.approx(0.8) and paris.is_top
    assert dot.prob == pytest.approx(0.3) and not dot.is_top  # '!' era mais provável
    assert [a.token for a in dot.alternatives] == ["!", ".", "?"]  # ordenadas por probabilidade


def test_summary_numbers():
    s = summarize(tokens_of(result_with(HARMONY)))
    assert s.n_tokens == 2 and s.off_top == 1 and s.weakest.token == "."
    assert s.mean_logprob == pytest.approx((math.log(0.8) + math.log(0.3)) / 2)
    assert s.perplexity == pytest.approx(math.exp(-s.mean_logprob))
    assert summarize([]) is None


def test_format_shows_probs_alternatives_and_marker():
    out = format_token_probs(result_with(HARMONY), top=2)
    assert "T=1.4 p=0.95 k=100" in out and "80.0%" in out and "30.0%" in out
    assert "'!' 50.0%" in out and "'?' 10.0%" in out
    dot_line = next(ln for ln in out.splitlines() if ln.startswith("  .") or ln.strip().startswith("."))
    assert dot_line.rstrip().endswith("*")
    assert "perplexidade" in out and "fora do mais provável" in out


def test_format_explains_empty_cases():
    truncated = [lp("<|channel|>", 1.0), lp("analysis", 1.0), lp("<|message|>", 1.0), lp("Pen", 0.5)]
    assert "durante o raciocínio" in format_token_probs(result_with(truncated))
    assert "sem logprobs" in format_token_probs(result_with(None))


def test_html_colors_tokens_by_probability():
    page = to_html([result_with(HARMONY)], "m", "p")
    assert 'title="' in page and "alternativas" in page
    assert "rgba(230,57,70,0.20)" in page  # Paris, prob 0.8 -> pouco vermelho
    assert "outline:1px solid" in page  # token fora do mais provável sublinhado


def test_end_to_end_with_mocked_ollama():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.update(body)
        return httpx.Response(200, json={"response": "Paris.", "eval_count": 2, "logprobs": HARMONY})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://o.test")
    res = asyncio.run(compare_async("m", "p", [SamplingConfig(0, 1.0, 1), SamplingConfig(1.4, 0.95, 100)], logprobs=5, client=client))
    assert seen["logprobs"] is True and seen["top_logprobs"] == 5
    assert all(len(tokens_of(r)) == 2 for r in res)
    with pytest.raises(ValueError):
        asyncio.run(compare_async("m", "p", [SamplingConfig()], logprobs=25, client=client))


def test_cli_rejects_out_of_range_logprobs():
    with pytest.raises(SystemExit):
        main(["-m", "m", "-p", "p", "--logprobs", "21"])
