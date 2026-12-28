import asyncio
import json

import httpx
import pytest

from sampling_playground import PRESETS, SamplingConfig, compare_async, format_side_by_side, grid, to_html


def mock_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ollama.test")


def make_handler(calls, fail_temp=None):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        t = body["options"]["temperature"]
        if fail_temp is not None and t == fail_temp:
            return httpx.Response(500, json={"error": "falhou"})
        return httpx.Response(200, json={"response": f" texto T={t} seed={body['options']['seed']} ", "eval_count": 10, "eval_duration": 500_000_000})

    return handler


def test_config_validation_and_names():
    assert SamplingConfig(0.7, 0.9, 40).name == "T=0.7 p=0.9 k=40"
    assert PRESETS["determinístico"].name == "determinístico"
    for bad in (dict(temperature=-1), dict(top_p=0), dict(top_p=1.5), dict(top_k=-1)):
        with pytest.raises(ValueError):
            SamplingConfig(**bad)


def test_grid_is_cartesian_product():
    g = grid([0, 1], [0.5, 0.9], [10, 40])
    assert len(g) == 8
    assert {(c.temperature, c.top_p, c.top_k) for c in g} >= {(0, 0.5, 10), (1, 0.9, 40)}


def test_compare_sends_each_config_with_same_seed_in_order():
    calls = []
    cfgs = grid([0, 0.7, 1.3], [0.9], [40])
    results = asyncio.run(compare_async("m", "oi", cfgs, seed=7, client=mock_client(make_handler(calls))))
    assert len(calls) == 3
    assert sorted(c["options"]["temperature"] for c in calls) == [0, 0.7, 1.3]
    assert all(c["options"]["seed"] == 7 and c["options"]["top_p"] == 0.9 and c["options"]["top_k"] == 40 for c in calls)
    assert all(c["stream"] is False and c["prompt"] == "oi" for c in calls)
    assert [r.config.temperature for r in results] == [0, 0.7, 1.3]  # ordem das configurações preservada
    assert results[0].text == "texto T=0 seed=7" and results[0].tokens_per_s == 20 and results[0].completion_tokens == 10


def test_samples_use_different_seeds():
    calls = []
    results = asyncio.run(compare_async("m", "p", [SamplingConfig()], samples=3, seed=10, client=mock_client(make_handler(calls))))
    assert [r.seed for r in results] == [10, 11, 12] and [r.sample for r in results] == [1, 2, 3]


def test_requests_run_concurrently():
    state = {"now": 0, "peak": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        return httpx.Response(200, json={"response": "ok"})

    cfgs = grid([0, 0.5, 1, 1.5], [0.9], [40])
    asyncio.run(compare_async("m", "p", cfgs, client=mock_client(handler)))
    assert state["peak"] == 4
    state["peak"] = 0
    asyncio.run(compare_async("m", "p", cfgs, max_parallel=2, client=mock_client(handler)))
    assert state["peak"] == 2


def test_one_failure_does_not_lose_the_others():
    results = asyncio.run(compare_async("m", "p", grid([0, 1], [0.9], [40]), client=mock_client(make_handler([], fail_temp=1))))
    assert results[0].error is None and results[1].error.startswith("HTTPStatusError")


def test_compare_validates_input():
    with pytest.raises(ValueError):
        asyncio.run(compare_async("m", "p", [], client=mock_client(make_handler([]))))
    with pytest.raises(ValueError):
        asyncio.run(compare_async("m", "p", [SamplingConfig()], samples=0, client=mock_client(make_handler([]))))


def test_side_by_side_layout_and_html():
    cfgs = grid([0, 1.2], [0.9], [40])
    results = asyncio.run(compare_async("m", "p", cfgs, client=mock_client(make_handler([]))))
    results[1].error, results[1].text = "boom", ""
    out = format_side_by_side(results, total_width=70)
    lines = out.splitlines()
    assert "T=0 p=0.9 k=40" in lines[0] and "T=1.2 p=0.9 k=40" in lines[0] and " | " in lines[0]  # colunas lado a lado
    assert "ERRO: boom" in out and "texto T=0 seed=42" in out
    assert all(len(ln) <= 70 for ln in lines)
    narrow = format_side_by_side(results * 3, total_width=60, per_row=2).split("\n\n")
    assert len(narrow) == 3  # 6 resultados em faixas de 2
    page = to_html(results, "m<x>", "p & q")
    assert "m&lt;x&gt;" in page and "p &amp; q" in page and "<section>" in page and "ERRO: boom" in page


def test_sample_label_shown_for_every_sample_when_multiple():
    one = asyncio.run(compare_async("m", "p", [SamplingConfig()], samples=1, client=mock_client(make_handler([]))))
    assert "#1" not in format_side_by_side(one, 80)
    many = asyncio.run(compare_async("m", "p", [SamplingConfig()], samples=2, client=mock_client(make_handler([]))))
    out = format_side_by_side(many, 100)
    assert "#1" in out and "#2" in out
