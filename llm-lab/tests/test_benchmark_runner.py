import json

import httpx
import pytest

from model_benchmark import TASKS, DEFAULT_OPTIONS, run_benchmark, select_tasks


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama.test")


def fake_ollama(calls, models=("m1:latest", "m2:7b"), fail=()):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in models]})
        body = json.loads(request.content)
        calls.append(body)
        if body["model"] in fail:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={
                "response": f"  resposta de {body['model']}  ",
                "thinking": "pensei",
                "total_duration": 2_000_000_000,
                "load_duration": 500_000_000,
                "prompt_eval_count": 20,
                "eval_count": 50,
                "eval_duration": 1_000_000_000,
            },
        )

    return handler


def test_task_set_is_valid_and_fixed():
    ids = [t.id for t in TASKS]
    assert len(ids) == len(set(ids))
    assert {t.kind for t in TASKS} == {"json", "exact", "regex"}
    assert all(t.prompt.strip() for t in TASKS)


def test_select_tasks():
    assert select_tasks(None) == list(TASKS)
    assert {t.kind for t in select_tasks(["json"])} == {"json"}
    assert [t.id for t in select_tasks(["exato_conta"])] == ["exato_conta"]
    with pytest.raises(ValueError, match="desconhecida"):
        select_tasks(["nao-existe"])


def test_runs_every_task_in_every_model_with_metrics():
    calls = []
    tasks = select_tasks(["exact"])
    recs = run_benchmark(["m1", "m2:7b"], tasks, repeats=2, client=make_client(fake_ollama(calls)))
    assert len(recs) == 2 * len(tasks) * 2
    assert [c["model"] for c in calls][: len(tasks) * 2] == ["m1"] * (len(tasks) * 2)  # um modelo por vez
    r = recs[0]
    assert r.response == "resposta de m1" and r.thinking == "pensei"
    assert r.total_ms == 2000 and r.load_ms == 500 and r.tokens_per_s == 50
    assert r.prompt_tokens == 20 and r.completion_tokens == 50 and r.wall_ms > 0 and r.error is None
    assert calls[0]["stream"] is False and calls[0]["options"] == DEFAULT_OPTIONS


def test_options_and_think_are_forwarded():
    calls = []
    run_benchmark(["m1"], select_tasks(["exato_conta"]), options={"num_predict": 99}, think="low",
                  client=make_client(fake_ollama(calls)))
    assert calls[0]["options"]["num_predict"] == 99 and calls[0]["options"]["temperature"] == 0
    assert calls[0]["think"] == "low"


def test_missing_model_and_http_error_are_recorded_not_raised():
    calls = []
    recs = run_benchmark(["fantasma", "m2:7b"], select_tasks(["exato_conta"]), client=make_client(fake_ollama(calls, fail=("m2:7b",))))
    assert recs[0].task_id == "*" and "não instalado" in recs[0].error
    assert recs[1].error.startswith("HTTPStatusError") and recs[1].response == ""
    assert [c["model"] for c in calls] == ["m2:7b"]  # o modelo ausente nem é chamado


def test_unreachable_ollama_raises_clear_error():
    def refuse(request):
        raise httpx.ConnectError("recusou")

    with pytest.raises(RuntimeError, match="ollama serve"):
        run_benchmark(["m"], select_tasks(["exact"]), client=make_client(refuse))
