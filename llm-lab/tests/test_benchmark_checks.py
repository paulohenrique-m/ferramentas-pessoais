import json
import sqlite3
import sys
from pathlib import Path

import httpx
import pytest

from model_benchmark import TASKS, RunRecord, run_check, save_results, score, select_tasks, summarize
from model_benchmark.checks import check_exact, check_json, check_regex
from model_benchmark.storage import COLUMNS, LOCAL_SCHEMA, find_inspector_db_module, to_rows

T = {t.id: t for t in TASKS}


def test_json_valid_and_fields():
    ok = '{"nome": "marina souza", "idade": 34.0, "cidade": "Recife"}'
    assert run_check(T["json_pessoa"], ok).passed  # texto sem diferenciar caixa; 34.0 == 34
    fenced = '```json\n{"nome":"Marina Souza","idade":34,"cidade":"Recife"}\n```'
    assert run_check(T["json_pessoa"], fenced).passed


@pytest.mark.parametrize(
    "response,fragment",
    [
        ("Claro! Aqui está: {}", "JSON inválido"),
        ('{"nome":"Marina Souza","idade":34}', "falta a chave 'cidade'"),
        ('{"nome":"Marina Souza","idade":"34","cidade":"Recife"}', "idade"),  # número como texto
        ('[{"nome":"x"}]', "objeto"),
        ("", "vazia"),
    ],
)
def test_json_failures(response, fragment):
    r = run_check(T["json_pessoa"], response)
    assert not r.passed and fragment in r.detail


def test_json_required_keys():
    ok = '{"produto": "canetas azuis", "quantidade": 3, "preco_unitario": 2.5}'
    assert run_check(T["json_pedido"], ok).passed
    assert "produto" in run_check(T["json_pedido"], '{"quantidade": 3, "preco_unitario": 2.5}').detail


def test_exact_normalizes_only_decoration():
    for good in ["391", " 391 ", "391.", '"391"', "`391`"]:
        assert run_check(T["exato_conta"], good).passed
    assert run_check(T["exato_capital"], "canberra").passed
    assert not run_check(T["exato_conta"], "O resultado é 391").passed  # texto extra falha
    assert not run_check(T["exato_conta"], "392").passed
    assert check_exact("ananab", {"answer": "ananab"}).passed


def test_regex_requires_whole_response():
    assert run_check(T["regex_data"], "2026-12-25").passed
    assert not run_check(T["regex_data"], "A data é 2026-12-25").passed
    assert run_check(T["regex_email"], "maria.silva@exemplo.com.br").passed
    assert not run_check(T["regex_email"], "maria arroba exemplo").passed
    assert not run_check(T["regex_email"], "coração@flor-de-luz.com").passed  # \w aceitaria acentos; o e-mail é ASCII
    assert run_check(T["regex_telefone"], "(11) 91234-5678").passed
    assert not run_check(T["regex_telefone"], "11 91234-5678").passed
    assert check_regex("ok", {"pattern": "ok"}).passed


def test_all_tasks_have_a_passing_answer_and_a_failing_one():
    good = {
        "json_pessoa": '{"nome":"Marina Souza","idade":34,"cidade":"Recife"}',
        "json_pedido": '{"produto":"canetas","quantidade":3,"preco_unitario":2.5}',
        "exato_conta": "391", "exato_capital": "Canberra", "exato_inverso": "ananab",
        "regex_email": "a@b.com", "regex_data": "2026-12-25", "regex_telefone": "(21) 98888-7777",
    }
    assert set(good) == set(T)
    for tid, answer in good.items():
        assert run_check(T[tid], answer).passed, tid
        assert not run_check(T[tid], "não sei").passed, tid


def test_score_and_summarize_skip_errors():
    recs = [
        RunRecord("m1", "exato_conta", 1, response="391"),
        RunRecord("m1", "json_pessoa", 1, response="nada"),
        RunRecord("m2", "exato_conta", 1, error="HTTPStatusError: 500"),
        RunRecord("fantasma", "*", 0, error="modelo não instalado"),
    ]
    scored = score(recs, select_tasks(None))
    assert [s.passed for s in scored] == [True, False, None, None]
    summary = summarize(scored)
    assert set(summary) == {"m1"}  # modelos que só deram erro não entram na taxa
    assert summary["m1"]["rate"] == 0.5 and summary["m1"]["by_kind"] == {"exact": 1.0, "json": 0.0}


# ------------------------------------------------------------------ armazenamento
def scored_sample():
    recs = [RunRecord("m1", "exato_conta", 1, response="391", wall_ms=120.0, tokens_per_s=50.0),
            RunRecord("m1", "regex_data", 1, error="boom")]
    return score(recs, select_tasks(None))


def test_local_fallback_when_no_inspector(tmp_path):
    db = tmp_path / "b.db"
    where, batch, n = save_results(scored_sample(), batch="b1", local_db=db)
    assert "SQLite local" in where and batch == "b1" and n == 2
    rows = sqlite3.connect(db).execute("select model, task_id, kind, passed, error from benchmark_runs order by id").fetchall()
    assert rows == [("m1", "exato_conta", "exact", 1, None), ("m1", "regex_data", "regex", None, "boom")]


def test_no_inspector_folder_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_INSPECTOR_DIR", str(tmp_path / "nao-existe"))
    assert find_inspector_db_module() is None


INSPECTOR = Path(__file__).resolve().parents[2] / "llm-inspector"


@pytest.mark.skipif(not (INSPECTOR / "db.py").is_file(), reason="llm-inspector não está ao lado do llm-lab")
def test_saves_into_inspector_db(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_INSPECTOR_DB", str(tmp_path / "requests.db"))
    where, batch, n = save_results(scored_sample())
    assert "llm-inspector" in where and n == 2
    con = sqlite3.connect(tmp_path / "requests.db")
    assert con.execute("select count(*), sum(passed) from benchmark_runs where batch = ?", (batch,)).fetchone() == (2, 1)
    # e os dados voltam pela API do próprio llm-inspector
    sys.path.insert(0, str(INSPECTOR))
    import importlib.util

    spec = importlib.util.spec_from_file_location("insp_db_check", INSPECTOR / "db.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert {r["task_id"] for r in mod.load_benchmark()} == {"exato_conta", "regex_data"}


@pytest.mark.skipif(not (INSPECTOR / "db.py").is_file(), reason="llm-inspector não está ao lado do llm-lab")
def test_local_schema_matches_inspector_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_INSPECTOR_DB", str(tmp_path / "i.db"))
    save_results(scored_sample())
    local = sqlite3.connect(tmp_path / "l.db")
    local.execute(LOCAL_SCHEMA)
    cols = lambda con: [r[1:3] for r in con.execute("pragma table_info(benchmark_runs)")]  # noqa: E731
    assert cols(local) == cols(sqlite3.connect(tmp_path / "i.db"))
    assert set(COLUMNS) <= {c for c, _ in cols(local)}


def test_to_rows_has_all_columns():
    row = to_rows(scored_sample(), "b")[0]
    assert set(row) == set(COLUMNS) and row["prompt"] and row["kind"] == "exact"
