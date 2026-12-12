import io
import json
import re

from logscope.cli import main
from logscope.core import analyze, parse_line, to_template

LOG = [
    "2026-01-02 10:00:00 INFO started",
    "2026-01-02 10:00:01 ERROR User 1 failed login",
    "2026-01-02 10:00:02 ERROR User 2 failed login",
    "2026-01-02 10:00:03 WARN slow query 1200ms",
    "2026-01-02 10:00:04 ERROR db timeout after 30s",
    "",
]


# --- templates ---------------------------------------------------------------

def test_numeros_viram_marcador():
    assert to_template("User 1234 failed login") == "User <NUM> failed login"


def test_mensagens_variaveis_caem_no_mesmo_grupo():
    assert to_template("User 1 failed login") == to_template("User 99 failed login")


def test_uuid_e_ip():
    t = to_template("req 3f2b8c1a-1111-4222-8333-444455556666 from 10.0.0.5:8080")
    assert t == "req <UUID> from <IP>"


def test_numero_com_unidade_preserva_o_sufixo():
    assert to_template("slow query 1200ms") == "slow query <NUM>ms"


def test_timestamp_no_meio_da_mensagem():
    assert to_template("expired at 2026-01-02T10:00:00Z") == "expired at <TS>"


# --- parsing -----------------------------------------------------------------

def test_detecta_nivel_em_texto():
    assert parse_line("2026-01-02 10:00:00 ERROR db timeout").level == "ERROR"


def test_normaliza_warning_e_critical():
    assert parse_line("WARNING disk low").level == "WARN"
    assert parse_line("CRITICAL down").level == "FATAL"


def test_json_por_linha():
    line = json.dumps({"level": "error", "msg": "payment failed", "id": 7})
    parsed = parse_line(line)
    assert parsed.level == "ERROR"
    assert parsed.message == "payment failed"


def test_linha_sem_nivel():
    assert parse_line("apenas uma linha qualquer").level is None


# --- analyze -----------------------------------------------------------------

def test_agrupa_e_ordena_por_frequencia():
    report = analyze(LOG)
    assert report.total_lines == 5
    top = report.groups[0]
    assert top.template == "User <NUM> failed login"
    assert top.level == "ERROR"
    assert top.count == 2


def test_filtra_por_nivel_minimo():
    report = analyze(LOG, min_level="error")
    assert all(g.level == "ERROR" for g in report.groups)
    assert sum(g.count for g in report.groups) == 3


def test_filtra_por_regex():
    report = analyze(LOG, pattern=re.compile("timeout"))
    assert sum(g.count for g in report.groups) == 1


# --- cli ---------------------------------------------------------------------

def test_cli_le_arquivo_e_gera_json(tmp_path):
    path = tmp_path / "app.log"
    path.write_text("ERROR boom 1\nERROR boom 2\nINFO ok\n", encoding="utf-8")
    out = io.StringIO()
    code = main([str(path), "--level", "error", "--json"], stdout=out)
    assert code == 0
    assert json.loads(out.getvalue())["groups"][0]["count"] == 2


def test_cli_le_stdin():
    out = io.StringIO()
    code = main(["-"], stdin=io.StringIO("ERROR x 1\nERROR x 2\n"), stdout=out)
    assert code == 0
    assert out.getvalue().splitlines()[0] == "2 linhas analisadas, 1 padrões distintos"


def test_cli_arquivo_inexistente(tmp_path):
    code = main([str(tmp_path / "nao-existe.log")], stdout=io.StringIO())
    assert code == 1
