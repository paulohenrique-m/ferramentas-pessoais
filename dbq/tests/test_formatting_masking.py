import json
from datetime import datetime

from dbq.formatting import format_rows, to_csv, to_table
from dbq.masking import Masker

ROWS = [
    {"id": 1, "nome": "Ana", "email": None},
    {"id": 2, "nome": 'Bruno, "B"', "email": "b@x.com"},
]
COLUMNS = ["id", "nome", "email"]


def test_csv_escapa_virgulas_e_aspas():
    lines = to_csv(ROWS, COLUMNS).split("\n")
    assert lines[0] == "id,nome,email"
    assert lines[1] == "1,Ana,"
    assert lines[2] == '2,"Bruno, ""B""",b@x.com'


def test_tabela_mostra_null():
    text = to_table(ROWS, COLUMNS)
    assert "NULL" in text
    assert len(text.split("\n")) == 4


def test_tabela_sem_linhas_mostra_cabecalho():
    assert to_table([], ["id", "nome"]).split("\n")[0] == "id  nome"


def test_json_serializa_datas():
    rows = [{"quando": datetime(2026, 1, 2, 10, 0)}]
    data = json.loads(format_rows(rows, ["quando"], "json"))
    assert data[0]["quando"].startswith("2026-01-02")


def test_formato_invalido():
    try:
        format_rows(ROWS, COLUMNS, "xml")
    except ValueError as exc:
        assert "xml" in str(exc)
    else:
        raise AssertionError("esperava ValueError")


def test_mascara_colunas_sensiveis():
    masker = Masker()
    rows = [{"id": 1, "email": "a@b.com", "senha_hash": "abc", "user_email": "x", "nome": "Ana"}]
    columns = list(rows[0])
    masked = masker.mask_rows(rows, columns)[0]
    assert masked["email"] == "***"
    assert masked["senha_hash"] == "***"
    assert masked["user_email"] == "***"
    assert masked["nome"] == "Ana"
    assert masked["id"] == 1


def test_mascara_nao_altera_null():
    masked = Masker().mask_rows([{"email": None}], ["email"])[0]
    assert masked["email"] is None


def test_padroes_extras_do_config():
    masker = Masker(["matricula"])
    assert masker.is_sensitive("matricula_funcionario")
    assert not masker.is_sensitive("nome")


def test_nao_mascara_falsos_positivos_comuns():
    masker = Masker()
    for name in ("id", "nome", "total", "criado_em", "status"):
        assert not masker.is_sensitive(name), name
