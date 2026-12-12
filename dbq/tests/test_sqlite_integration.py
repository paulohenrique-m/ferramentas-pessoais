"""Testes de integração com SQLite real: sem servidor, rodam em qualquer máquina."""

import sqlite3

import pytest
from sqlalchemy.exc import OperationalError

from dbq.adapters.registry import create_adapter
from dbq.cli import main
from dbq.commands import cmd_diff, cmd_erd, cmd_relations, cmd_search, cmd_sample
from dbq.masking import Masker
from helpers import build_sample_db


@pytest.fixture
def adapter(sqlite_url):
    a = create_adapter(sqlite_url)
    yield a
    a.engine.dispose()


def test_lista_tabelas(adapter):
    assert adapter.table_names() == ["pedidos", "usuarios"]


def test_describe_inclui_fk_indice_e_estimativa(adapter):
    pedidos = adapter.load_table("pedidos")
    assert pedidos.primary_key == ("id",)
    assert pedidos.foreign_keys[0].ref_table == "usuarios"
    assert pedidos.foreign_keys[0].columns == ("usuario_id",)
    assert any(i.name == "idx_pedidos_usuario" for i in pedidos.indexes)


def test_describe_tabela_inexistente(adapter):
    with pytest.raises(LookupError):
        adapter.load_table("nao_existe")


def test_load_schema_traz_todas_as_tabelas(adapter):
    schema = adapter.load_schema()
    assert set(schema.tables) == {"pedidos", "usuarios"}
    assert schema.tables["usuarios"].column("email") is not None


def test_search_acha_coluna(adapter):
    out = cmd_search(adapter.load_schema(), "email")
    assert "usuarios.email" in out.text


def test_relations_mostra_entrada_e_saida(adapter):
    schema = adapter.load_schema()
    out = cmd_relations(schema, "usuarios").text
    assert "<- pedidos(usuario_id) aponta para usuarios(id)" in out
    out_pedidos = cmd_relations(schema, "pedidos").text
    assert "-> pedidos(usuario_id) aponta para usuarios(id)" in out_pedidos


def test_sample_mascara_dados_sensiveis(adapter):
    out = cmd_sample(adapter, "usuarios", None, 2, Masker())
    assert "***" in out.text
    assert "h1" not in out.text
    assert "Ana" in out.text
    assert out.note == "(amostra limitada a 2 linhas)"


def test_query_respeita_limite_e_sinaliza_truncamento(adapter):
    result = adapter.run("SELECT * FROM pedidos", 2)
    assert len(result.rows) == 2
    assert result.truncated is True


def test_query_sem_truncamento(adapter):
    result = adapter.run("SELECT * FROM pedidos", 10)
    assert len(result.rows) == 3
    assert result.truncated is False


def test_guard_bloqueia_antes_de_enviar(adapter):
    from dbq.guard import GuardError

    with pytest.raises(GuardError):
        adapter.run("DELETE FROM usuarios", 10)


def test_banco_recusa_escrita_mesmo_sem_a_validacao(adapter, sample_db):
    # Segunda barreira: a sessão do próprio SQLite está em modo somente-leitura.
    with pytest.raises(OperationalError), adapter.connect() as conn:
        conn.exec_driver_sql("DELETE FROM usuarios")
    with sqlite3.connect(sample_db) as check:
        assert check.execute("SELECT COUNT(*) FROM usuarios").fetchone()[0] == 3


def test_explain_detecta_varredura_completa(adapter):
    out = adapter.explain("SELECT * FROM pedidos")
    assert adapter.has_full_scan(out)


def test_explain_usa_indice_quando_ha_filtro(adapter):
    out = adapter.explain("SELECT * FROM pedidos WHERE usuario_id = 1")
    assert not adapter.has_full_scan(out)


def test_erd_gera_mermaid_com_relacao(adapter):
    text = cmd_erd(adapter.load_schema()).text
    assert text.startswith("erDiagram")
    assert "usuarios ||--o{ pedidos" in text


def test_erd_filtra_por_tabela(adapter):
    text = cmd_erd(adapter.load_schema(), only_table="usuarios").text
    assert "pedidos" in text and "usuarios" in text


def test_diff_detecta_diferencas(tmp_path, sample_db):
    other = build_sample_db(tmp_path / "outra.db")
    con = sqlite3.connect(other)
    con.executescript("ALTER TABLE usuarios ADD COLUMN ativo INTEGER; CREATE TABLE logs (id INTEGER);")
    con.commit()
    con.close()

    a = create_adapter(f"sqlite:///{sample_db.as_posix()}")
    b = create_adapter(f"sqlite:///{other.as_posix()}")
    try:
        out = cmd_diff(a.load_schema(), b.load_schema(), "A", "B").text
    finally:
        a.engine.dispose()
        b.engine.dispose()
    assert "+ logs" in out
    assert "+ usuarios.ativo" in out


def test_cli_query_csv_ponta_a_ponta(tmp_path, sqlite_url):
    config = tmp_path / "dbq.toml"
    config.write_text('[profiles.local]\nurl_env = "LOJA_URL"\n', encoding="utf-8")
    out, err = _Buffer(), _Buffer()
    code = main(
        ["--config", str(config), "--profile", "local", "query", "SELECT id, total FROM pedidos", "--format", "csv"],
        env={"LOJA_URL": sqlite_url},
        cwd=tmp_path,
        home=tmp_path,
        stdout=out,
        stderr=err,
    )
    assert code == 0
    assert out.getvalue().splitlines()[0] == "id,total"
    assert err.getvalue() == ""


def test_cli_erro_claro_para_perfil_inexistente(tmp_path):
    out, err = _Buffer(), _Buffer()
    code = main(
        ["--profile", "nao-existe", "tables"],
        env={},
        cwd=tmp_path,
        home=tmp_path,
        stdout=out,
        stderr=err,
    )
    assert code == 1
    assert "não existe" in err.getvalue()


def test_cli_describe_ponta_a_ponta(tmp_path, sqlite_url):
    out, err = _Buffer(), _Buffer()
    code = main(
        ["describe", "usuarios"],
        env={"DATABASE_URL": sqlite_url},
        cwd=tmp_path,
        home=tmp_path,
        stdout=out,
        stderr=err,
    )
    assert code == 0
    assert "Tabela: usuarios" in out.getvalue()
    assert "email" in out.getvalue()


class _Buffer:
    def __init__(self):
        self._parts = []

    def write(self, text):
        self._parts.append(text)

    def getvalue(self):
        return "".join(self._parts)
