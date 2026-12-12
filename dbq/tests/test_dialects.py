"""Testes sem servidor: SQL e configuração específicos de cada dialeto."""

import pytest

from dbq.adapters.registry import create_adapter
from dbq.adapters.oracle import OracleAdapter
from dbq.adapters.postgres import PostgresAdapter
from dbq.adapters.mysql import MySQLAdapter
from dbq.adapters.sqlite import SQLiteAdapter


def test_postgres_sessao_somente_leitura():
    adapter = create_adapter("postgresql://u:p@localhost/db")
    assert isinstance(adapter, PostgresAdapter)
    assert "READ ONLY" in adapter.session_setup_sql


def test_mariadb_usa_adaptador_mysql():
    adapter = create_adapter("mariadb://u:p@localhost/db")
    assert isinstance(adapter, MySQLAdapter)
    assert adapter.session_setup_sql == "SET SESSION TRANSACTION READ ONLY"


def test_oracle_usa_transacao_somente_leitura():
    adapter = create_adapter("oracle://u:p@localhost:1521/?service_name=XE")
    assert isinstance(adapter, OracleAdapter)
    assert adapter.txn_setup_sql == "SET TRANSACTION READ ONLY"
    assert adapter.session_setup_sql is None


def test_limit_postgres_e_mysql():
    pg = create_adapter("postgresql://u:p@localhost/db")
    my = create_adapter("mysql://u:p@localhost/db")
    assert pg.limit_sql("SELECT 1", 5).endswith("LIMIT 5")
    assert my.limit_sql("SELECT 1", 5).endswith("LIMIT 5")


def test_limit_oracle_usa_fetch_first():
    adapter = create_adapter("oracle://u:p@localhost:1521/?service_name=XE")
    assert adapter.limit_sql("SELECT 1 FROM dual", 5).endswith("FETCH FIRST 5 ROWS ONLY")


def test_oracle_nao_suporta_explain_com_mensagem_clara():
    adapter = create_adapter("oracle://u:p@localhost:1521/?service_name=XE")
    with pytest.raises(NotImplementedError, match="PLAN_TABLE"):
        adapter.explain("SELECT 1 FROM dual")


def test_scheme_desconhecido():
    with pytest.raises(ValueError, match="não suportado"):
        create_adapter("mongodb://localhost/db")


def test_sqlite_inexistente_falha_antes_de_criar_arquivo(tmp_path):
    missing = tmp_path / "nao-existe.db"
    with pytest.raises(FileNotFoundError):
        create_adapter(f"sqlite:///{missing.as_posix()}")
    assert not missing.exists()


def test_sqlite_detecta_varredura_completa():
    adapter = SQLiteAdapter.__new__(SQLiteAdapter)  # só o padrão de regex
    assert adapter.has_full_scan(["0 | 0 | 0 | SCAN pedidos"])
    assert not adapter.has_full_scan(["0 | 0 | 0 | SEARCH pedidos USING INDEX idx_pedidos_usuario (usuario_id=?)"])


def test_postgres_detecta_seq_scan():
    adapter = PostgresAdapter.__new__(PostgresAdapter)
    assert adapter.has_full_scan(["Seq Scan on pedidos  (cost=0.00..1.00)"])
