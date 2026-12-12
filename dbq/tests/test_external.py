"""Testes contra servidores reais. Pulados quando a variável de URL não está definida.

Para rodar, defina a URL de um banco de teste (de preferência um usuário somente-leitura):

    DBQ_TEST_POSTGRES_URL=postgresql://leitor:senha@localhost:5432/teste
    DBQ_TEST_MYSQL_URL=mysql://leitor:senha@localhost:3306/teste
    DBQ_TEST_ORACLE_URL=oracle://leitor:senha@localhost:1521/?service_name=XEPDB1

Os testes só leem. Eles checam o comportamento do adaptador e a segunda barreira
(o banco recusa escrita), sem criar nem alterar nada.
"""

import os

import pytest
from sqlalchemy.exc import SQLAlchemyError

from dbq.adapters.registry import create_adapter
from dbq.guard import GuardError

CASES = [
    pytest.param("DBQ_TEST_POSTGRES_URL", id="postgresql"),
    pytest.param("DBQ_TEST_MYSQL_URL", id="mysql"),
    pytest.param("DBQ_TEST_ORACLE_URL", id="oracle"),
]


@pytest.mark.parametrize("env_var", CASES)
def test_consulta_de_leitura_e_limite(env_var):
    url = os.environ.get(env_var)
    if not url:
        pytest.skip(f"defina {env_var} para rodar")
    adapter = create_adapter(url)
    try:
        result = adapter.run("SELECT 1 AS um", 5)
        assert result.columns == ["um"]
        assert result.rows == [{"um": 1}]
        assert adapter.table_names() is not None
    finally:
        adapter.engine.dispose()


@pytest.mark.parametrize("env_var", CASES)
def test_guard_bloqueia_escrita(env_var):
    url = os.environ.get(env_var)
    if not url:
        pytest.skip(f"defina {env_var} para rodar")
    adapter = create_adapter(url)
    try:
        with pytest.raises(GuardError):
            adapter.run("DELETE FROM qualquer_tabela", 5)
    finally:
        adapter.engine.dispose()


@pytest.mark.parametrize("env_var", CASES)
def test_banco_recusa_escrita_sem_a_validacao(env_var):
    url = os.environ.get(env_var)
    if not url:
        pytest.skip(f"defina {env_var} para rodar")
    adapter = create_adapter(url)
    try:
        with pytest.raises(SQLAlchemyError), adapter.connect() as conn:
            conn.exec_driver_sql("CREATE TABLE dbq_teste_escrita (x integer)")
    finally:
        adapter.engine.dispose()
