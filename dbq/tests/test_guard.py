import pytest

from dbq import guard
from dbq.guard import GuardError


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "  select * from usuarios;  ",
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "SHOW search_path",
        "EXPLAIN SELECT 1",
        "(SELECT 1) UNION (SELECT 2)",
        "SELECT 'a;b' FROM usuarios",
        "SELECT 1 -- ; DROP TABLE x",
        "SELECT \"update\" FROM t",
        "SELECT 'it''s; fine' AS x",
    ],
)
def test_aceita_consultas_de_leitura(sql):
    assert guard.check(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM usuarios",
        "UPDATE usuarios SET ativo = false",
        "INSERT INTO usuarios VALUES (1)",
        "DROP TABLE usuarios",
        "TRUNCATE usuarios",
        "ALTER TABLE usuarios ADD COLUMN x int",
        "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
        "SELECT * INTO nova FROM usuarios",
        "SELECT * FROM t FOR UPDATE",
        "PRAGMA query_only = OFF",
    ],
)
def test_rejeita_escrita_e_ddl(sql):
    with pytest.raises(GuardError):
        guard.check(sql)


def test_rejeita_multiplas_instrucoes():
    with pytest.raises(GuardError, match="uma instrução"):
        guard.check("SELECT 1; DROP TABLE usuarios")


def test_rejeita_ponto_e_virgula_escondido_em_string_mal_fechada():
    # Em SQL padrão, a barra invertida não escapa a aspa: o ';' está fora da string.
    with pytest.raises(GuardError):
        guard.check("SELECT 'x\\'; DROP TABLE t; --'")


def test_rejeita_comentario_executavel_mysql():
    with pytest.raises(GuardError, match="/\\*!"):
        guard.check("SELECT 1 /*! ; DROP TABLE t */")


def test_rejeita_consulta_vazia():
    with pytest.raises(GuardError, match="vazia"):
        guard.check("   ;  ")


def test_is_selectable():
    assert guard.is_selectable("SELECT 1")
    assert guard.is_selectable("with x as (select 1) select * from x")
    assert not guard.is_selectable("SHOW tables")
