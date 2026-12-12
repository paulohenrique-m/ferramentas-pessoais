import pytest

from dbq.cache import cache_file, get_schema
from dbq.config import Config, parse_config, resolve_url
from dbq.model import Column, ForeignKey, Schema, Table


def test_parse_config_completo():
    cfg = parse_config(
        {
            "profiles": {"local": {"url_env": "LOCAL_DATABASE_URL"}},
            "masking": {"patterns": ["matricula"]},
            "cache": {"ttl_seconds": 30},
        }
    )
    assert cfg.profiles == {"local": "LOCAL_DATABASE_URL"}
    assert cfg.masking_patterns == ("matricula",)
    assert cfg.cache_ttl == 30


def test_parse_config_rejeita_perfil_sem_url_env():
    with pytest.raises(ValueError, match="url_env"):
        parse_config({"profiles": {"a": {}}})


def test_parse_config_rejeita_regex_invalida():
    with pytest.raises(ValueError, match="inválido"):
        parse_config({"masking": {"patterns": ["("]}})


def test_parse_config_rejeita_ttl_negativo():
    with pytest.raises(ValueError, match="ttl_seconds"):
        parse_config({"cache": {"ttl_seconds": -1}})


def test_resolve_url_por_perfil():
    cfg = Config(profiles={"staging": "STAGING_DATABASE_URL"})
    assert resolve_url("staging", cfg, {"STAGING_DATABASE_URL": "sqlite:///x.db"}) == "sqlite:///x.db"


def test_resolve_url_perfil_inexistente():
    with pytest.raises(ValueError, match="não existe"):
        resolve_url("prod", Config(), {})


def test_resolve_url_variavel_ausente():
    cfg = Config(profiles={"staging": "STAGING_DATABASE_URL"})
    with pytest.raises(ValueError, match="STAGING_DATABASE_URL"):
        resolve_url("staging", cfg, {})


def test_resolve_url_database_url_padrao():
    assert resolve_url(None, Config(), {"DATABASE_URL": "sqlite:///a.db"}) == "sqlite:///a.db"


def test_schema_serializa_e_volta_igual():
    table = Table(
        name="pedidos",
        columns=[Column("id", "INTEGER", nullable=False), Column("usuario_id", "INTEGER")],
        primary_key=("id",),
        foreign_keys=[ForeignKey(columns=("usuario_id",), ref_table="usuarios", ref_columns=("id",))],
        estimated_rows=42,
    )
    schema = Schema({"pedidos": table})
    assert Schema.from_dict(schema.to_dict()) == schema


class _FakeAdapter:
    def __init__(self):
        self.calls = 0

    def load_schema(self, schema):
        self.calls += 1
        return Schema({"t": Table(name="t")})


def test_cache_reaproveita_dentro_do_ttl(tmp_path):
    adapter = _FakeAdapter()
    kwargs = dict(profile="local", schema=None, ttl=60, refresh=False, cache_dir=tmp_path)

    get_schema(adapter, now=1000.0, **kwargs)
    get_schema(adapter, now=1030.0, **kwargs)
    assert adapter.calls == 1

    get_schema(adapter, now=1100.0, **kwargs)  # expirou
    assert adapter.calls == 2


def test_cache_refresh_ignora_arquivo(tmp_path):
    adapter = _FakeAdapter()
    kwargs = dict(profile="local", schema=None, ttl=60, cache_dir=tmp_path)
    get_schema(adapter, refresh=False, now=1000.0, **kwargs)
    get_schema(adapter, refresh=True, now=1001.0, **kwargs)
    assert adapter.calls == 2


def test_cache_ttl_zero_desliga_cache(tmp_path):
    adapter = _FakeAdapter()
    kwargs = dict(profile="local", schema=None, ttl=0, refresh=False, cache_dir=tmp_path)
    get_schema(adapter, now=1000.0, **kwargs)
    get_schema(adapter, now=1000.0, **kwargs)
    assert adapter.calls == 2
    assert not list(tmp_path.iterdir())


def test_cache_nao_grava_url_no_nome_do_arquivo(tmp_path):
    path = cache_file(tmp_path, "local", "public")
    assert path.name == "local__public.json"
