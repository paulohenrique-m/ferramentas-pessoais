"""Configuração em dbq.toml.

A senha nunca fica no arquivo: cada perfil aponta para a variável de ambiente
que contém a connection string.

    [profiles.local]
    url_env = "LOCAL_DATABASE_URL"

    [masking]
    patterns = ["matricula"]     # regex extras, aplicadas ao nome da coluna

    [cache]
    ttl_seconds = 600
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAME = "dbq.toml"
DEFAULT_TTL = 600


@dataclass(frozen=True)
class Config:
    profiles: dict[str, str] = field(default_factory=dict)
    masking_patterns: tuple[str, ...] = ()
    cache_ttl: int = DEFAULT_TTL


def parse_config(data: Mapping[str, object]) -> Config:
    profiles_raw = data.get("profiles", {})
    if not isinstance(profiles_raw, dict):
        raise ValueError('"profiles" precisa ser uma tabela, por exemplo [profiles.local].')

    profiles: dict[str, str] = {}
    for name, body in profiles_raw.items():
        if not isinstance(body, dict) or not isinstance(body.get("url_env"), str):
            raise ValueError(f'Perfil "{name}" precisa de url_env = "NOME_DA_VARIAVEL".')
        profiles[name] = body["url_env"]

    masking = data.get("masking", {})
    patterns_raw = masking.get("patterns", []) if isinstance(masking, dict) else None
    if not isinstance(patterns_raw, list) or not all(isinstance(p, str) for p in patterns_raw):
        raise ValueError("[masking] patterns precisa ser uma lista de textos (regex).")
    for pattern in patterns_raw:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f'Padrão de mascaramento inválido "{pattern}": {exc}') from exc

    cache = data.get("cache", {})
    ttl = cache.get("ttl_seconds", DEFAULT_TTL) if isinstance(cache, dict) else None
    if not isinstance(ttl, int) or isinstance(ttl, bool) or ttl < 0:
        raise ValueError("[cache] ttl_seconds precisa ser um inteiro maior ou igual a zero.")

    return Config(profiles=profiles, masking_patterns=tuple(patterns_raw), cache_ttl=ttl)


def find_config(explicit: Path | None, cwd: Path, home: Path) -> Path | None:
    if explicit is not None:
        return explicit
    for candidate in (cwd / CONFIG_NAME, home / ".config" / "dbq" / CONFIG_NAME):
        if candidate.is_file():
            return candidate
    return None


def load_config(explicit: Path | None, cwd: Path, home: Path) -> Config:
    path = find_config(explicit, cwd, home)
    if path is None:
        return Config()
    with path.open("rb") as handle:
        return parse_config(tomllib.load(handle))


def resolve_url(profile: str | None, config: Config, env: Mapping[str, str]) -> str:
    if profile is None:
        url = env.get("DATABASE_URL")
        if not url:
            raise ValueError("Informe --profile ou defina a variável DATABASE_URL.")
        return url

    if profile not in config.profiles:
        raise ValueError(f'Perfil "{profile}" não existe no {CONFIG_NAME}.')
    variable = config.profiles[profile]
    url = env.get(variable)
    if not url:
        raise ValueError(f'Defina a variável {variable} para usar o perfil "{profile}".')
    return url
