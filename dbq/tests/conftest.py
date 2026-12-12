from pathlib import Path

import pytest

from helpers import build_sample_db


@pytest.fixture
def sample_db(tmp_path: Path) -> Path:
    return build_sample_db(tmp_path / "loja.db")


@pytest.fixture
def sqlite_url(sample_db: Path) -> str:
    return f"sqlite:///{sample_db.as_posix()}"
