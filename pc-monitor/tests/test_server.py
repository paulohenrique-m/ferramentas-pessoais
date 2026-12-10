"""O painel só pode ser lido a partir desta máquina e desta página."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from pc_monitor.app import create_app

CONFIG = Path(__file__).resolve().parents[1] / "config.toml"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    cfg = tmp_path_factory.mktemp("cfg") / "config.toml"
    cfg.write_text(CONFIG.read_text(encoding="utf-8").replace("csv = true", "csv = false"), encoding="utf-8")
    mp = pytest.MonkeyPatch()
    mp.setenv("PC_MONITOR_CONFIG", str(cfg))
    with TestClient(create_app(), base_url="http://127.0.0.1:8765") as c:
        yield c
    mp.undo()


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "pc-monitor" in r.text


def test_foreign_host_rejected(client):
    # DNS rebinding: um site malicioso apontando o próprio domínio para 127.0.0.1.
    r = client.get("/api/snapshot", headers={"host": "evil.example"})
    assert r.status_code == 400


def test_websocket_from_other_site_rejected(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("ws://127.0.0.1:8765/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()


def test_websocket_from_own_page_gets_hello(client):
    with client.websocket_connect("ws://127.0.0.1:8765/ws", headers={"origin": "http://127.0.0.1:8765"}) as ws:
        msg = ws.receive_json()
    assert msg["type"] == "hello" and "IA local" in msg["groups"]
