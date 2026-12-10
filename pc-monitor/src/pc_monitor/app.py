"""Servidor do painel: coleta a cada N segundos e empurra para o navegador via WebSocket."""

from __future__ import annotations

import asyncio
import contextlib
import os
import tomllib
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .alerts import Notifier, Thresholds
from .collector import Collector
from .groups import Classifier
from .history import History

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parents[1]
STATIC_DIR = PKG_DIR / "static"


def load_config() -> tuple[dict, Path]:
    path = Path(os.environ.get("PC_MONITOR_CONFIG", PROJECT_DIR / "config.toml"))
    return tomllib.loads(path.read_text(encoding="utf-8")), path


class State:
    def __init__(self, cfg: dict, cfg_path: Path):
        server = cfg.get("server", {})
        self.interval = float(server.get("interval_s", 2))
        self.port = int(server.get("port", 8765))
        self.window_min = int(server.get("history_min", 30))
        self.collector = Collector(Classifier.from_toml(cfg_path))
        self.history = History(
            minutes=int(server.get("history_min", 30)),
            interval_s=self.interval,
            csv_dir=PROJECT_DIR / "data" if server.get("csv", True) else None,
        )
        self.notifier = Notifier(Thresholds(**cfg.get("alerts", {})))
        self.latest: dict | None = None
        self.clients: set[WebSocket] = set()

    async def loop(self) -> None:
        while True:
            started = asyncio.get_running_loop().time()
            try:
                snap = await asyncio.to_thread(self.collector.sample)
                snap["alerts"] = self.notifier.process(snap)
                point = self.history.add(snap)
                self.latest = snap
                await self.broadcast({"type": "tick", "snapshot": snap, "point": point})
            except Exception as e:  # nunca derrubar o monitor por causa de uma leitura ruim
                print(f"[pc-monitor] erro na coleta: {e!r}")
            elapsed = asyncio.get_running_loop().time() - started
            await asyncio.sleep(max(0.2, self.interval - elapsed))

    async def broadcast(self, msg: dict) -> None:
        for ws in list(self.clients):
            try:
                await ws.send_json(msg)
            except Exception:
                self.clients.discard(ws)


def create_app() -> FastAPI:
    cfg, cfg_path = load_config()
    state = State(cfg, cfg_path)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(state.loop())
        yield
        task.cancel()

    app = FastAPI(title="pc-monitor", lifespan=lifespan, docs_url=None, redoc_url=None)
    # Só aceita requisições endereçadas a esta máquina (bloqueia DNS rebinding).
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    allowed_origins = {f"http://127.0.0.1:{state.port}", f"http://localhost:{state.port}"}

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/snapshot")
    def snapshot():
        return JSONResponse(state.latest or {})

    @app.get("/api/history")
    def history():
        return JSONResponse(list(state.history.points))

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        # WebSocket não passa por CORS: sem isto, qualquer site aberto no navegador poderia
        # ler a lista de processos (linhas de comando podem conter segredos).
        if ws.headers.get("origin") not in allowed_origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        state.clients.add(ws)
        try:
            await ws.send_json(
                {
                    "type": "hello",
                    "interval": state.interval,
                    "window_min": state.window_min,
                    "slots": state.collector.classifier.slots,
                    "groups": state.collector.classifier.group_names(),
                    "history": list(state.history.points),
                    "snapshot": state.latest,
                }
            )
            while True:
                await ws.receive_text()  # mantém a conexão; o cliente não envia nada útil
        except WebSocketDisconnect:
            pass
        finally:
            state.clients.discard(ws)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def run() -> None:
    import uvicorn

    cfg, _ = load_config()
    server = cfg.get("server", {})
    host = server.get("host", "127.0.0.1")
    port = int(server.get("port", 8765))
    print(f"pc-monitor em http://{host}:{port}  (Ctrl+C para sair)")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
