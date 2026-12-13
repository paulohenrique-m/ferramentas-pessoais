"""Proxy transparente entre o cliente (opencode) e o Ollama.

Repassa todas as requisições sem alterá-las e grava métricas das chamadas de geração
(/api/chat, /api/generate, /v1/chat/completions, /v1/completions) no SQLite.

Uso (a partir da pasta llm-inspector):
    uvicorn proxy.app:app --port 11435
Depois aponte o cliente para http://127.0.0.1:11435 em vez de http://127.0.0.1:11434.
"""

import json
import os
import sys
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import db  # noqa: E402

UPSTREAM = os.environ.get("LLM_INSPECTOR_UPSTREAM", "http://127.0.0.1:11434").rstrip("/")
RECORD_PATHS = {"/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions"}
MAX_CAPTURE = 2_000_000  # bytes de resposta guardados por requisição
MAX_STORED = 200_000  # caracteres gravados de cada corpo no banco
HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "content-encoding"}

app = FastAPI(title="LLM Inspector proxy")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=None)


def parse_events(text: str) -> list[dict]:
    """Lê NDJSON (Ollama nativo) ou SSE 'data:' (formato OpenAI). Também aceita JSON único."""
    try:
        whole = json.loads(text)
        return [whole] if isinstance(whole, dict) else whole
    except (json.JSONDecodeError, TypeError):
        pass
    events = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if not line or line == "[DONE]":
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


def summarize(text: str, path: str) -> dict:
    events = parse_events(text)
    out = {
        "response_text": "",
        "tool_calls": [],
        "prompt_tokens": None,
        "completion_tokens": None,
        "load_ms": None,
        "tokens_per_s": None,
    }
    pieces = []
    for ev in events:
        # Ollama nativo: message / response. OpenAI: choices[].delta ou message.
        msg = ev.get("message")
        if msg is None and ev.get("choices"):
            c = ev["choices"][0]
            msg = c.get("delta") or c.get("message") or {}
        if msg:
            if msg.get("content"):
                pieces.append(msg["content"])
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                out["tool_calls"].append({"name": fn.get("name"), "arguments": fn.get("arguments")})
        if "response" in ev and ev["response"]:
            pieces.append(ev["response"])

        # Métricas finais: Ollama (done=true) ou OpenAI (usage no último evento).
        if ev.get("done") is True and "eval_count" in ev:
            out["prompt_tokens"] = ev.get("prompt_eval_count")
            out["completion_tokens"] = ev.get("eval_count")
            if ev.get("load_duration") is not None:
                out["load_ms"] = ev["load_duration"] / 1e6
            if ev.get("eval_duration"):
                out["tokens_per_s"] = ev["eval_count"] / (ev["eval_duration"] / 1e9)
        usage = ev.get("usage")
        if usage:
            out["prompt_tokens"] = usage.get("prompt_tokens")
            out["completion_tokens"] = usage.get("completion_tokens")

    out["response_text"] = "".join(pieces)
    return out


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"])
async def proxy(path: str, request: Request):
    full_path = "/" + path
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    record = request.method == "POST" and full_path in RECORD_PATHS

    request_json = None
    model = None
    if record:
        try:
            request_json = json.loads(body)
            model = request_json.get("model")
        except (ValueError, AttributeError):  # JSON inválido ou não-UTF-8: repassa sem gravar
            record = False

    upstream_req = client.build_request(
        request.method, full_path, params=request.query_params, headers=headers, content=body
    )
    t0 = time.perf_counter()
    try:
        upstream = await client.send(upstream_req, stream=True)
    except httpx.ConnectError:
        return Response("Ollama indisponível em " + UPSTREAM, status_code=502)

    resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
    captured = bytearray()
    state = {"ttft": None}

    async def stream():
        try:
            async for chunk in upstream.aiter_bytes():
                if state["ttft"] is None:
                    state["ttft"] = (time.perf_counter() - t0) * 1000
                if record and len(captured) < MAX_CAPTURE:
                    captured.extend(chunk)
                yield chunk
        finally:
            await upstream.aclose()
            if record:
                _save(
                    full_path, model, upstream.status_code, t0, state["ttft"],
                    request_json, captured.decode("utf-8", errors="replace"),
                )

    return StreamingResponse(stream(), status_code=upstream.status_code, headers=resp_headers)


def _save(path, model, status, t0, ttft, request_json, text) -> None:
    info = summarize(text, path)
    tool_calls = info["tool_calls"]
    db.insert(
        {
            "path": path,
            "model": model,
            "status": status,
            "total_ms": (time.perf_counter() - t0) * 1000,
            "ttft_ms": ttft,
            "load_ms": info["load_ms"],
            "prompt_tokens": info["prompt_tokens"],
            "completion_tokens": info["completion_tokens"],
            "tokens_per_s": info["tokens_per_s"],
            "tool_calls": json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None,
            "request_body": json.dumps(request_json, ensure_ascii=False)[:MAX_STORED],
            "response_text": info["response_text"][:MAX_STORED],
        }
    )
