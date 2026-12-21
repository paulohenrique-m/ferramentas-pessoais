import httpx
import pytest

from rag_core import VectorRetriever
from rag_debugger import (
    DEFAULT_SYSTEM,
    build_messages,
    debug_rag,
    debug_retrieval,
    diagnose,
    ollama_chat,
    render_messages,
)


@pytest.fixture(scope="module")
def retriever():
    return VectorRetriever.from_path("examples/docs", "hash", 400, 50)


def test_prompt_contains_ranked_chunks_and_question_last(retriever):
    hits = retriever.search("o que é quantização Q4_K_M?", 3)
    msgs = build_messages("o que é quantização Q4_K_M?", hits)
    assert msgs[0] == {"role": "system", "content": DEFAULT_SYSTEM}
    user = msgs[1]["content"]
    for h in hits:
        assert f"[{h.rank}] ({h.chunk.location})" in user
        assert h.chunk.text.strip() in user
    assert user.index("[1]") < user.index("[2]") < user.index("[3]")
    assert user.rstrip().endswith("Pergunta: o que é quantização Q4_K_M?")


def test_prompt_without_hits_says_so():
    msgs = build_messages("x?", [])
    assert "(nenhum trecho recuperado)" in msgs[1]["content"]


def test_diagnose_search_failure(retriever):
    trace = debug_retrieval(retriever, "quanta memória o KV cache usa?", 3)
    d = diagnose(trace, ["sampling.md"])
    assert d.verdict == "busca" and "sampling.md" in d.detail


def test_diagnose_generation_when_expected_doc_was_retrieved(retriever):
    trace = debug_retrieval(retriever, "quanta memória o KV cache usa?", 3)
    d = diagnose(trace, ["kv-cache.md"])
    assert d.verdict == "geracao" and "#1" in d.detail
    assert diagnose(trace, []).verdict == "indefinido"


def test_debug_rag_full_report(retriever):
    seen = {}

    def fake_generate(messages):
        seen["messages"] = messages
        return "cerca de 1 GiB [1]"

    rep = debug_rag(
        retriever, "quanta memória o KV cache usa?", 3,
        expected_sources=["kv-cache.md"], generate=fake_generate, count_tokens=lambda t: len(t.split()),
    )
    assert rep.answer == "cerca de 1 GiB [1]"
    assert seen["messages"] == rep.messages  # o modelo recebe exatamente o prompt exibido
    assert rep.prompt_tokens == len(render_messages(rep.messages).split())
    out = rep.format()
    assert "PROMPT ENVIADO AO MODELO" in out and "RESPOSTA DO MODELO" in out and "DIAGNÓSTICO" in out


def test_ollama_chat_request_and_errors(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.read()
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    transport = httpx.MockTransport(handler)
    real_post = httpx.post
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Client(transport=transport).post(url, **kw))
    assert ollama_chat("m", [{"role": "user", "content": "oi"}], temperature=0) == "ok"
    assert b'"stream":false' in captured["body"].replace(b" ", b"") and b'"temperature":0' in captured["body"].replace(b" ", b"")

    def boom(url, **kw):
        raise httpx.ConnectError("recusou")

    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(RuntimeError, match="Ollama"):
        ollama_chat("m", [])
    monkeypatch.setattr(httpx, "post", real_post)
