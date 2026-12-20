import pytest

from rag_core import HashingEmbedder, Page, VectorRetriever, chunk_page, chunk_pages, load_pages

DOCS = "examples/docs"


def test_chunks_cover_text_with_overlap_and_positions():
    text = "palavra " * 200  # 1600 caracteres
    chunks = chunk_page(Page("a.txt", None, text), size=300, overlap=50)
    assert len(chunks) > 4
    for c in chunks:
        assert text[c.start : c.end] == c.text  # offsets apontam para o trecho real
        assert len(c.text) <= 300
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start < prev.end  # há sobreposição
        assert nxt.start > prev.start  # e sempre avança
    assert chunks[0].start == 0 and chunks[-1].end == len(text)


def test_chunk_validates_params_and_skips_blank():
    with pytest.raises(ValueError):
        chunk_page(Page("a", None, "x"), size=0)
    with pytest.raises(ValueError):
        chunk_page(Page("a", None, "x"), size=10, overlap=10)
    assert chunk_page(Page("a", None, "   \n\n  "), size=10, overlap=2) == []


def test_chunk_ids_continue_across_pages_of_same_file():
    pages = [Page("d.pdf", 1, "a b c " * 50), Page("d.pdf", 2, "d e f " * 50)]
    chunks = chunk_pages(pages, size=100, overlap=10)
    assert [c.id for c in chunks] == [f"d.pdf#{i}" for i in range(len(chunks))]
    assert {c.page for c in chunks} == {1, 2}
    assert "p.2" in next(c for c in chunks if c.page == 2).location


def test_hashing_embedder_is_deterministic_and_normalized():
    e = HashingEmbedder(128)
    a, b = e.embed(["kv cache"]), e.embed(["kv cache"])
    assert (a == b).all()
    assert abs(float((a[0] ** 2).sum()) - 1) < 1e-5
    assert float(e.embed([""])[0].sum()) == 0  # texto vazio não gera NaN


def test_retriever_ranks_relevant_document_first():
    r = VectorRetriever.from_path(DOCS, "hash", chunk_size=400, overlap=50)
    hits = r.search("quanta memória o KV cache ocupa para cada camada e cabeça KV", k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert hits[0].chunk.source == "kv-cache.md"


def test_load_pages_rejects_unknown_format(tmp_path):
    f = tmp_path / "x.docx"
    f.write_text("a")
    with pytest.raises(ValueError):
        load_pages(f)
    assert len(load_pages(DOCS)) == 5
