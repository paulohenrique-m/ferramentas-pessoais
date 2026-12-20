"""Divide páginas em chunks de tamanho fixo (em caracteres) com sobreposição, guardando a posição."""

from __future__ import annotations

from dataclasses import dataclass

from .documents import Page


@dataclass(frozen=True)
class Chunk:
    id: str  # ex.: "kv-cache.md#2" (arquivo + índice do chunk)
    source: str
    page: int | None
    start: int  # offset do primeiro caractere dentro da página (ou do arquivo, se não houver página)
    end: int  # offset logo após o último caractere
    text: str

    @property
    def location(self) -> str:
        where = f"p.{self.page} " if self.page is not None else ""
        return f"{self.source} {where}[{self.start}:{self.end}]"


def _break_point(text: str, start: int, end: int) -> int:
    """Recua o fim do chunk até um limite natural (parágrafo, linha, frase, espaço) na última 1/4 do trecho."""
    if end >= len(text):
        return len(text)
    floor = start + (end - start) * 3 // 4
    for sep in ("\n\n", "\n", ". ", " "):
        cut = text.rfind(sep, floor, end)
        if cut != -1:
            return cut + len(sep)
    return end


def chunk_page(page: Page, size: int = 500, overlap: int = 80, first_index: int = 0) -> list[Chunk]:
    if size <= 0:
        raise ValueError("size deve ser positivo")
    if not 0 <= overlap < size:
        raise ValueError("overlap deve estar entre 0 e size-1")
    text, chunks, start = page.text, [], 0
    while start < len(text):
        end = _break_point(text, start, min(start + size, len(text)))
        piece = text[start:end]
        if piece.strip():
            chunks.append(Chunk(f"{page.source}#{first_index + len(chunks)}", page.source, page.number, start, end, piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # sempre avança, mesmo com overlap grande
    return chunks


def chunk_pages(pages: list[Page], size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Chunks de todas as páginas; o índice do id continua entre páginas do mesmo arquivo."""
    chunks: list[Chunk] = []
    counts: dict[str, int] = {}
    for page in pages:
        new = chunk_page(page, size, overlap, first_index=counts.get(page.source, 0))
        counts[page.source] = counts.get(page.source, 0) + len(new)
        chunks += new
    return chunks
