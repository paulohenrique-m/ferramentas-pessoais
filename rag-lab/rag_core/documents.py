"""Carrega documentos (.txt, .md, .pdf) como páginas com origem rastreável."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class Page:
    source: str  # nome do arquivo
    number: int | None  # nº da página (PDF, a partir de 1); None para texto puro
    text: str


def load_pages(path: str | Path) -> list[Page]:
    """Lê um arquivo ou, se for uma pasta, todos os arquivos suportados dentro dela (ordem alfabética)."""
    path = Path(path)
    if path.is_dir():
        pages: list[Page] = []
        for f in sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED):
            pages += load_pages(f)
        return pages
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return [Page(path.name, None, path.read_text(encoding="utf-8"))]
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # pragma: no cover - depende do ambiente
            raise RuntimeError("leitura de PDF exige pypdf: pip install pypdf") from e
        reader = PdfReader(str(path))
        return [Page(path.name, i, p.extract_text() or "") for i, p in enumerate(reader.pages, start=1)]
    raise ValueError(f"formato não suportado: {path.name} (use {', '.join(sorted(SUPPORTED))})")
