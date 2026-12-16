"""Contagem de tokens com tiktoken (famílias GPT) ou HuggingFace transformers (Llama, Qwen, Gemma...).

Um tokenizer é escolhido por uma "spec" no formato ``backend:nome``:

    tiktoken:cl100k_base      encodings do tiktoken (cl100k_base, o200k_base, ...)
    hf:Qwen/Qwen2.5-7B        qualquer tokenizer do HuggingFace Hub (ou pasta local)

As dependências são importadas só quando usadas, então ter apenas uma das duas já basta.
"""

from __future__ import annotations

from typing import Protocol

DEFAULT_SPEC = "tiktoken:cl100k_base"


class Tokenizer(Protocol):
    """Interface mínima exigida de qualquer backend (facilita trocar por um falso nos testes)."""

    name: str

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


class TiktokenTokenizer:
    def __init__(self, encoding: str = "cl100k_base"):
        try:
            import tiktoken
        except ImportError as e:  # pragma: no cover - depende do ambiente
            raise RuntimeError("tiktoken não instalado: pip install tiktoken") from e
        self.name = f"tiktoken:{encoding}"
        self._enc = tiktoken.get_encoding(encoding)

    def encode(self, text: str) -> list[int]:
        # allowed_special="all": textos com "<|endoftext|>" etc. viram o token especial em vez de erro.
        return self._enc.encode(text, allowed_special="all")

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def decode_piece(self, token_id: int) -> str:
        # Tokens parciais de UTF-8 (um emoji dividido em bytes) não decodificam sozinhos.
        return self._enc.decode_single_token_bytes(token_id).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, model_id: str):
        try:
            from transformers import AutoTokenizer
        except ImportError as e:  # pragma: no cover - depende do ambiente
            raise RuntimeError("transformers não instalado: pip install transformers") from e
        self.name = f"hf:{model_id}"
        self.hf = AutoTokenizer.from_pretrained(model_id)

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.hf.decode(ids)

    def decode_piece(self, token_id: int) -> str:
        return self.hf.convert_ids_to_tokens(token_id)


def load_tokenizer(spec: str = DEFAULT_SPEC) -> Tokenizer:
    backend, _, name = spec.partition(":")
    if backend == "tiktoken":
        return TiktokenTokenizer(name or "cl100k_base")
    if backend == "hf":
        if not name:
            raise ValueError("spec 'hf:' precisa do nome do modelo, ex.: hf:Qwen/Qwen2.5-7B")
        return HFTokenizer(name)
    raise ValueError(f"backend desconhecido {backend!r}; use 'tiktoken:<encoding>' ou 'hf:<modelo>'")


def count_tokens(text: str, tokenizer: Tokenizer | str = DEFAULT_SPEC) -> int:
    tok = load_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    return len(tok.encode(text))


def token_pieces(text: str, tokenizer: Tokenizer | str = DEFAULT_SPEC) -> list[tuple[int, str]]:
    """Lista (id, trecho) de cada token, útil para ver onde o texto foi 'quebrado'."""
    tok = load_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    piece = getattr(tok, "decode_piece", lambda i: tok.decode([i]))
    return [(i, piece(i)) for i in tok.encode(text)]
