import pytest

from tokenization_explorer import count_tokens, load_tokenizer, token_pieces


class WordTokenizer:
    """Tokenizer falso (uma palavra = um token) para testar sem baixar vocabulários."""

    name = "fake:words"

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def encode(self, text):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids)


def test_count_tokens_with_injected_tokenizer():
    assert count_tokens("um dois três quatro", WordTokenizer()) == 4
    assert count_tokens("", WordTokenizer()) == 0


def test_token_pieces_returns_id_and_text():
    pieces = token_pieces("olá mundo olá", WordTokenizer())
    assert [p for _, p in pieces] == ["olá", "mundo", "olá"]
    assert pieces[0][0] == pieces[2][0]  # mesma palavra, mesmo id


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        load_tokenizer("magia:xyz")
    with pytest.raises(ValueError):
        load_tokenizer("hf:")


def test_tiktoken_real_vocab():
    pytest.importorskip("tiktoken")
    try:
        tok = load_tokenizer("tiktoken:cl100k_base")
    except Exception as e:  # sem rede para baixar o vocabulário
        pytest.skip(f"vocabulário indisponível: {e}")
    assert count_tokens("hello world", tok) == 2
    assert tok.decode(tok.encode("olá, mundo")) == "olá, mundo"
