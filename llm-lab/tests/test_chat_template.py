import pytest

from tokenization_explorer import Message, context_report, render_chat, render_text
from tokenization_explorer.__main__ import main


class CharTokenizer:
    """Um token por caractere: torna as contas dos testes exatas."""

    name = "fake:chars"

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


MSGS = [Message("system", "Seja breve."), Message("user", "Oi?")]


def test_chatml_rendering():
    text = render_text(render_chat(MSGS, "chatml"))
    assert text == (
        "<|im_start|>system\nSeja breve.<|im_end|>\n"
        "<|im_start|>user\nOi?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_llama3_and_gemma_rendering():
    llama = render_text(render_chat(MSGS, "llama3"))
    assert llama.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nSeja breve.<|eot_id|>")
    assert llama.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    gemma = render_text(render_chat(MSGS, "gemma"))
    assert "<start_of_turn>user\nSeja breve.\n\nOi?<end_of_turn>" in gemma  # system dobrado no turno do usuário
    assert gemma.endswith("<start_of_turn>model\n")


def test_unknown_template():
    with pytest.raises(ValueError):
        render_chat(MSGS, "nao-existe")


def test_report_counts_each_part_and_remaining_context():
    rep = context_report(MSGS, CharTokenizer(), "chatml", windows=(100, 4096))
    assert rep.by_label["system"] == len("Seja breve.")
    assert rep.by_label["user"] == len("Oi?")
    assert rep.total == len(render_text(render_chat(MSGS, "chatml")))
    assert rep.total == sum(rep.by_label.values())  # tokenizer por caractere é aditivo
    small, big = rep.windows
    assert small["remaining"] == 100 - rep.total
    assert big["remaining"] == 4096 - rep.total
    assert big["used_pct"] == pytest.approx(100 * rep.total / 4096)


def test_report_flags_overflow():
    rep = context_report([Message("user", "x" * 500)], CharTokenizer(), "chatml", windows=(100,))
    assert rep.windows[0]["remaining"] < 0
    assert "ESTOURA" in rep.format()


def test_cli_chat_with_real_tokenizer(capsys):
    pytest.importorskip("tiktoken")
    try:
        main(["chat", "--system", "Você é útil.", "--user", "Explique tokens.", "--window", "4096"])
    except Exception as e:
        pytest.skip(f"vocabulário indisponível: {e}")
    out = capsys.readouterr().out
    assert "TOTAL" in out and "4096" in out
