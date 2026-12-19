import pytest

from vram_calculator import bits_per_weight, weights_bytes, weights_table
from vram_calculator.weights import GIB


def test_fp16_is_two_bytes_per_param():
    assert weights_bytes(7, "FP16") == 14_000_000_000


def test_q8_0_is_about_half_of_fp16():
    assert weights_bytes(8, "Q8_0") / weights_bytes(8, "FP16") == pytest.approx(8.5 / 16)


def test_lower_bits_use_less_memory():
    order = ["FP16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
    sizes = [weights_bytes(8, q) for q in order]
    assert sizes == sorted(sizes, reverse=True)


def test_known_size_llama31_8b_q4_k_m():
    # o arquivo GGUF do Llama 3.1 8B Q4_K_M tem ~4,6 GiB
    gib = weights_bytes(8.03, "Q4_K_M") / GIB
    assert 4.4 < gib < 4.9


def test_quant_name_is_case_insensitive_and_validated():
    assert bits_per_weight("q4_k_m") == bits_per_weight("Q4_K_M")
    with pytest.raises(ValueError):
        bits_per_weight("Q9_Z")
    with pytest.raises(ValueError):
        weights_bytes(0, "FP16")


def test_table_marks_what_fits():
    rows = {r["quant"]: r for r in weights_table(14.7, vram_gib=16)}
    assert rows["FP16"]["fits"] is False  # ~27 GiB
    assert rows["Q4_K_M"]["fits"] is True  # ~8,4 GiB
    assert all(r["fits"] is None for r in weights_table(14.7))
