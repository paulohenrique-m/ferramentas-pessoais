import pytest

from vram_calculator import (
    compare_with_monitor,
    estimate_vram,
    kv_cache_bytes,
    kv_cache_bytes_for,
    parse_ollama_name,
)
from vram_calculator.weights import GIB


def test_kv_formula_llama31_8b_8k():
    # 2 x 32 camadas x 8 cabeças KV x 128 x 8192 tokens x 2 bytes = 1 GiB
    assert kv_cache_bytes(32, 8, 128, 8192) == GIB


def test_kv_scales_linearly_with_context_and_cache_type():
    a = kv_cache_bytes_for("qwen2.5-14b", 4096)
    assert kv_cache_bytes_for("qwen2.5-14b", 16384) == 4 * a
    assert kv_cache_bytes_for("qwen2.5-14b", 4096, "q8_0") == pytest.approx(a * 34 / 64, abs=1)
    assert kv_cache_bytes_for("qwen2.5-14b", 4096, "q4_0") < kv_cache_bytes_for("qwen2.5-14b", 4096, "q8_0")


def test_kv_validates_input():
    with pytest.raises(ValueError):
        kv_cache_bytes(32, 8, 128, 0)
    with pytest.raises(ValueError):
        kv_cache_bytes(32, 8, 128, 4096, "int3")
    with pytest.raises(ValueError):
        kv_cache_bytes_for("modelo-x", 4096)


def test_total_is_sum_of_parts():
    e = estimate_vram("llama3.1-8b", "q4_k_m", 8192, compute_gib=0.5)
    assert e.total == e.weights + e.kv_cache + e.compute
    assert e.kv_cache == GIB
    assert e.quant == "Q4_K_M"
    assert "TOTAL" in e.format()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("qwen2.5:14b", ("qwen2.5-14b", "Q4_K_M")),
        ("llama3.1:8b-instruct-q8_0", ("llama3.1-8b", "Q8_0")),
        ("qwen2.5:32b-instruct-q5_K_M", ("qwen2.5-32b", "Q5_K_M")),
        ("modelo-desconhecido:latest", (None, "Q4_K_M")),
    ],
)
def test_parse_ollama_name(name, expected):
    assert parse_ollama_name(name) == expected


SNAPSHOT = {
    "gpu": {"available": True, "mem_used": 12 * GIB, "mem_total": 16 * GIB},
    "ollama": {
        "available": True,
        "models": [
            {"name": "llama3.1:8b", "size": 6 * GIB, "size_vram": 6 * GIB, "context_length": 8192},
            {"name": "outro:7b", "size": GIB, "size_vram": GIB, "context_length": 4096},  # sem preset: ignorado
        ],
    },
}


def test_compare_with_monitor_snapshot():
    [c] = compare_with_monitor(snapshot=SNAPSHOT)
    assert c.ollama_name == "llama3.1:8b"
    assert c.estimate.context == 8192
    assert c.measured == 6 * GIB
    # estimado ~ 4,55 + 1 + 0,5 = 6,05 GiB contra 6 medidos
    assert abs(c.diff_pct) < 3
    assert "pc-monitor" in c.format()


def test_compare_with_no_models_loaded():
    assert compare_with_monitor(snapshot={"ollama": {"available": True, "models": []}}) == []
