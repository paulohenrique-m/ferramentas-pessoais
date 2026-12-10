import csv
from pathlib import Path

import pytest

from pc_monitor.alerts import Thresholds, evaluate
from pc_monitor.groups import OTHER, Classifier, ProcInfo
from pc_monitor.history import History, to_point

CONFIG = Path(__file__).resolve().parents[1] / "config.toml"
GB = 1024**3
HOME = str(Path.home())


@pytest.fixture(scope="module")
def clf():
    return Classifier.from_toml(CONFIG)


@pytest.mark.parametrize(
    "proc, expected",
    [
        (ProcInfo(1, "llama-server", "/usr/local/lib/ollama/llama-server --model x", None, "ollama"), "IA local"),
        (ProcInfo(2, "ollama", "/usr/local/bin/ollama serve", "/", "ollama"), "IA local"),
        (ProcInfo(3, "opencode", "opencode", f"{HOME}/workfolder/dagpipe", "dev"), "IA local"),
        (ProcInfo(4, "python3", "python -m dagpipe run", f"{HOME}/workfolder/dagpipe/src", "dev"), "dagpipe"),
        (ProcInfo(5, "node", "node src/app.js", "/app", "root", compose_project="image-processor"), "image-processor"),
        (ProcInfo(6, "bash", "bash run.sh", f"{HOME}/workfolder/image-processor", "dev"), "image-processor"),
        (ProcInfo(7, "opera", "/usr/lib/opera-gx/opera", None, "dev"), "Navegador"),
        (ProcInfo(8, "spotify", "spotify", None, "dev"), "Mídia"),
        (ProcInfo(9, "gnome-shell", "/usr/bin/gnome-shell", None, "dev"), OTHER),
    ],
)
def test_classify(clf, proc, expected):
    assert clf.classify(proc) == expected


def test_cwd_prefix_does_not_match_sibling_folder(clf):
    # "dagpipe-old" não pode cair no grupo "dagpipe" só por começar igual.
    p = ProcInfo(10, "python3", "python x.py", f"{HOME}/workfolder/dagpipe-old", "dev")
    assert clf.classify(p) == OTHER


def test_slots_are_fixed_per_group(clf):
    assert clf.slots["IA local"] == 1
    assert clf.slots[OTHER] is None
    assert clf.group_names()[-1] == OTHER


def snap(**over):
    s = {
        "ts": 1_800_000_000.0,
        "system": {"cpu_percent": 10.0, "mem_total": 15 * GB, "mem_used": 6 * GB, "mem_available": 9 * GB,
                   "swap_total": 4 * GB, "swap_used": 0, "swap_io_bps": 0},
        "gpu": {"available": True, "mem_used": 8 * GB, "mem_total": 16 * GB, "temp": 55, "util": 20},
        "ollama": {"available": True, "models": []},
        "groups": [{"name": "IA local", "cpu": 1.5, "rss": GB, "vram": 7 * GB}],
    }
    for k, v in over.items():
        s[k] = {**s[k], **v} if isinstance(v, dict) else v
    return s


def test_no_alerts_when_healthy():
    assert evaluate(snap(), Thresholds()) == []


def test_alerts_fire_on_pressure():
    s = snap(
        gpu={"mem_used": 15.5 * GB, "temp": 90},
        system={"mem_available": 1 * GB, "swap_used": 1 * GB, "swap_io_bps": 50 * 1024**2},
        ollama={"models": [{"name": "gpt-oss:20b", "size": 13 * GB, "size_vram": 10 * GB, "on_cpu": 3 * GB}]},
    )
    keys = {a["key"] for a in evaluate(s, Thresholds(), [99] * 5)}
    assert keys == {"vram", "gpu_temp", "ram", "swap", "ollama_cpu:gpt-oss:20b", "cpu"}


def test_cpu_alert_needs_sustained_load():
    assert evaluate(snap(), Thresholds(), [99, 99]) == []  # poucas leituras: não alerta


def test_history_point_and_csv(tmp_path):
    h = History(minutes=1, interval_s=2, csv_dir=tmp_path)
    for _ in range(40):
        h.add(snap())
    assert len(h.points) == 30  # 1 min / 2 s
    p = to_point(snap())
    assert p["vram"]["IA local"] == 7.0 and p["total"]["ram"] == 6.0
    rows = list(csv.DictReader(next(tmp_path.glob("*.csv")).open()))
    assert len(rows) == 40 and rows[0]["vram_used_gb"] == "8.0"


def test_leftover_swap_alone_is_not_an_alert():
    # Swap ocupado mas sem troca ativa (resto de uma pressão antiga) não deve alertar.
    assert evaluate(snap(system={"swap_used": 1 * GB, "swap_io_bps": 0}), Thresholds()) == []
