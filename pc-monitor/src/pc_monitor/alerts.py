"""Regras de alerta: avisam antes do PC travar (VRAM cheia, RAM acabando, swap, modelo na CPU)."""

from __future__ import annotations

import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass

GB = 1024**3


@dataclass
class Thresholds:
    vram_percent: float = 90
    ram_available_gb: float = 1.5
    swap_io_mb_s: float = 5
    gpu_temp_c: float = 83
    cpu_percent: float = 95
    notify: bool = True
    cooldown_s: float = 300


def evaluate(snap: dict, t: Thresholds, cpu_recent: list[float] | None = None) -> list[dict]:
    """Devolve a lista de alertas ativos. Função pura: fácil de testar."""
    out: list[dict] = []
    sys, gpu = snap["system"], snap["gpu"]

    if gpu.get("available") and gpu.get("mem_total"):
        pct = 100 * gpu["mem_used"] / gpu["mem_total"]
        if pct >= t.vram_percent:
            out.append({"key": "vram", "level": "critical", "text": f"VRAM em {pct:.0f}% ({gpu['mem_used'] / GB:.1f} GB)"})
    if gpu.get("temp") is not None and gpu["temp"] >= t.gpu_temp_c:
        out.append({"key": "gpu_temp", "level": "serious", "text": f"GPU a {gpu['temp']} °C"})

    avail = sys["mem_available"] / GB
    if avail <= t.ram_available_gb:
        out.append({"key": "ram", "level": "critical", "text": f"RAM disponível: só {avail:.1f} GB"})
    # Swap ocupado pode ser só resto de uma pressão antiga; o perigo é a troca ATIVA com o disco.
    swap_mb_s = sys.get("swap_io_bps", 0) / 1024**2
    if swap_mb_s >= t.swap_io_mb_s:
        out.append({"key": "swap", "level": "critical", "text": f"Trocando {swap_mb_s:.0f} MB/s com o swap: o PC está prestes a travar"})

    for m in snap["ollama"].get("models", []):
        if m["on_cpu"] > 0.05 * max(m["size"], 1):
            out.append(
                {
                    "key": f"ollama_cpu:{m['name']}",
                    "level": "serious",
                    "text": f"{m['name']}: {m['on_cpu'] / GB:.1f} GB do modelo fora da GPU (lento, usa RAM)",
                }
            )

    if cpu_recent and len(cpu_recent) >= 5 and sum(cpu_recent) / len(cpu_recent) >= t.cpu_percent:
        out.append({"key": "cpu", "level": "warning", "text": f"CPU acima de {t.cpu_percent:.0f}% há algum tempo"})
    return out


class Notifier:
    """Envia notify-send só quando um alerta aparece, respeitando o cooldown."""

    def __init__(self, t: Thresholds):
        self.t = t
        self.last_sent: dict[str, float] = {}
        self.active: set[str] = set()
        self.cpu_recent: deque[float] = deque(maxlen=5)
        self.enabled = t.notify and shutil.which("notify-send") is not None

    def process(self, snap: dict) -> list[dict]:
        self.cpu_recent.append(snap["system"]["cpu_percent"])
        alerts = evaluate(snap, self.t, list(self.cpu_recent))
        now = time.monotonic()
        keys = {a["key"] for a in alerts}
        for a in alerts:
            new = a["key"] not in self.active
            cooled = now - self.last_sent.get(a["key"], -1e9) >= self.t.cooldown_s
            if new and cooled and self.enabled:
                urgency = "critical" if a["level"] == "critical" else "normal"
                subprocess.Popen(
                    ["notify-send", "-u", urgency, "-a", "pc-monitor", "pc-monitor", a["text"]],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.last_sent[a["key"]] = now
        self.active = keys
        return alerts
