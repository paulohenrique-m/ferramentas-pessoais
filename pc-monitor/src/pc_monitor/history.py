"""Histórico em memória (últimos N minutos) e CSV diário opcional em data/."""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path

GB = 1024**3

CSV_FIELDS = [
    "time", "cpu_percent", "mem_used_gb", "mem_available_gb", "swap_used_gb",
    "gpu_util", "vram_used_gb", "gpu_temp", "ollama_models", "ollama_on_cpu_gb", "top_group_ram",
]


def to_point(snap: dict) -> dict:
    """Reduz um snapshot ao necessário para os gráficos (por grupo e totais)."""
    sys, gpu = snap["system"], snap["gpu"]
    return {
        "ts": round(snap["ts"], 1),
        "cpu": {g["name"]: g["cpu"] for g in snap["groups"]},
        "ram": {g["name"]: round(g["rss"] / GB, 3) for g in snap["groups"]},
        "vram": {g["name"]: round(g["vram"] / GB, 3) for g in snap["groups"]},
        "total": {
            "cpu": sys["cpu_percent"],
            "ram": round(sys["mem_used"] / GB, 3),
            "swap": round(sys["swap_used"] / GB, 3),
            "vram": round(gpu.get("mem_used", 0) / GB, 3),
            "gpu_util": gpu.get("util"),
        },
    }


class History:
    def __init__(self, minutes: int, interval_s: float, csv_dir: Path | None = None):
        self.points: deque[dict] = deque(maxlen=max(1, int(minutes * 60 / interval_s)))
        self.csv_dir = csv_dir
        if csv_dir:
            csv_dir.mkdir(parents=True, exist_ok=True)

    def add(self, snap: dict) -> dict:
        point = to_point(snap)
        self.points.append(point)
        if self.csv_dir:
            self._write_csv(snap)
        return point

    def _write_csv(self, snap: dict) -> None:
        sys, gpu, oll = snap["system"], snap["gpu"], snap["ollama"]
        day = time.strftime("%Y-%m-%d", time.localtime(snap["ts"]))
        path = self.csv_dir / f"{day}.csv"
        new = not path.exists()
        top = max(snap["groups"], key=lambda g: g["rss"], default=None)
        row = {
            "time": time.strftime("%H:%M:%S", time.localtime(snap["ts"])),
            "cpu_percent": sys["cpu_percent"],
            "mem_used_gb": round(sys["mem_used"] / GB, 2),
            "mem_available_gb": round(sys["mem_available"] / GB, 2),
            "swap_used_gb": round(sys["swap_used"] / GB, 2),
            "gpu_util": gpu.get("util", ""),
            "vram_used_gb": round(gpu.get("mem_used", 0) / GB, 2),
            "gpu_temp": gpu.get("temp", ""),
            "ollama_models": " ".join(m["name"] for m in oll["models"]),
            "ollama_on_cpu_gb": round(sum(m["on_cpu"] for m in oll["models"]) / GB, 2),
            "top_group_ram": f'{top["name"]} {top["rss"] / GB:.2f}GB' if top else "",
        }
        # Abre e fecha a cada linha: se o PC travar, o que foi gravado até ali fica no disco.
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
