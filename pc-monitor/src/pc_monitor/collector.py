"""Coleta métricas do MEU PC: sistema, GPU (NVML), Ollama, containers Docker e processos agrupados."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import httpx
import psutil

from .groups import OTHER, Classifier, ProcInfo

try:
    import pynvml
except ImportError:  # pragma: no cover - nvidia-ml-py é dependência, mas o painel funciona sem GPU
    pynvml = None

# Processos de container aparecem no cgroup como ".../docker-<id>.scope" (systemd) ou "/docker/<id>".
_DOCKER_CGROUP = re.compile(r"docker[-/]([0-9a-f]{64})")
GB = 1024**3


@dataclass
class _Cached:
    proc: psutil.Process
    info: ProcInfo
    container_id: str | None


class Collector:
    def __init__(self, classifier: Classifier, ollama_url: str = "http://127.0.0.1:11434"):
        self.classifier = classifier
        self.ollama_url = ollama_url
        self.ncpu = psutil.cpu_count() or 1
        self._procs: dict[int, _Cached] = {}
        self._self = psutil.Process(os.getpid())
        self._self.cpu_percent(None)
        psutil.cpu_percent(None, percpu=True)
        self._disk_prev = (psutil.disk_io_counters(), time.monotonic())
        sw = psutil.swap_memory()
        self._swap_prev = (sw.sin + sw.sout, time.monotonic())
        self._http = httpx.Client(timeout=0.8)

        self._gpu = None
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
            except pynvml.NVMLError:
                self._gpu = None

        self._docker = None
        self._docker_status = "não verificado"
        self._containers: dict[str, dict] = {}
        self._docker_checked = 0.0

    # ------------------------------------------------------------------ sistema
    def _system(self) -> dict:
        per_cpu = psutil.cpu_percent(None, percpu=True)
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        disk, now = psutil.disk_io_counters(), time.monotonic()
        prev, t0 = self._disk_prev
        dt = max(now - t0, 1e-6)
        self._disk_prev = (disk, now)
        swap_io, t_sw = sw.sin + sw.sout, now
        swap_bps = max(0.0, (swap_io - self._swap_prev[0]) / max(t_sw - self._swap_prev[1], 1e-6))
        self._swap_prev = (swap_io, t_sw)
        cpu_temp = None
        try:
            temps = psutil.sensors_temperatures()
            if temps.get("k10temp"):
                cpu_temp = max(t.current for t in temps["k10temp"])
            elif temps.get("coretemp"):
                cpu_temp = max(t.current for t in temps["coretemp"])
        except (AttributeError, OSError):
            pass
        return {
            "cpu_percent": round(sum(per_cpu) / len(per_cpu), 1),
            "per_cpu": per_cpu,
            "load": [round(x, 2) for x in os.getloadavg()],
            "cpu_temp": cpu_temp,
            "mem_total": vm.total,
            "mem_used": vm.total - vm.available,
            "mem_available": vm.available,
            "swap_total": sw.total,
            "swap_used": sw.used,
            "swap_io_bps": swap_bps,  # troca ativa RAM<->disco: isso sim precede um travamento
            "disk_read_bps": (disk.read_bytes - prev.read_bytes) / dt if disk and prev else 0,
            "disk_write_bps": (disk.write_bytes - prev.write_bytes) / dt if disk and prev else 0,
        }

    # ------------------------------------------------------------------ GPU
    def _gpu_info(self) -> tuple[dict, dict[int, int]]:
        if self._gpu is None:
            return {"available": False}, {}
        n, h = pynvml, self._gpu
        mem = n.nvmlDeviceGetMemoryInfo(h)
        info = {
            "available": True,
            "name": n.nvmlDeviceGetName(h),
            "util": n.nvmlDeviceGetUtilizationRates(h).gpu,
            "mem_used": mem.used,
            "mem_total": mem.total,
            "temp": n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
        }
        try:
            info["power_w"] = round(n.nvmlDeviceGetPowerUsage(h) / 1000, 1)
        except n.NVMLError:
            info["power_w"] = None
        # VRAM por processo: compute (CUDA, ex. Ollama) + graphics (desktop, navegador).
        # Um PID pode aparecer nas duas listas com o mesmo valor; fica o maior.
        per_pid: dict[int, int] = {}
        for fn in (n.nvmlDeviceGetComputeRunningProcesses, n.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                for p in fn(h):
                    per_pid[p.pid] = max(per_pid.get(p.pid, 0), p.usedGpuMemory or 0)
            except n.NVMLError:
                pass
        return info, per_pid

    # ------------------------------------------------------------------ Ollama
    def _ollama(self) -> dict:
        try:
            r = self._http.get(f"{self.ollama_url}/api/ps")
            r.raise_for_status()
        except httpx.HTTPError:
            return {"available": False, "models": []}
        models = []
        for m in r.json().get("models", []):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            models.append(
                {
                    "name": m.get("name"),
                    "size": size,
                    "size_vram": vram,
                    "on_cpu": max(size - vram, 0),  # parte do modelo fora da GPU = lento/trava
                    "context_length": m.get("context_length"),
                    "expires_at": m.get("expires_at"),
                }
            )
        return {"available": True, "models": models}

    # ------------------------------------------------------------------ Docker
    def _refresh_docker(self) -> None:
        """Atualiza nomes/projetos dos containers a cada 10 s (CPU/RAM vêm dos processos)."""
        if time.monotonic() - self._docker_checked < 10:
            return
        self._docker_checked = time.monotonic()
        try:
            import docker
            from docker.errors import DockerException

            if self._docker is None:
                # Usa /var/run/docker.sock. Exige o usuário no grupo "docker", que equivale a
                # acesso root nesta máquina. Decisão consciente: monitor pessoal e só local.
                # Veja a seção "Acesso ao Docker" do README.md.
                self._docker = docker.from_env(timeout=3)
            found = {}
            for c in self._docker.containers.list():
                labels = c.labels
                found[c.id] = {
                    "id": c.id[:12],
                    "name": c.name,
                    "project": labels.get("com.docker.compose.project"),
                    "service": labels.get("com.docker.compose.service"),
                    "status": c.status,
                    "image": (c.image.tags or [c.attrs.get("Config", {}).get("Image", "?")])[0],
                }
            self._containers = found
            self._docker_status = "ok"
        except DockerException as e:
            self._docker = None
            self._containers = {}
            msg = str(e).lower()
            self._docker_status = "sem permissão" if "permission denied" in msg else "indisponível"

    # ------------------------------------------------------------------ processos
    @staticmethod
    def _container_of(pid: int) -> str | None:
        try:
            with open(f"/proc/{pid}/cgroup", encoding="utf-8") as f:
                m = _DOCKER_CGROUP.search(f.read())
            return m.group(1) if m else None
        except OSError:
            return None

    def _cached(self, proc: psutil.Process) -> _Cached | None:
        c = self._procs.get(proc.pid)
        if c is not None:
            return c
        try:
            with proc.oneshot():
                name = proc.name()
                user = proc.username()
                try:
                    cmd = " ".join(proc.cmdline())
                except (psutil.AccessDenied, psutil.ZombieProcess):
                    cmd = ""
                try:
                    cwd = proc.cwd()
                except (psutil.AccessDenied, psutil.ZombieProcess):
                    cwd = None
            proc.cpu_percent(None)  # primeira leitura é sempre 0; prepara a próxima
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None
        c = _Cached(proc, ProcInfo(proc.pid, name, cmd, cwd, user), self._container_of(proc.pid))
        self._procs[proc.pid] = c
        return c

    def sample(self) -> dict:
        self._refresh_docker()
        gpu, vram_by_pid = self._gpu_info()
        groups: dict[str, dict] = {
            g: {"name": g, "slot": self.classifier.slots.get(g), "cpu": 0.0, "rss": 0, "vram": 0, "nprocs": 0, "procs": []}
            for g in self.classifier.group_names()
        }
        containers = {
            cid: {**meta, "cpu": 0.0, "rss": 0, "nprocs": 0} for cid, meta in self._containers.items()
        }
        alive = set()
        for proc in psutil.process_iter():
            c = self._cached(proc)
            if c is None:
                continue
            alive.add(proc.pid)
            try:
                with proc.oneshot():
                    cpu = proc.cpu_percent(None) / self.ncpu  # % da máquina inteira (soma bate com o total)
                    rss = proc.memory_info().rss
                    threads = proc.num_threads()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            info = c.info
            cont = containers.get(c.container_id) if c.container_id else None
            if cont is not None and cont.get("project") and info.compose_project != cont["project"]:
                info = ProcInfo(info.pid, info.name, info.cmdline, info.cwd, info.user, cont["project"])
                c.info = info
            group = self.classifier.classify(info)
            if group == OTHER and c.container_id and "Docker (outros)" in groups:
                group = "Docker (outros)"
            vram = vram_by_pid.get(proc.pid, 0)
            g = groups[group]
            g["cpu"] += cpu
            g["rss"] += rss
            g["vram"] += vram
            g["nprocs"] += 1
            g["procs"].append(
                {
                    "pid": proc.pid,
                    "name": info.name,
                    "user": info.user,
                    "cmd": info.cmdline[:300],
                    "cpu": round(cpu, 2),
                    "rss": rss,
                    "vram": vram,
                    "threads": threads,
                    "container": cont["name"] if cont else None,
                }
            )
            if cont is not None:
                cont["cpu"] += cpu
                cont["rss"] += rss
                cont["nprocs"] += 1

        # Esquece processos que morreram (evita crescer o cache para sempre).
        for pid in list(self._procs):
            if pid not in alive:
                del self._procs[pid]

        for g in groups.values():
            g["cpu"] = round(g["cpu"], 2)
            g["procs"].sort(key=lambda p: (p["vram"], p["rss"]), reverse=True)
            g["procs"] = g["procs"][:25]

        with self._self.oneshot():
            me = {"cpu": round(self._self.cpu_percent(None) / self.ncpu, 2), "rss": self._self.memory_info().rss}

        return {
            "ts": time.time(),
            "system": self._system(),
            "gpu": gpu,
            "ollama": self._ollama(),
            "docker": {
                "status": self._docker_status,
                "containers": sorted(
                    ({**v, "cpu": round(v["cpu"], 2)} for v in containers.values()),
                    key=lambda v: v["rss"],
                    reverse=True,
                ),
            },
            "groups": sorted(groups.values(), key=lambda g: g["rss"] + g["vram"], reverse=True),
            "self": me,
        }
