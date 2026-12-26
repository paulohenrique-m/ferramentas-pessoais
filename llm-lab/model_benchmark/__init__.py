"""Mini-benchmark: prompts fixos executados em vários modelos do Ollama."""

from .prompts import TASKS, Task, select_tasks
from .runner import DEFAULT_OPTIONS, DEFAULT_URL, RunRecord, run_benchmark

__all__ = ["DEFAULT_OPTIONS", "DEFAULT_URL", "TASKS", "RunRecord", "Task", "run_benchmark", "select_tasks"]
