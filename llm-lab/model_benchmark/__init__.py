"""Mini-benchmark: prompts fixos executados em vários modelos do Ollama, com checagem por regra."""

from .checks import CheckResult, ScoredRun, run_check, score, summarize
from .prompts import TASKS, Task, select_tasks
from .runner import DEFAULT_OPTIONS, DEFAULT_URL, RunRecord, run_benchmark
from .storage import save_results

__all__ = [
    "DEFAULT_OPTIONS",
    "DEFAULT_URL",
    "TASKS",
    "CheckResult",
    "RunRecord",
    "ScoredRun",
    "Task",
    "run_benchmark",
    "run_check",
    "save_results",
    "score",
    "select_tasks",
    "summarize",
]
