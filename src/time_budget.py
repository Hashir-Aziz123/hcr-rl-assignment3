"""Wall-clock time budget shared by training and evaluation.

Kaggle hard-kills a notebook at its runtime limit (12 h on CPU) and a killed commit may not
keep its `/kaggle/working` output. To avoid losing work, the notebook passes an absolute
deadline (`--deadline-epoch`) to `run_experiments.py`. Long-running loops poll
`expired()` and, once the deadline passes, save a resumable checkpoint and raise
`TimeBudgetExhausted`. The orchestrator catches it, writes `RUN_STATUS.json`, and exits 0,
so the notebook finishes normally and Kaggle saves every output file. The next notebook
version (with this version's output attached as input) resumes where this one stopped.
"""

from __future__ import annotations

import os
import time
from typing import Optional

_ENV_KEY = "HCR_DEADLINE_EPOCH"


class TimeBudgetExhausted(RuntimeError):
    """Raised when the wall-clock deadline is reached; all progress has been checkpointed."""


def set_deadline(deadline_epoch: Optional[float]) -> None:
    """Set (or clear, with None) the absolute UNIX-time deadline for this process tree."""
    if deadline_epoch is None:
        os.environ.pop(_ENV_KEY, None)
    else:
        os.environ[_ENV_KEY] = repr(float(deadline_epoch))


def get_deadline() -> Optional[float]:
    raw = os.environ.get(_ENV_KEY)
    return float(raw) if raw else None


def remaining_sec() -> float:
    """Seconds left before the deadline (+inf when no deadline is set)."""
    deadline = get_deadline()
    return float("inf") if deadline is None else deadline - time.time()


def expired() -> bool:
    return remaining_sec() <= 0.0


def check(context: str = "") -> None:
    """Raise TimeBudgetExhausted if the deadline has passed."""
    if expired():
        raise TimeBudgetExhausted(f"Time budget reached{(' during ' + context) if context else ''}.")


def describe_remaining() -> str:
    rem = remaining_sec()
    if rem == float("inf"):
        return "no time limit"
    sign = "-" if rem < 0 else ""
    rem = abs(rem)
    return f"{sign}{int(rem // 3600)}h{int(rem % 3600 // 60):02d}m left"
