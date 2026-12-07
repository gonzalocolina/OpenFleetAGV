"""Host CPU load for the dashboard status bar, from the standard library only."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

PROC_STAT = Path("/proc/stat")


def _read_proc_stat(path: Path = PROC_STAT) -> tuple[int, int] | None:
    """(busy, total) jiffies summed over every CPU, or None where /proc/stat does not exist."""
    try:
        first = path.read_text().split("\n", 1)[0].split()
    except OSError:
        return None
    if not first or first[0] != "cpu":
        return None
    values = [int(v) for v in first[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
    total = sum(values[:8])  # guest time is already counted in user/nice
    return total - idle, total


class CpuSampler:
    """Fraction of host CPU in use (0..1) over the last `period` seconds.

    Linux reads /proc/stat; other Unix systems fall back to the 1-minute load average
    divided by the CPU count; where neither exists the value is None.
    """

    def __init__(self, period: float = 1.0, path: Path = PROC_STAT) -> None:
        self.period, self.path = period, path
        self._lock = threading.Lock()
        self._last = _read_proc_stat(path)
        self._last_time = time.monotonic()
        self._value: float | None = None

    def value(self) -> float | None:
        with self._lock:
            now = time.monotonic()
            if self._last is None:
                return self._loadavg()
            if now - self._last_time >= self.period or self._value is None:
                sample = _read_proc_stat(self.path)
                if sample is not None:
                    busy = sample[0] - self._last[0]
                    total = sample[1] - self._last[1]
                    if total > 0:
                        self._value = min(1.0, max(0.0, busy / total))
                        self._last, self._last_time = sample, now
            return self._value

    @staticmethod
    def _loadavg() -> float | None:
        try:
            return min(1.0, os.getloadavg()[0] / (os.cpu_count() or 1))
        except (AttributeError, OSError):
            return None


cpu = CpuSampler()
