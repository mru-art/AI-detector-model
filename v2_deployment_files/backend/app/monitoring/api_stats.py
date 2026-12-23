"""In-memory request statistics for the dashboard. They reset when the server restarts;
long-term metrics belong in Prometheus (plan phase 7)."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


class ApiStats:
    BUCKET_S = 300  # five minutes

    def __init__(self, maxlen: int = 5000):
        self._events: deque[tuple[float, str, int, float]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, path: str, status: int, ms: float) -> None:
        with self._lock:
            self._events.append((time.time(), path, status, ms))

    def summary(self, window_s: int = 3600) -> dict:
        now = time.time()
        with self._lock:
            events = [e for e in self._events if now - e[0] <= window_s]
        n = len(events)
        server_errors = sum(1 for e in events if e[2] >= 500)
        client_errors = sum(1 for e in events if 400 <= e[2] < 500)
        latencies = [e[3] for e in events]

        buckets = max(1, window_s // self.BUCKET_S)
        counts = [0] * buckets
        errors = [0] * buckets
        for ts, _path, status, _ms in events:
            i = min(buckets - 1, int((now - ts) // self.BUCKET_S))
            counts[buckets - 1 - i] += 1
            if status >= 500:
                errors[buckets - 1 - i] += 1

        per_path: dict[str, list[float]] = defaultdict(list)
        for _ts, path, _status, ms in events:
            per_path[path].append(ms)
        endpoints = sorted(
            ({"path": p, "count": len(v), "avg_ms": sum(v) / len(v), "p95_ms": percentile(v, 0.95)}
             for p, v in per_path.items()),
            key=lambda d: -d["count"])[:6]

        return {
            "window_minutes": window_s // 60,
            "requests": n,
            "server_errors": server_errors,
            "client_errors": client_errors,
            "error_rate": (server_errors / n) if n else 0.0,
            "avg_ms": (sum(latencies) / n) if n else None,
            "p95_ms": percentile(latencies, 0.95),
            "series": [{"requests": c, "errors": e} for c, e in zip(counts, errors)],
            "endpoints": endpoints,
        }


api_stats = ApiStats()
