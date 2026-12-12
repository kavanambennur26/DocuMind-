
import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

from config.settings import OUTPUT_DIR


class LatencyTracker:
    """Track and report application response latency."""

    def __init__(self, log_file: str | Path | None = None):
        self.log_file = Path(
            log_file or OUTPUT_DIR / "latency_log.json"
        )
        self.records: list[dict[str, Any]] = []

        if self.log_file.exists():
            try:
                self.records = json.loads(
                    self.log_file.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, OSError):
                self.records = []

    def start(self) -> float:
        """Start a high-resolution timer."""
        return time.perf_counter()

    def stop(
        self,
        start_time: float,
        operation: str = "query",
        target_ms: float = 5000.0,
    ) -> dict[str, Any]:
        """Record elapsed time and target status."""
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        record = {
            "timestamp": time.time(),
            "operation": operation,
            "latency_ms": round(elapsed_ms, 3),
            "target_ms": target_ms,
            "target_met": elapsed_ms < target_ms,
        }

        self.records.append(record)
        self._save()

        return record

    def _save(self) -> None:
        """Persist latency measurements."""
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        self.log_file.write_text(
            json.dumps(self.records, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _percentile(
        values: list[float],
        percentile: float,
    ) -> float:
        """Calculate a percentile using linear interpolation."""
        if not values:
            return 0.0

        ordered = sorted(values)

        if len(ordered) == 1:
            return ordered[0]

        position = (len(ordered) - 1) * percentile / 100
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower

        return (
            ordered[lower] * (1 - fraction)
            + ordered[upper] * fraction
        )

    def summary(self) -> dict[str, Any]:
        """Summarize recorded latency measurements."""
        if not self.records:
            return {
                "count": 0,
                "average_ms": 0.0,
                "median_ms": 0.0,
                "p95_ms": 0.0,
                "max_ms": 0.0,
                "target_met_percent": 0.0,
            }

        values = [
            float(record["latency_ms"])
            for record in self.records
        ]

        successful = sum(
            bool(record["target_met"])
            for record in self.records
        )

        return {
            "count": len(values),
            "average_ms": round(mean(values), 3),
            "median_ms": round(self._percentile(values, 50), 3),
            "p95_ms": round(self._percentile(values, 95), 3),
            "max_ms": round(max(values), 3),
            "target_met_percent": round(
                successful / len(values) * 100, 2
            ),
        }
