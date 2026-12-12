
import os
import time
from datetime import datetime, timezone

import psutil


class SystemMonitor:
    """Monitor system and application resource usage."""

    def __init__(self):
        self.process = psutil.Process(os.getpid())

    def get_metrics(self) -> dict:
        """Collect current CPU, RAM, and disk metrics."""
        cpu_percent = psutil.cpu_percent(interval=0.3)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(os.path.abspath(os.sep))

        process_memory = self.process.memory_info()

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cpu_percent": cpu_percent,
            "ram_percent": memory.percent,
            "ram_total_gb": round(
                memory.total / (1024 ** 3), 2
            ),
            "ram_available_gb": round(
                memory.available / (1024 ** 3), 2
            ),
            "process_memory_mb": round(
                process_memory.rss / (1024 ** 2), 2
            ),
            "disk_percent": disk.percent,
            "disk_free_gb": round(
                disk.free / (1024 ** 3), 2
            ),
        }

    def get_snapshot(self) -> dict:
        """Return a timestamped monitoring snapshot."""
        metrics = self.get_metrics()
        metrics["status"] = self._get_status(metrics)
        return metrics

    @staticmethod
    def _get_status(metrics: dict) -> str:
        """Determine resource health using conservative thresholds."""
        if (
            metrics["cpu_percent"] >= 90
            or metrics["ram_percent"] >= 90
            or metrics["disk_percent"] >= 95
        ):
            return "Critical"

        if (
            metrics["cpu_percent"] >= 75
            or metrics["ram_percent"] >= 75
            or metrics["disk_percent"] >= 85
        ):
            return "Warning"

        return "Healthy"


if __name__ == "__main__":
    monitor = SystemMonitor()
    print(monitor.get_snapshot())
