"""
CPU, GPU and RAM usage of this computer, for the GUI status card.

GPU usage needs no root and no vendor tools on Linux:
    - Intel: share of time the GPU was awake (not in its RC6 sleep state)
    - AMD:   the driver's own busy percentage
Elsewhere the GPU reading is None.
"""

import glob
import os
import time

import psutil


class SystemMonitor:
    """Call sample() about once a second; percentages cover the time since the last call."""

    def __init__(self, drm_root="/sys/class/drm"):
        self._process = psutil.Process()
        self._cores = psutil.cpu_count() or 1
        self._intel = self._find(drm_root, "power/rc6_residency_ms")
        self._amd = self._find(drm_root, "device/gpu_busy_percent")
        self._last_rc6 = None
        psutil.cpu_percent(None)  # the first call only sets the starting point
        self._process.cpu_percent(None)
        self._gpu_percent()

    @staticmethod
    def _find(root, name):
        for path in sorted(glob.glob(os.path.join(root, "card*", name))):
            if SystemMonitor._read(path) is not None:
                return path
        return None

    @staticmethod
    def _read(path):
        try:
            with open(path) as f:
                return float(f.read())
        except (OSError, ValueError):
            return None

    def _gpu_percent(self):
        if self._amd:
            return self._read(self._amd)
        if not self._intel:
            return None
        asleep_ms, now = self._read(self._intel), time.monotonic()
        last, self._last_rc6 = self._last_rc6, (asleep_ms, now)
        if last is None or last[0] is None or asleep_ms is None or now <= last[1] or asleep_ms < last[0]:
            return None
        asleep = (asleep_ms - last[0]) / ((now - last[1]) * 1000.0)
        return min(100.0, max(0.0, 100.0 * (1.0 - asleep)))

    def sample(self):
        """
        Returns:
            dict: cpu, app_cpu, gpu, ram in percent of the whole computer (gpu may be None),
                  ram_used_gb, ram_total_gb
        """
        mem = psutil.virtual_memory()
        return {
            "cpu": psutil.cpu_percent(None),
            "app_cpu": self._process.cpu_percent(None) / self._cores,
            "gpu": self._gpu_percent(),
            "ram": mem.percent,
            "ram_used_gb": (mem.total - mem.available) / 1024 ** 3,
            "ram_total_gb": mem.total / 1024 ** 3,
        }
