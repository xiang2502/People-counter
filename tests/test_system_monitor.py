"""CPU / GPU / RAM readings for the GUI."""

import time

from src.system_monitor import SystemMonitor


def _card(tmp_path, name, value):
    path = tmp_path / "card0" / name
    path.parent.mkdir(parents=True)
    path.write_text(str(value))
    return path


def test_cpu_and_ram_are_plausible(tmp_path):
    s = SystemMonitor(str(tmp_path)).sample()
    assert 0 <= s["cpu"] <= 100 and s["app_cpu"] >= 0
    assert 0 < s["ram_used_gb"] < s["ram_total_gb"]
    assert s["gpu"] is None  # no GPU found


def test_intel_gpu_usage_is_the_time_not_asleep(tmp_path):
    path = _card(tmp_path, "power/rc6_residency_ms", 1000)
    m = SystemMonitor(str(tmp_path))
    m._last_rc6 = (1000.0, time.monotonic() - 2.0)
    path.write_text("2500")  # asleep 1.5 s of 2 s
    assert abs(m.sample()["gpu"] - 25) < 2
    path.write_text("10")    # counter restarted: no reading rather than a wrong one
    assert m.sample()["gpu"] is None


def test_amd_gpu_usage_is_read_from_the_driver(tmp_path):
    _card(tmp_path, "device/gpu_busy_percent", 42)
    assert SystemMonitor(str(tmp_path)).sample()["gpu"] == 42
