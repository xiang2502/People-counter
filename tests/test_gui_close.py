"""
Closing the GUI is graceful: the pipeline thread finishes its frame and releases
the sensor itself, Tk tears down without stray callbacks, nothing is printed
but the normal shutdown log.

Runs the real app in a subprocess (Tk needs its own main thread) on a short
synthetic video. Skip with SKIP_GUI_TESTS=1 (e.g. on a machine without a display).
"""

import os
import subprocess
import sys
import textwrap

import pytest

from tests.conftest import PROJECT_ROOT

pytest.importorskip("customtkinter")
pytestmark = pytest.mark.skipif(os.environ.get("SKIP_GUI_TESTS") == "1", reason="SKIP_GUI_TESTS=1")

APP = textwrap.dedent("""
    import sys, time, threading
    sys.path.insert(0, {root!r})
    from src.config_loader import ConfigLoader
    cfg = ConfigLoader({config!r})
    cfg.sensor["type"] = "file"
    cfg.sensor["source"] = {video!r}
    cfg.sensor["loop"] = True
    cfg.logging["dir"] = {logdir!r}
    cfg.counting["zones_file"] = {zones!r}
    cfg["calibration"] = {{**cfg.get("calibration", {{}}), "file": {calib!r}}}
    cfg["depth_analysis"] = {{**cfg.get("depth_analysis", {{}}), "background_file": {bg!r}}}

    from src.gui import PeopleCounterApp
    app = PeopleCounterApp(cfg)

    def close_when_running():
        if app.pipeline._frame_id < 3:          # wait until frames are flowing
            app.after(100, close_when_running)
            return
        {close_call}

    app.after(200, close_when_running)
    app.after(60000, lambda: (print("TIMEOUT"), app.destroy()))  # never hang the test run
    app.mainloop()
    print("WORKER_ALIVE", app.worker_thread.is_alive())
    print("SENSOR_CONNECTED", app.pipeline.sensor.is_connected)
    print("OTHER_THREADS", [t.name for t in threading.enumerate()
                            if t is not threading.main_thread() and not t.daemon])
""")

# Anything like this in the output means closing was not clean
BAD = ("Traceback", "Exception in Tkinter callback", "invalid command name", "TclError",
       "WARNING", "ERROR", "Attempting reconnect", "TIMEOUT", "Segmentation fault")


def _run_app(replay_config, tmp_path, close_call):
    script = tmp_path / "app.py"
    script.write_text(APP.format(
        root=str(PROJECT_ROOT), config=str(replay_config.config_path),
        video=replay_config.sensor["source"], logdir=str(tmp_path / "log"),
        zones=replay_config.counting["zones_file"],
        calib=replay_config["calibration"]["file"],
        bg=replay_config["depth_analysis"]["background_file"],
        close_call=close_call,
    ))
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          timeout=120, cwd=str(PROJECT_ROOT))
    return proc, proc.stdout + proc.stderr


@pytest.mark.parametrize("close_call", [
    "app.on_closing()",                                  # the window's close button
    "app.after(0, app.on_closing); app.on_closing()",    # double click on close
])
def test_gui_closes_gracefully(replay_config, tmp_path, close_call):
    proc, out = _run_app(replay_config, tmp_path, close_call)

    assert proc.returncode == 0, out
    bad = [line for line in out.splitlines() if any(b in line for b in BAD)]
    assert not bad, "unexpected output while closing:\n" + "\n".join(bad)

    # shutdown happened, in order, exactly once
    steps = ["Closing application", "Stopping pipeline", "Pipeline stopped, sensor released",
             "Application shutdown complete"]
    positions = [out.find(s) for s in steps]
    assert all(p >= 0 for p in positions), out
    assert positions == sorted(positions), out
    assert out.count("Pipeline stopped, sensor released") == 1

    assert "WORKER_ALIVE False" in out
    assert "SENSOR_CONNECTED False" in out
    assert "OTHER_THREADS []" in out
