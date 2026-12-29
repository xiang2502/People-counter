"""End-to-end: sensor replay -> detector -> tracker -> counter -> anomaly -> loggers."""

import threading
import time

from src.pipeline import Pipeline


def test_pipeline_processes_frames(replay_config):
    pipeline = Pipeline(replay_config)
    pipeline.sensor.connect()
    try:
        for _ in range(10):
            pipeline._process_frame(show_window=False)
        assert pipeline._frame_id == 10
        assert set(pipeline.counter.get_state()) == {"total_in", "total_out", "occupancy", "net"}
    finally:
        pipeline.sensor.disconnect()


def test_pipeline_fills_gui_queues(replay_config):
    import queue

    frames, stats = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
    pipeline = Pipeline(replay_config, frame_queue=frames, stats_queue=stats)
    pipeline.sensor.connect()
    try:
        pipeline._process_frame(show_window=False)
        frame = frames.get_nowait()
        assert frame.shape == (pipeline.preview_size[1], pipeline.preview_size[0], 3)
        assert stats.get_nowait()["frame_id"] == 1
    finally:
        pipeline.sensor.disconnect()


def test_pipeline_runs_in_worker_thread(replay_config):
    """GUI mode runs the pipeline off the main thread; run() must not crash there."""
    pipeline = Pipeline(replay_config)
    errors = []

    def worker():
        try:
            pipeline.run(show_window=False)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    deadline = time.time() + 30
    while pipeline._frame_id < 3 and t.is_alive() and time.time() < deadline:
        time.sleep(0.1)
    pipeline.stop()
    t.join(timeout=10)

    assert not errors, f"pipeline.run raised in worker thread: {errors[0]!r}"
    assert pipeline._frame_id >= 3


def test_conf_threshold_live_change_and_save(replay_config, tmp_path):
    import json
    import re

    from src.pipeline import Pipeline

    # Save into a copy, never the real etc/config.json
    cfg_copy = tmp_path / "config.json"
    cfg_copy.write_text(open(replay_config.config_path).read())
    replay_config._config_path = cfg_copy

    pipeline = Pipeline(replay_config)
    pipeline.set_conf_threshold(0.3)
    assert pipeline.detector.conf_threshold == 0.3
    pipeline.set_conf_threshold(5)          # clamped
    assert pipeline.detector.conf_threshold == 0.99
    pipeline.set_conf_threshold(0.62)

    before = cfg_copy.read_text()
    pipeline.save_conf_threshold()
    after = cfg_copy.read_text()
    assert json.loads(after)["detector"]["conf_threshold"] == 0.62
    # only the threshold changed, formatting kept
    assert re.sub(r'"conf_threshold": [0-9.]+', "", before) == re.sub(r'"conf_threshold": [0-9.]+', "", after)

    events_dir = tmp_path / "log" / "replay"
    logged = "".join(p.read_text() for p in events_dir.rglob("*.jsonl"))
    assert "CONF_THRESHOLD_CHANGED" in logged


def test_detector_uses_live_threshold(loaded_detector):
    import numpy as np

    frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    old = loaded_detector.conf_threshold
    try:
        loaded_detector.conf_threshold = 0.99
        strict = loaded_detector.detect(frame)
        loaded_detector.conf_threshold = 0.01
        loose = loaded_detector.detect(frame)
        assert len(loose) >= len(strict)
        assert all(d.score >= 0.01 for d in loose)
    finally:
        loaded_detector.conf_threshold = old


def test_stop_only_signals_and_worker_releases_sensor(replay_config):
    """Closing must not disconnect the sensor under a frame in progress; the worker releases it."""
    import threading
    import time

    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    t = threading.Thread(target=pipeline.run, kwargs={"show_window": False}, daemon=True)
    t.start()
    deadline = time.time() + 30
    while pipeline._frame_id < 2 and time.time() < deadline:
        time.sleep(0.05)

    pipeline.stop()                          # from another thread, like the GUI close button
    assert pipeline.sensor.is_connected or not t.is_alive()  # not yanked away mid-frame
    t.join(timeout=10)
    assert not t.is_alive()
    assert not pipeline.sensor.is_connected  # released by the worker on exit
    pipeline.close()                         # idempotent


def test_camera_does_not_reconnect_after_disconnect():
    from src.sensor import FemtoBoltSensor

    sensor = FemtoBoltSensor({"reconnect_attempts": 1})
    sensor.connect = lambda: (_ for _ in ()).throw(AssertionError("must not reconnect during shutdown"))
    sensor.disconnect()
    assert sensor.get_frames() == (None, None)


def test_reset_from_the_gui_thread_is_applied_by_the_worker_between_frames(replay_config):
    """Reset Counters used to clear the tracker and counter from the GUI thread while the worker
    was in the middle of a frame. Now it is queued and applied at the start of the next frame,
    and people being tracked keep their IDs."""
    import threading

    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.sensor.connect()
    for _ in range(5):
        pipeline._process_frame(show_window=False)
    pipeline.counter.total_in = 7
    tracker_frame = pipeline.tracker.frame_id

    gui = threading.Thread(target=pipeline.reset_counters, args=("manual_commissioning_reset",))
    gui.start()
    gui.join()
    assert pipeline.counter.total_in == 7                    # nothing touched from the GUI thread

    pipeline._process_frame(show_window=False)               # worker applies it
    assert pipeline.counter.total_in == 0
    assert pipeline.tracker.frame_id == tracker_frame + 1    # tracker kept running, not reset
    pipeline.close()


def test_worker_keeps_running_after_a_bad_frame(replay_config):
    import threading

    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    calls = {"n": 0}
    real = pipeline._process_frame

    def flaky(show_window=True):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("camera hiccup")
        if calls["n"] >= 8:
            pipeline.stop()
        return real(show_window)

    pipeline._process_frame = flaky
    worker = threading.Thread(target=pipeline.run, kwargs={"show_window": False})
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive() and calls["n"] >= 8        # went on after the error
