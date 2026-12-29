"""Video replay: playlists, end-of-video, source switching (GUI 'Add Video') and summaries."""

import json
import os
import threading
import time

import cv2
import numpy as np
import pytest

from src.sensor import FileSensor, expand_video_sources


def _write_clip(path, frames=8, shade=200):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 480))
    for _ in range(frames):
        writer.write(np.full((480, 640, 3), shade, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def clip_folder(tmp_path):
    folder = tmp_path / "clips"
    folder.mkdir()
    _write_clip(folder / "b_second.avi", frames=6)
    _write_clip(folder / "a_first.avi", frames=4)
    (folder / "notes.txt").write_text("not a video")
    return folder


def _drain(sensor):
    n = 0
    while True:
        _, color = sensor.get_frames()
        if color is None:
            return n
        n += 1


# --- FileSensor -------------------------------------------------------------

def test_folder_expands_to_sorted_videos(clip_folder):
    names = [os.path.basename(p) for p in expand_video_sources(clip_folder)]
    assert names == ["a_first.avi", "b_second.avi"]


def test_playlist_plays_every_clip_once_then_finishes(clip_folder):
    sensor = FileSensor(str(clip_folder))
    sensor.connect()
    assert _drain(sensor) == 10
    assert sensor.finished
    assert sensor.get_frames() == (None, None)
    sensor.disconnect()


def test_loop_restarts_playlist(clip_folder):
    sensor = FileSensor(str(clip_folder / "a_first.avi"), loop=True)
    sensor.connect()
    for _ in range(9):
        assert sensor.get_frames()[1] is not None
    assert not sensor.finished
    sensor.disconnect()


def test_progress_tracks_clip_and_frame(clip_folder):
    sensor = FileSensor([str(clip_folder / "a_first.avi"), str(clip_folder / "b_second.avi")])
    sensor.connect()
    for _ in range(5):
        sensor.get_frames()
    p = sensor.progress
    assert (p["clip"], p["clip_index"], p["clip_total"], p["frame"], p["frame_total"]) == \
        ("b_second.avi", 2, 2, 1, 6)
    sensor.disconnect()


# --- Pipeline ---------------------------------------------------------------

def _run_until(pipeline, condition, max_frames=200):
    for _ in range(max_frames):
        pipeline._process_frame(show_window=False)
        if condition():
            return
    raise AssertionError("condition not reached")


def test_replay_writes_summary_and_separate_logs(replay_config, clip_folder):
    from src.pipeline import Pipeline

    replay_config.sensor["source"] = str(clip_folder)
    pipeline = Pipeline(replay_config)
    assert pipeline.detector.depth_filter_enabled is False  # simulated depth
    assert os.sep + "replay" + os.sep in pipeline.log_dir

    pipeline.sensor.connect()
    starts = []
    real_reset = pipeline.tracker.reset
    pipeline.tracker.reset = lambda: (starts.append(pipeline.sensor.video_path), real_reset())
    _run_until(pipeline, lambda: pipeline.replay_finished)
    pipeline._process_frame(show_window=False)  # finished frame writes the summary

    summary = json.loads(open(os.path.join(pipeline.log_dir, "summary.json")).read())
    assert summary["finished"] is True
    assert [os.path.basename(c["clip"]) for c in summary["clips"]] == ["a_first.avi", "b_second.avi"]
    assert [c["frames"] for c in summary["clips"]] == [4, 6]
    assert set(summary["total"]) == {"total_in", "total_out", "occupancy", "net"}
    assert len(starts) == 2  # tracks reset at each clip start


def test_switch_source_resets_counts_and_plays_new_video(replay_config, clip_folder):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.sensor.connect()
    pipeline._process_frame(show_window=False)
    pipeline.counter.total_in = 4

    pipeline.switch_source([str(clip_folder / "b_second.avi")])
    pipeline._process_frame(show_window=False)

    assert pipeline.counter.total_in == 0
    assert pipeline.sensor.playlist == [str(clip_folder / "b_second.avi")]
    assert pipeline.sensor_error is None
    events = open(os.path.join(pipeline.log_dir, "events", os.listdir(os.path.join(pipeline.log_dir, "events"))[0])).read()
    assert "SOURCE_CHANGED" in events
    pipeline.sensor.disconnect()


def test_bad_source_reports_error_without_crashing(replay_config, tmp_path):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.sensor.connect()
    pipeline.switch_source([str(tmp_path / "missing.mp4")])
    pipeline._process_frame(show_window=False)
    assert pipeline.sensor_error
    pipeline._process_frame(show_window=False)  # keeps running, waiting for a new source
    assert pipeline.source_status()["error"]


def test_headless_replay_exits_at_end(replay_config, clip_folder):
    from src.pipeline import Pipeline

    replay_config.sensor["source"] = str(clip_folder)
    pipeline = Pipeline(replay_config)
    pipeline.exit_on_finish = True

    t = threading.Thread(target=pipeline.run, kwargs={"show_window": False}, daemon=True)
    t.start()
    t.join(timeout=60)
    assert not t.is_alive(), "run() did not return at the end of the replay"
    assert os.path.exists(os.path.join(pipeline.log_dir, "summary.json"))


def test_gui_mode_survives_unopenable_source(replay_config, tmp_path):
    from src.pipeline import Pipeline

    replay_config.sensor["source"] = str(tmp_path / "missing.mp4")
    pipeline = Pipeline(replay_config)
    pipeline.wait_for_source = True

    t = threading.Thread(target=pipeline.run, kwargs={"show_window": False}, daemon=True)
    t.start()
    deadline = time.time() + 10
    while pipeline.sensor_error is None and time.time() < deadline:
        time.sleep(0.05)
    assert pipeline.sensor_error and t.is_alive()
    pipeline.stop()
    t.join(timeout=5)
