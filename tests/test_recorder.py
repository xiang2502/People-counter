"""RGB + depth recording and replaying it with real depth."""

import os

import numpy as np

from src.calibration import Intrinsics
from src.recorder import DepthRecorder, is_recording
from src.sensor import FileSensor, expand_video_sources

K = Intrinsics.from_fov(64, 48)


def _frames(n):
    for i in range(n):
        color = np.full((48, 64, 3), 40 + 10 * i, np.uint8)
        depth = np.full((48, 64), 2800, np.uint16)
        depth[10:20, 10:20] = 1100 + i  # a head, different every frame
        yield color, depth


def _record(root, n=5, **kw):
    rec = DepthRecorder(str(root), fps=10, intrinsics=K, **kw)
    for color, depth in _frames(n):
        rec.write(color, depth)
    return rec.close()


def test_recording_replays_with_the_exact_depth(tmp_path):
    folder = _record(tmp_path)
    assert is_recording(folder) and is_recording(os.path.join(folder, "color.mp4"))

    sensor = FileSensor(folder)
    sensor.connect()
    assert sensor.real_depth and sensor.intrinsics == K
    got = []
    while True:
        depth, color = sensor.get_frames()
        if color is None:
            break
        got.append(depth)
    expected = [d for _, d in _frames(5)]
    assert len(got) == 5
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(g, e)   # lossless depth, in sync with the color frames


def test_folder_of_recordings_and_videos_expands_to_clips(tmp_path):
    a = _record(tmp_path / "recs")
    (tmp_path / "recs" / "plain.mp4").write_bytes(b"")
    clips = expand_video_sources(str(tmp_path / "recs"))
    assert os.path.join(a, "color.mp4") in clips and str(tmp_path / "recs" / "plain.mp4") in clips


def test_recording_keeps_calibration_and_background(tmp_path):
    cal = tmp_path / "calibration.json"
    cal.write_text("{}")
    bg = tmp_path / "bg.npz"
    np.savez(bg, depth=np.zeros((2, 2)))
    folder = _record(tmp_path / "recs", calibration_path=str(cal), background_path=str(bg))
    assert os.path.isfile(os.path.join(folder, "calibration.json"))
    assert os.path.isfile(os.path.join(folder, "background.npz"))


def test_unfinished_recording_is_still_replayable(tmp_path):
    rec = DepthRecorder(str(tmp_path), fps=10, intrinsics=K)
    for color, depth in _frames(3):
        rec.write(color, depth)
    rec._writer.release()              # app killed: close() never ran
    sensor = FileSensor(rec.folder)
    sensor.connect()
    assert sensor.real_depth and sensor.get_frames()[1] is not None


def test_pipeline_records_only_the_live_camera(replay_config, tmp_path):
    from src.pipeline import Pipeline

    replay_config["recording"] = {"dir": str(tmp_path / "recs")}
    pipeline = Pipeline(replay_config)
    frames = list(_frames(4))

    pipeline.start_recording()
    pipeline._step_recording(*frames[0])      # video source: nothing is recorded
    assert pipeline.recorder is None

    pipeline.source_kind = "camera"
    for color, depth in frames:
        pipeline._step_recording(color, depth)
    assert pipeline.recording_status["active"] and pipeline.recording_status["frames"] == 4
    pipeline.stop_recording()
    pipeline._step_recording(*frames[0])
    status = pipeline.recording_status
    assert not status["active"] and is_recording(status["last"])

    sensor = FileSensor(status["last"])
    sensor.connect()
    n = 0
    while sensor.get_frames()[1] is not None:
        n += 1
    assert n == 4
