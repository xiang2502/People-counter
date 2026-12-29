"""Floor calibration and parallax (ground point) correction on synthetic scenes."""

import math

import numpy as np
import pytest

from src.calibration import (CalibrationError, FloorCalibration, Intrinsics, fit_floor,
                             load_calibration, save_calibration)

K = Intrinsics.from_fov(640, 480)


def _plane(height_mm, tilt_deg):
    """Floor plane (n, d) in camera coords for a camera tilted about its X axis."""
    t = math.radians(tilt_deg)
    return np.array([0.0, math.sin(t), -math.cos(t)]), float(height_mm)


def _floor_depth(n, d, k=K):
    rx, ry = k.rays()
    n_dot_ray = n[0] * rx + n[1] * ry + n[2]
    with np.errstate(divide="ignore"):
        z = -d / n_dot_ray
    z[(z <= 0) | ~np.isfinite(z)] = 0
    return z.astype(np.float32)


def _scene(height=2800, tilt=0.0, noise=4.0, seed=0, obstacle=True, wall=False):
    n, d = _plane(height, tilt)
    depth = _floor_depth(n, d)
    rng = np.random.default_rng(seed)
    if obstacle:  # 800 mm tall box: closer to the camera by 800/cos(tilt) along Z
        depth[300:380, 80:200] = _floor_depth(n, d - 800)[300:380, 80:200]
    if wall:      # vertical wall 700 mm to the right of the optical axis
        rx, _ = K.rays()
        wall_z = np.where(rx > 0, 700.0 / np.maximum(rx, 1e-6), np.inf).astype(np.float32)
        depth = np.where((wall_z < depth) & (wall_z > 0), wall_z, depth)
    depth += rng.normal(0, noise, depth.shape).astype(np.float32)
    depth[rng.random(depth.shape) < 0.05] = 0  # dropouts
    return depth


# --- fitting ---------------------------------------------------------------

@pytest.mark.parametrize("height,tilt", [(2800, 0.0), (2600, 8.0), (3200, 15.0)])
def test_fit_recovers_height_and_tilt(height, tilt):
    frames = [_scene(height, tilt, seed=s) for s in range(5)]
    calib = fit_floor(frames, K)
    assert calib.camera_height_mm == pytest.approx(height, abs=15)
    assert calib.tilt_deg == pytest.approx(tilt, abs=0.7)
    assert calib.rms_mm < 10
    assert calib.frames == 5


def test_fit_ignores_wall():
    calib = fit_floor([_scene(2800, 5.0, wall=True, seed=s) for s in range(3)], K)
    assert calib.camera_height_mm == pytest.approx(2800, abs=20)
    assert calib.tilt_deg == pytest.approx(5.0, abs=1.0)


def test_fit_rejects_cluttered_or_empty_view():
    with pytest.raises(CalibrationError):
        fit_floor([np.zeros((480, 640), np.float32)], K)
    with pytest.raises(CalibrationError):
        fit_floor([], K)


# --- geometry --------------------------------------------------------------

def _calib(height=2800, tilt=10.0):
    n, d = _plane(height, tilt)
    return FloorCalibration(K, tuple(n), d)


def test_height_map_measures_height_above_tilted_floor():
    calib = _calib(2800, 10.0)
    n, d = np.asarray(calib.normal), calib.d
    floor = _floor_depth(n, d)
    hm = calib.height_map(floor)
    valid = floor > 0
    assert np.abs(hm[valid]).max() < 1.0

    # a plane 1700 mm above the floor reads 1700 everywhere, including the image edges
    head_plane = _floor_depth(n, d - 1700)
    hm = calib.height_map(head_plane)
    assert hm[head_plane > 0] == pytest.approx(1700, abs=1.0)


@pytest.mark.parametrize("tilt", [0.0, 12.0])
@pytest.mark.parametrize("foot_px", [(320, 240), (600, 60), (40, 450)])
def test_ground_pixel_puts_head_back_over_the_foot(tilt, foot_px):
    calib = _calib(2800, tilt)
    n, d = np.asarray(calib.normal), calib.d
    fu, fv = foot_px
    # foot on the floor at that pixel, head 1700 mm straight up
    z = -d / np.dot(n, [(fu - K.cx) / K.fx, (fv - K.cy) / K.fy, 1.0])
    foot = K.backproject(fu, fv, z)
    head = foot + 1700 * n
    hu, hv = K.project(head)

    gu, gv = calib.ground_pixel(hu, hv, 1700)
    assert (gu, gv) == pytest.approx((fu, fv), abs=0.5)


def test_parallax_is_large_at_the_edge_without_correction():
    """Documents the size of the error the correction removes."""
    calib = _calib(2800, 0.0)
    gu, _ = calib.ground_pixel(620, 240, 1700)
    assert abs(620 - gu) > 150  # a head near the edge stands far inward of where it appears
    assert calib.ground_pixel(320, 240, 1700) == pytest.approx((320, 240), abs=1e-6)


def test_intrinsics_scaling():
    k2 = K.scaled_to(1280, 960)
    assert (k2.fx, k2.cx, k2.width) == pytest.approx((K.fx * 2, K.cx * 2, 1280))


def test_save_load_roundtrip(tmp_path):
    import os
    import stat

    calib = fit_floor([_scene(2750, 6.0)], K)
    path = tmp_path / "calibration.json"
    save_calibration(calib, str(path))
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o644

    loaded = load_calibration(str(path))
    assert loaded.camera_height_mm == pytest.approx(calib.camera_height_mm, abs=0.1)
    assert loaded.tilt_deg == pytest.approx(calib.tilt_deg, abs=0.01)
    assert loaded.intrinsics == calib.intrinsics


def test_load_missing_or_invalid(tmp_path):
    assert load_calibration(str(tmp_path / "none.json")) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_calibration(str(bad)) is None


# --- pipeline integration ---------------------------------------------------

def test_pipeline_floor_calibration_job(replay_config):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.source_kind = "camera"          # pretend live depth camera
    pipeline.sensor.intrinsics = K
    pipeline.request_floor_calibration(frames=4)
    for s in range(4):
        pipeline._step_calibration_job(_scene(2700, 7.0, seed=s))

    job = pipeline.calibration_job
    assert job["state"] == "done", job.get("error")
    calib = job["result"]
    assert calib.camera_height_mm == pytest.approx(2700, abs=15)
    assert calib.tilt_deg == pytest.approx(7.0, abs=0.7)

    pipeline.apply_calibration(calib)
    assert load_calibration(pipeline.calibration_path).camera_height_mm == pytest.approx(2700, abs=15)

    # height of the floor and of an 800 mm box, measured through the calibrated height map
    depth = _scene(2700, 7.0, noise=0.0, seed=9)
    pipeline._last_depth, pipeline._last_height_map = depth, pipeline._height_map(depth)
    assert pipeline.measure_at(500, 100)["height_mm"] == pytest.approx(0, abs=20)
    assert pipeline.measure_at(140, 340)["height_mm"] == pytest.approx(800, abs=20)

    pipeline.clear_calibration()
    assert pipeline.calibration is None and load_calibration(pipeline.calibration_path) is None


def test_calibration_refused_for_video(replay_config):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.request_floor_calibration()
    pipeline._step_calibration_job(_scene())
    assert pipeline.calibration_job["state"] == "error"
    assert "live depth camera" in pipeline.calibration_job["error"]


def test_ground_correction_moves_edge_heads_inward_and_roi_uses_foot(replay_config, tmp_path):
    from src.pipeline import Pipeline
    from src.yolox_detector import Detection
    from src.zone_editor import save_gate

    zones = tmp_path / "zones_center.json"
    # ROI covers only the central part of the image
    save_gate(str(zones), "gate_01", [[200, 240], [440, 240]], "top_to_bottom",
              [[200, 120], [440, 120], [440, 360], [200, 360]], [640, 480])
    replay_config.counting["zones_file"] = str(zones)
    pipeline = Pipeline(replay_config)
    pipeline.calibration = _calib(2800, 0.0)
    pipeline.frame_size = (640, 480)

    edge = Detection(560, 220, 620, 260, 0.9, height_mm=1700)   # head appears outside the ROI
    center = Detection(300, 220, 340, 260, 0.9, height_mm=1700)
    pipeline._apply_ground_correction([edge, center], None)

    gx = edge.cx + edge.ground_offset[0]
    assert 320 < gx < 440                     # the person actually stands inside the ROI
    assert abs(center.ground_offset[0]) < 10  # near the centre there is little parallax

    # Without a height reading the default head height is used
    nodepth = Detection(560, 220, 620, 260, 0.9)
    pipeline._apply_ground_correction([nodepth], None)
    assert nodepth.ground_offset[0] < -100


def test_tracker_tracks_ground_point_but_keeps_head_box():
    from src.tracker import ByteTracker
    from src.yolox_detector import Detection

    tracker = ByteTracker()
    for i in range(5):
        d = Detection(500 + i, 200, 560 + i, 260, 0.9)
        d.ground_offset = (-150.0, 0.0)
        tracks = tracker.update([d])
    t = tracks[0]
    assert t.cx == pytest.approx(530 + 4 - 150, abs=3)       # tracked at the ground point
    hx1, _, hx2, _ = t.head_bbox
    assert (hx1 + hx2) / 2 == pytest.approx(534, abs=3)       # head box drawn where the head is
