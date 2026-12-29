"""Depth analysis on synthetic overhead scenes: objects, people seen by depth, depth tailgating."""

import numpy as np
import pytest

from src.calibration import Intrinsics
from src.depth_analysis import (DepthAnalyzer, load_background, median_depth, save_background)
from src.tracker import Track

K = Intrinsics.from_fov(640, 480)
CAM_H = 2800.0


def _empty():
    return np.full((480, 640), CAM_H, np.float32)  # vertical camera over a flat floor


def _px(mm, height_mm):
    """Size in pixels of mm at a given height above the floor."""
    return mm * K.fx / (CAM_H - height_mm)


def _add_box(depth, u, v, size_mm, height_mm):
    r = int(_px(size_mm / 2, height_mm))
    depth[v - r:v + r, u - r:u + r] = CAM_H - height_mm


def _add_person(depth, u, v, head_h=1700.0, shoulder_h=1450.0):
    yy, xx = np.mgrid[0:480, 0:640]
    dist = np.hypot(xx - u, yy - v)
    depth[dist < _px(230, shoulder_h)] = CAM_H - shoulder_h
    depth[dist < _px(100, head_h)] = CAM_H - head_h


def _head_track(tid, u, v, head_h=1700.0):
    r = _px(110, head_h)
    return Track(tid, [u - r, v - r, u + r, v + r])


def _analyzer(**cfg):
    a = DepthAnalyzer({"confirm_frames": 3, "object_alert_seconds": 1.0, **cfg}, min_separation_mm=400)
    a.set_background(_empty())
    return a


def _run(a, depth, tracks=(), frames=10, dt=0.2, roi=()):
    hm = np.clip(CAM_H - depth, 0, CAM_H)
    events, result = [], None
    for i in range(frames):
        result = a.update(depth, hm, K, list(tracks), roi, CAM_H, now=i * dt)
        events += result.events
    return result, events


def test_chair_in_gate_raises_object_alert_once():
    depth = _empty()
    _add_box(depth, 320, 260, 400, 900)   # 40 x 40 cm, 0.9 m tall
    result, events = _run(_analyzer(), depth)

    assert [e.anomaly_type for e in events] == ["OBJECT_IN_GATE"]
    d = events[0].details
    assert d["height_mm"] == pytest.approx(900, abs=30)
    assert d["footprint_m2"] == pytest.approx(0.16, rel=0.3)
    assert len(result.objects) == 1 and result.people == 0


def test_object_needs_to_stay():
    depth = _empty()
    _add_box(depth, 320, 260, 400, 900)
    _, events = _run(_analyzer(), depth, frames=3, dt=0.2)  # 0.4 s < 1 s
    assert events == []


def test_detected_person_is_not_an_object_or_extra():
    depth = _empty()
    _add_person(depth, 300, 240)
    result, events = _run(_analyzer(), depth, tracks=[_head_track(1, 300, 240)])
    assert events == []
    assert result.people == 1 and result.heads[0].matched
    assert result.heads[0].height_mm == pytest.approx(1700, abs=30)
    assert result.objects == []


def test_person_missed_by_camera_is_reported():
    depth = _empty()
    _add_person(depth, 200, 240)
    _add_person(depth, 450, 240)
    result, events = _run(_analyzer(), depth, tracks=[_head_track(1, 200, 240)])
    assert result.people == 2
    extra = [e for e in events if e.anomaly_type == "EXTRA_PERSON"]
    assert len(extra) == 1
    assert extra[0].details == {"depth_people": 2, "detected_people": 1}


@pytest.mark.parametrize("gap_mm,expect", [(320, True), (800, False)])
def test_depth_tailgating_by_real_distance(gap_mm, expect):
    depth = _empty()
    du = int(_px(gap_mm, 1700))
    u1, u2 = 320 - du // 2, 320 + du // 2
    _add_person(depth, u1, 240)
    _add_person(depth, u2, 240)
    result, events = _run(_analyzer(), depth, tracks=[_head_track(1, u1, 240), _head_track(2, u2, 240)])
    assert result.people == 2
    tail = [e for e in events if e.anomaly_type == "TAILGATING"]
    assert bool(tail) == expect
    if expect:
        assert tail[0].details["method"] == "depth"
        assert tail[0].details["separation_mm"] == pytest.approx(gap_mm, abs=60)


def test_roi_limits_the_search():
    depth = _empty()
    _add_box(depth, 560, 400, 400, 900)  # outside the ROI below
    roi = [np.array([[100, 50], [400, 50], [400, 300], [100, 300]])]
    result, events = _run(_analyzer(), depth, roi=roi)
    assert events == [] and result.objects == []


def test_inactive_without_background_or_on_size_mismatch():
    a = DepthAnalyzer()
    r = a.update(_empty(), _empty(), K, [])
    assert not r.active and "Calibrate Floor" in r.reason
    a.set_background(np.full((240, 320), CAM_H, np.float32))
    assert not a.update(_empty(), _empty(), K, []).active


def test_background_median_and_roundtrip(tmp_path):
    frames = [_empty() + n for n in (-5, 0, 5)]
    frames[1][10, 10] = 0  # dropout ignored
    bg = median_depth(frames)
    assert bg[10, 10] == pytest.approx(CAM_H, abs=6)
    path = tmp_path / "bg.npz"
    save_background(bg, str(path))
    assert load_background(str(path)) == pytest.approx(np.round(bg), abs=1)
    assert load_background(str(tmp_path / "none.npz")) is None


def test_pipeline_calibration_captures_background_and_flags_chair(replay_config):
    """End to end on the pipeline: calibrate the empty gate, then a chair raises OBJECT_IN_GATE."""
    import os

    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.source_kind = "camera"          # pretend live depth camera
    pipeline.sensor.intrinsics = K
    pipeline.depth_analyzer.object_alert_s = 0.0
    pipeline.depth_analyzer.confirm_frames = 1

    # calibrate on the empty gate -> floor + background saved
    pipeline.request_floor_calibration(frames=3)
    for _ in range(3):
        pipeline._step_calibration_job(_empty())
    job = pipeline.calibration_job
    assert job["state"] == "done", job.get("error")
    pipeline.apply_calibration(job["result"], job["background"])
    assert os.path.exists(pipeline.background_path)

    # chair appears inside the ROI (fixture ROI: 80..560 x 60..420)
    depth = _empty()
    _add_box(depth, 320, 260, 400, 900)
    events = pipeline._run_depth_analysis(depth, pipeline._height_map(depth), [])
    assert [e.anomaly_type for e in events] == ["OBJECT_IN_GATE"]
    assert pipeline.anomaly_detector.spatial_enabled is False   # real distances from depth
    assert pipeline.source_status()["depth"] == {"active": True, "people": 0, "objects": 1}

    pipeline.clear_calibration()
    assert not os.path.exists(pipeline.background_path)
    assert pipeline.depth_analyzer.background is None


def test_video_replay_has_no_depth_analysis(replay_config):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    assert pipeline._run_depth_analysis(_empty(), _empty(), []) == []
    assert pipeline.source_status()["depth"]["active"] is False


def test_describe_depth_alerts():
    from src.anomaly import AnomalyEvent, describe_anomaly

    obj = AnomalyEvent("OBJECT_IN_GATE", "gate_01", [], details={"height_mm": 900, "footprint_m2": 0.16})
    extra = AnomalyEvent("EXTRA_PERSON", "gate_01", [], details={"depth_people": 2, "detected_people": 1})
    tail = AnomalyEvent("TAILGATING", "gate_01", [], details={"separation_mm": 310, "method": "depth"})
    assert describe_anomaly(obj.to_dict()) == ("OBJECT IN GATE", "0.9 m tall object (0.16 m²) left in the gate at gate_01, not a person")
    assert describe_anomaly(extra.to_dict()) == ("EXTRA PERSON", "Depth sees 2 people at gate_01, camera detected 1")
    assert describe_anomaly(tail.to_dict()) == ("TAILGATING", "Two people only 310 mm apart at gate_01 (measured by depth)")


def test_head_marker_is_centred_on_the_head():
    depth = _empty()
    _add_person(depth, 180, 200)
    result, _ = _run(_analyzer(), depth, frames=1)
    h = result.heads[0]
    assert (h.u, h.v) == pytest.approx((180, 200), abs=6)


# --- head check: arms, hands and backpacks are not extra people -------------------------
# Scenes are built in real millimetres (X right, Y down, relative to the camera axis) and
# projected through K, so things higher up look bigger, as they do on the real camera.

_UU, _VV = np.meshgrid(np.arange(640, dtype=np.float32), np.arange(480, dtype=np.float32))


def _paint(depth, height_mm, inside):
    """Paint a surface at height_mm wherever inside(X_mm, Y_mm) holds (keeps the highest)."""
    z = CAM_H - height_mm
    m = inside((_UU - K.cx) * z / K.fx, (_VV - K.cy) * z / K.fy)
    depth[m] = np.minimum(depth[m], z)


def _real_person(depth, x, y, head_h=1700.0):
    """Oval shoulders 45 x 25 cm, 25 cm below a rounded head 19 cm wide."""
    _paint(depth, head_h - 250, lambda X, Y: ((X - x) / 225) ** 2 + ((Y - y) / 125) ** 2 <= 1)
    for dh in range(0, 96, 5):  # dome, layer by layer
        r = np.sqrt(95 ** 2 - (95 - dh) ** 2)
        _paint(depth, head_h - 95 + dh, lambda X, Y, r=r: np.hypot(X - x, Y - y) <= r)


def _uv(x, y, h):
    z = CAM_H - h
    return K.cx + x * K.fx / z, K.cy + y * K.fy / z


def _real_track(tid, x, y, head_h=1700.0):
    u, v = _uv(x, y, head_h)
    r = _px(110, head_h)
    return Track(tid, [u - r, v - r, u + r, v + r])


def _stretched_arm(depth, x, y):
    _paint(depth, 1420, lambda X, Y: (X > x + 150) & (X < x + 800) & (abs(Y - y) < 45))  # arm
    _paint(depth, 1430, lambda X, Y: np.hypot(X - (x + 760), Y - y) < 55)                 # hand


def _raised_hand(depth, x, y):
    for i in range(10):  # forearm rising from the shoulder to a fist beside the head
        t = i / 9
        cx_, h = x + 200 + 120 * t, 1450 + 430 * t
        _paint(depth, h, lambda X, Y, c=cx_: np.hypot(X - c, Y - y) < 45)


def _daypack(depth, x, y):
    """Big pack hanging below the shoulders."""
    _paint(depth, 1400, lambda X, Y: (abs(X - x) < 170) & (Y > y + 110) & (Y < y + 420))


def _hiking_pack(depth, x, y):
    """Trekking pack whose top stands above the shoulders."""
    _paint(depth, 1560, lambda X, Y: (abs(X - x) < 170) & (Y > y + 100) & (Y < y + 420))


SCENES = {"stretched arm": _stretched_arm, "raised hand": _raised_hand,
          "daypack": _daypack, "hiking pack": _hiking_pack}


@pytest.mark.parametrize("name", SCENES)
def test_arms_hands_and_backpacks_are_not_extra_people(name):
    depth = _empty()
    _real_person(depth, -200, 0)
    SCENES[name](depth, -200, 0)
    result, events = _run(_analyzer(), depth, tracks=[_real_track(1, -200, 0)])
    assert events == [], f"{name}: {[e.details for e in events]}"
    assert result.people == 1 and result.heads[0].matched
    assert result.heads[0].height_mm == pytest.approx(1700, abs=30)


@pytest.mark.parametrize("name", ["stretched arm", "raised hand"])
def test_without_the_head_check_arms_would_be(name):
    """Arms really produce a second height peak: the head check is what removes it. (A pack
    worn on the back merges with the body blob and never forms its own peak.)"""
    depth = _empty()
    _real_person(depth, -200, 0)
    SCENES[name](depth, -200, 0)
    result, events = _run(_analyzer(validate_heads=False), depth, tracks=[_real_track(1, -200, 0)])
    assert result.people >= 2
    assert "EXTRA_PERSON" in [e.anomaly_type for e in events]


def test_rejected_peaks_are_reported_with_a_reason():
    depth = _empty()
    _real_person(depth, -200, 0)
    _stretched_arm(depth, -200, 0)
    result, _ = _run(_analyzer(), depth, tracks=[_real_track(1, -200, 0)], frames=1)
    assert result.rejected and all(h.reason for h in result.rejected)


@pytest.mark.parametrize("gap", [460, 700])
def test_real_people_side_by_side_still_count(gap):
    """Short person next to a tall one, shoulders touching or not: both are people."""
    depth = _empty()
    _real_person(depth, -gap / 2, 0, head_h=1850)
    _real_person(depth, gap / 2, 0, head_h=1500)
    result, events = _run(_analyzer(), depth, tracks=[_real_track(1, -gap / 2, 0, 1850)])
    assert result.people == 2, [(h.height_mm, h.reason) for h in result.rejected]
    assert "EXTRA_PERSON" in [e.anomaly_type for e in events]


def test_two_people_one_behind_the_other_are_tailgating():
    depth = _empty()
    _real_person(depth, 0, -170)
    _real_person(depth, 0, 170)
    result, events = _run(_analyzer(), depth, tracks=[_real_track(1, 0, -170)])
    assert result.people == 2, [(h.height_mm, h.reason) for h in result.rejected]
    types = [e.anomaly_type for e in events]
    assert "EXTRA_PERSON" in types and "TAILGATING" in types


@pytest.mark.parametrize("name", [None, *SCENES])
def test_head_check_survives_sensor_noise(name):
    """Orbbec-like depth: ~1% noise at head range plus scattered dropouts (0 = no reading)."""
    rng = np.random.default_rng(7)
    base = _empty()
    _real_person(base, -200, 0)
    if name:
        SCENES[name](base, -200, 0)
    a, events = _analyzer(), []
    for i in range(10):
        depth = base + rng.normal(0, 0.01 * base.mean() / 2.5, base.shape).astype(np.float32)
        depth[rng.random(base.shape) < 0.02] = 0
        hm = np.where(depth > 0, np.clip(CAM_H - depth, 0, CAM_H), 0)
        result = a.update(depth, hm, K, [_real_track(1, -200, 0)], (), CAM_H, now=i * 0.2)
        events += result.events
        assert result.people == 1 and result.heads[0].matched, (name, i, result.rejected)
    assert events == []


@pytest.mark.parametrize("x,y", [(0, 0), (-500, 0), (480, -300), (0, 330), (-450, 300)])  # view: about ±630 x ±470 mm
def test_off_centre_people_pass_the_head_check(x, y):
    """Near the edge of the view the head appears shifted outward and hides the outer shoulder."""
    depth = _empty()
    _real_person(depth, x, y)
    result, events = _run(_analyzer(), depth, tracks=[_real_track(1, x, y)])
    assert result.people == 1, result.rejected
    u, v = _uv(x, y, 1700)
    assert (result.heads[0].u, result.heads[0].v) == pytest.approx((u, v), abs=12)
    assert events == []


def test_depth_view_marks_rejected_peaks(replay_config):
    from src.pipeline import Pipeline

    depth = _empty()
    _real_person(depth, -200, 0)
    _stretched_arm(depth, -200, 0)
    pipeline = Pipeline(replay_config)
    pipeline.depth_analyzer.set_background(_empty())
    pipeline.depth_result, _ = _run(pipeline.depth_analyzer, depth, frames=1)
    assert pipeline.depth_result.rejected
    img = np.zeros((480, 640, 3), np.uint8)
    pipeline._draw_depth_analysis(img)
    h = pipeline.depth_result.rejected[0]
    patch = img[int(h.v) - 8:int(h.v) + 9, int(h.u) - 8:int(h.u) + 9]
    assert (patch == 160).all(axis=2).any()   # grey cross drawn on the rejected peak
