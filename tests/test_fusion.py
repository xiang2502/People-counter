"""YOLOX + depth fusion before ByteTrack, on synthetic overhead depth scenes."""

import numpy as np
import pytest

from src.counter import Counter
from src.depth_analysis import DepthAnalyzer
from src.fusion import DetectionFuser
from src.tracker import ByteTracker
from src.yolox_detector import Detection
from tests.test_depth_analysis import CAM_H, K, _empty, _px, _real_person, _uv

TRACK_THRESH, LOW_THRESH = 0.45, 0.25


def _yolox(x, y, score=0.8, head_h=1700.0, size_mm=220):
    u, v = _uv(x, y, head_h)
    r = _px(size_mm / 2, head_h)
    return Detection(u - r, v - r, u + r, v + r, score)


class Scene:
    """Depth analyzer + fuser + tracker + counter, fed one synthetic frame at a time."""

    def __init__(self, fuse=True):
        self.analyzer = DepthAnalyzer({"confirm_frames": 3})
        self.analyzer.set_background(_empty())
        self.fuser = DetectionFuser({"enabled": fuse})
        self.tracker = ByteTracker(track_thresh=TRACK_THRESH, low_thresh=LOW_THRESH, track_buffer=10,
                                   match_thresh=0.7)
        zones = {"g": {"counting_line": {"start": [40, 240], "end": [600, 240], "direction_in": "top_to_bottom"},
                       "roi_zone": {"polygon": []}}}
        self.counter = Counter(zones)
        self.ids = set()

    def step(self, depth, yolox):
        hm = np.clip(CAM_H - depth, 0, CAM_H)
        dets = yolox
        if self.fuser.enabled:
            heads, _ = self.analyzer.detect_heads(depth, hm, K, (), CAM_H)
            dets = self.fuser.fuse(yolox, heads, K, CAM_H, TRACK_THRESH, LOW_THRESH,
                                   is_foreground=lambda box: self.analyzer.is_foreground(depth, box))
        tracks = self.tracker.update(dets)
        self.counter.update(tracks)
        self.ids |= {t.id for t in tracks}
        return dets, tracks


def test_head_seen_by_both_is_one_confident_box_on_the_depth_head():
    depth = _empty()
    _real_person(depth, 100, 50)
    dets, _ = Scene().step(depth, [_yolox(130, 70, score=0.5)])  # YOLOX box a bit off the head
    assert len(dets) == 1 and dets[0].source == "both" and dets[0].score >= 0.9
    u, v = _uv(100, 50, 1700)
    assert (dets[0].cx, dets[0].cy) == pytest.approx((u, v), abs=8)
    assert dets[0].height_mm == pytest.approx(1700, abs=30)


def test_one_yolox_box_around_two_people_becomes_two_tracks():
    depth = _empty()
    _real_person(depth, -160, 0)
    _real_person(depth, 160, 0)
    u1, _ = _uv(-160, 0, 1700)
    u2, _ = _uv(160, 0, 1700)
    big = Detection(u1 - 60, 180, u2 + 60, 300, 0.7)       # YOLOX merged both heads
    s = Scene()
    for _ in range(8):
        dets, tracks = s.step(depth, [big])
    assert sorted(d.source for d in dets) == ["both", "depth"]
    assert len(tracks) == 2


def test_depth_head_without_yolox_needs_a_few_frames_to_start_a_track():
    depth = _empty()
    _real_person(depth, 0, 0)
    s = Scene()
    first, tracks = s.step(depth, [])
    assert first[0].source == "depth" and first[0].score < TRACK_THRESH and tracks == []
    for _ in range(6):
        dets, tracks = s.step(depth, [])
    assert dets[0].score >= TRACK_THRESH and len(tracks) == 1


def test_yolox_box_on_the_empty_gate_is_dropped():
    """A false detection on the kiosk / a poster: depth sees only the empty gate there."""
    s = Scene()
    dets, tracks = s.step(_empty(), [_yolox(-300, -200, score=0.9)])
    assert dets == [] and s.fuser.stats.dropped == 1


def test_yolox_box_where_depth_has_no_reading_is_kept():
    """Dark hair often returns no depth: trust YOLOX there."""
    depth = _empty()
    u, v = _uv(0, 0, 1700)
    depth[int(v) - 60:int(v) + 60, int(u) - 60:int(u) + 60] = 0
    dets, _ = Scene().step(depth, [_yolox(0, 0, score=0.8)])
    assert len(dets) == 1 and dets[0].source == "yolox" and dets[0].score == pytest.approx(0.8)


def _flicker_walk(fuse):
    """Walking across the line while YOLOX only sees the head in 1 of 7 frames."""
    s = Scene(fuse)
    for i, y in enumerate(range(-420, 440, 30)):
        depth = _empty()
        _real_person(depth, 0, y)
        s.step(depth, [_yolox(0, y)] if i % 7 == 0 else [])
    return s


def test_yolox_flicker_keeps_one_id_and_the_crossing_counts():
    fused = _flicker_walk(True)
    assert len(fused.ids) == 1
    assert (fused.counter.total_in, fused.counter.total_out) == (1, 0)
    assert _flicker_walk(False).counter.total_in == 0   # YOLOX alone loses the person at the line


def _merged_pair_walk(fuse):
    """Two people side by side; YOLOX draws one box around both while they cross the line."""
    s = Scene(fuse)
    ys = list(range(-420, 440, 30))
    for i, y in enumerate(ys):
        depth = _empty()
        _real_person(depth, -170, y)
        _real_person(depth, 170, y + 30)
        u1, v1 = _uv(-170, y, 1700)
        u2, v2 = _uv(170, y + 30, 1700)
        merged = Detection(u1 - 60, v1 - 60, u2 + 60, v2 + 60, 0.7)
        s.step(depth, [merged] if 6 <= i <= len(ys) - 5 else [_yolox(-170, y), _yolox(170, y + 30)])
    return s


def test_two_people_in_one_yolox_box_keep_their_own_ids_and_both_count():
    fused = _merged_pair_walk(True)
    assert len(fused.ids) == 2 and fused.counter.total_in == 2
    alone = _merged_pair_walk(False)
    assert alone.counter.total_in < 2                   # YOLOX alone counts one of them


def test_pipeline_tracks_with_depth_on_the_camera_and_yolox_only_on_video(replay_config):
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    depth = _empty()
    _real_person(depth, 0, 0)
    hm = np.clip(CAM_H - depth, 0, CAM_H)
    yolox = [_yolox(0, 0)]

    out = pipeline._fuse_with_depth(depth, hm, list(yolox))       # video: no real depth
    assert pipeline.tracking_mode.startswith("YOLOX only") and out[0].source == "yolox"

    pipeline.source_kind = "camera"
    pipeline.sensor.intrinsics = K
    pipeline.config.sensor["floor_distance_mm"] = CAM_H
    pipeline._roi_polygons = []
    out = pipeline._fuse_with_depth(depth, hm, list(yolox))
    assert "Calibrate Floor" in pipeline.tracking_mode              # no empty-gate depth yet

    pipeline.depth_analyzer.set_background(_empty())
    out = pipeline._fuse_with_depth(depth, hm, list(yolox))
    assert pipeline.tracking_mode == "YOLOX + depth"
    assert [d.source for d in out] == ["both"]
    assert pipeline.source_status()["tracking"]["both"] == 1


def _edge_entry_walk(use_head_in_box):
    """Like the gate recording: entering at the edge of the depth view the head check finds no
    head yet (head cut off), so only YOLOX's whole-body box is there; a few frames later depth
    finds the head. The box must stay on the head at the head's height, or the height jump
    (shoulders ~1.3 m -> head 1.7 m) splits the ID right at the line."""
    s = Scene()
    for i, y in enumerate(range(-420, 440, 30)):
        depth = _empty()
        _real_person(depth, 0, y)
        u, v = _uv(0, y, 1700)
        body = Detection(u - 90, v - 60, u + 90, v + 160, 0.9)   # whole body, off the head
        body.height_mm = 1300.0                                   # median of the box: shoulders
        hm = np.clip(CAM_H - depth, 0, CAM_H)
        heads = [] if i < 12 else s.analyzer.detect_heads(depth, hm, K, (), CAM_H)[0]
        dets = s.fuser.fuse(
            [body], heads, K, CAM_H, TRACK_THRESH, LOW_THRESH,
            is_foreground=lambda box: s.analyzer.is_foreground(depth, box),
            head_in_box=(lambda box: s.analyzer.head_in_box(depth, hm, box)) if use_head_in_box else None)
        tracks = s.tracker.update(dets)
        s.counter.update(tracks)
        s.ids |= {t.id for t in tracks}
    return s


def test_yolox_only_box_sits_on_the_head_so_the_id_survives_when_depth_finds_it():
    fixed = _edge_entry_walk(True)
    assert len(fixed.ids) == 1 and fixed.counter.total_in == 1
    broken = _edge_entry_walk(False)
    assert len(broken.ids) > 1                  # what the recording showed: the ID splits at the line
    assert broken.counter.total_in == 1         # ... and the counter's hand-over still counts it


def test_head_in_box_finds_the_top_of_the_person():
    depth = _empty()
    _real_person(depth, 100, 0)
    a = DepthAnalyzer()
    a.set_background(_empty())
    hm = np.clip(CAM_H - depth, 0, CAM_H)
    u, v = _uv(100, 0, 1700)
    top = a.head_in_box(depth, hm, (u - 120, v - 80, u + 80, v + 200))
    assert top is not None
    assert (top[0], top[1]) == pytest.approx((u, v), abs=8) and top[2] == pytest.approx(1700, abs=30)
    assert a.head_in_box(_empty(), np.zeros_like(hm), (u - 50, v - 50, u + 50, v + 50)) is None


def test_duplicate_yolox_boxes_on_one_person_are_removed():
    """Real boxes from a gate recording (one person): body box 0.92, whole-lane ghost 0.14,
    leg at the image edge 0.77. NMS keeps all three (IoU < 0.45)."""
    from src.yolox_detector import suppress_contained
    body = Detection(6, 90, 317, 365, 0.93)
    ghost = Detection(21, 2, 628, 326, 0.10)
    leg = Detection(0, 290, 55, 371, 0.77)
    assert suppress_contained([ghost, leg, body]) == [body]


def test_two_people_side_by_side_keep_both_boxes():
    from src.yolox_detector import suppress_contained
    a = Detection(100, 100, 300, 360, 0.9)
    b = Detection(260, 110, 470, 370, 0.8)       # overlapping shoulders, not one inside the other
    assert len(suppress_contained([a, b])) == 2


def test_fusion_keeps_one_detection_per_head():
    depth = _empty()
    _real_person(depth, 0, 0)
    u, v = _uv(0, 0, 1700)
    head_box = Detection(u - 50, v - 50, u + 50, v + 50, 0.9)
    body_box = Detection(u - 150, v - 40, u + 150, v + 260, 0.6)   # not contained enough for NMS rules
    s = Scene()
    hm = np.clip(CAM_H - depth, 0, CAM_H)
    heads, _ = s.analyzer.detect_heads(depth, hm, K, (), CAM_H)
    out = s.fuser.fuse([head_box, body_box], heads, K, CAM_H, TRACK_THRESH, LOW_THRESH,
                       is_foreground=lambda box: s.analyzer.is_foreground(depth, box),
                       head_in_box=lambda box: s.analyzer.head_in_box(depth, hm, box))
    assert [d.source for d in out] == ["both"]
