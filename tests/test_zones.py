"""Hand-drawn zones: persistence in zones.json, the editor's mouse logic, and ROI filtering."""

import json

import cv2
import numpy as np
import pytest

from tools.define_zones import ZoneDrawer, load_gate, save_gate

LINE = [[100, 240], [540, 240]]
POLY = [[80, 60], [560, 60], [560, 420], [80, 420]]


def test_save_then_load_roundtrip(tmp_path):
    path = tmp_path / "zones.json"
    save_gate(str(path), "gate_01", LINE, "bottom_to_top", POLY, [640, 480], max_occupancy=3)

    gate = load_gate(str(path), "gate_01", [640, 480])
    assert gate["line"] == LINE
    assert gate["polygon"] == POLY
    assert gate["direction_in"] == "bottom_to_top"
    assert gate["max_occupancy"] == 3


def test_saved_file_is_readable_by_counter(tmp_path):
    from src.counter import Counter

    path = tmp_path / "zones.json"
    save_gate(str(path), "gate_01", LINE, "top_to_bottom", POLY, [640, 480])
    counter = Counter(json.loads(path.read_text()))
    assert len(counter.gates["gate_01"]["polygon"]) == 4


def test_save_keeps_other_gates(tmp_path):
    path = tmp_path / "zones.json"
    save_gate(str(path), "gate_01", LINE, "top_to_bottom", POLY, [640, 480])
    save_gate(str(path), "gate_02", LINE, "left_to_right", POLY[:3], [640, 480])
    save_gate(str(path), "gate_01", LINE, "right_to_left", POLY, [640, 480])

    zones = json.loads(path.read_text())
    assert set(zones) == {"gate_01", "gate_02"}
    assert zones["gate_01"]["counting_line"]["direction_in"] == "right_to_left"
    assert zones["gate_02"]["counting_line"]["direction_in"] == "left_to_right"


def test_load_rescales_to_new_frame_size(tmp_path):
    path = tmp_path / "zones.json"
    save_gate(str(path), "gate_01", LINE, "top_to_bottom", POLY, [640, 480])
    gate = load_gate(str(path), "gate_01", [1280, 960])
    assert gate["line"] == [[200, 480], [1080, 480]]
    assert gate["polygon"][2] == [1120, 840]


def test_load_missing_file_or_gate_is_empty(tmp_path):
    gate = load_gate(str(tmp_path / "nope.json"), "gate_01")
    assert gate["line"] == [] and gate["polygon"] == []


@pytest.mark.parametrize("line,poly", [([[0, 0]], POLY), (LINE, [[0, 0], [1, 1]])])
def test_save_rejects_incomplete_shapes(tmp_path, line, poly):
    with pytest.raises(ValueError):
        save_gate(str(tmp_path / "z.json"), "gate_01", line, "top_to_bottom", poly, [640, 480])


# --- editor --------------------------------------------------------------

def _drawer(tmp_path, saved=True):
    path = tmp_path / "zones.json"
    if saved:
        save_gate(str(path), "gate_01", LINE, "top_to_bottom", POLY, [640, 480])
    return ZoneDrawer(np.zeros((480, 640, 3), np.uint8), str(path))


def test_editor_remembers_saved_zones(tmp_path):
    d = _drawer(tmp_path)
    assert d.line_points == LINE
    assert d.polygon_points == POLY
    assert not d.dirty


def _click(d, x, y):
    d._mouse_callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    d._mouse_callback(cv2.EVENT_LBUTTONUP, x, y, 0, None)


def _click_button(d, name):
    rect = next(r for r in d._button_rects() if r[0] == name)
    _click(d, (rect[2] + rect[4]) // 2, (rect[3] + rect[5]) // 2)


def test_editor_opens_in_edit_mode_when_roi_saved(tmp_path):
    d = _drawer(tmp_path)
    assert d.mode == "EDIT"
    _click(d, 300, 300)  # plain click in EDIT mode must not add points
    assert d.polygon_points == POLY


def test_editor_starts_drawing_when_nothing_saved(tmp_path):
    assert _drawer(tmp_path, saved=False).mode == "ROI_4PT"


def test_four_point_roi_closes_after_four_clicks_and_saves(tmp_path):
    d = _drawer(tmp_path)
    _click_button(d, "roi_4pt")
    assert d.mode == "ROI_4PT" and d.polygon_points == []
    corners = [(200, 100), (400, 100), (400, 300), (200, 300)]
    for x, y in corners:
        _click(d, x, y)
    assert d.mode == "EDIT"
    assert d.polygon_points == [list(c) for c in corners]
    _click(d, 50, 50)  # fifth click must not add a corner
    assert len(d.polygon_points) == 4

    assert d.dirty
    _click_button(d, "save")
    assert not d.dirty
    reopened = ZoneDrawer(np.zeros((480, 640, 3), np.uint8), d.output_path)
    assert reopened.polygon_points == [list(c) for c in corners]


def test_drag_roi_makes_rectangle(tmp_path):
    d = _drawer(tmp_path)
    _click_button(d, "roi_drag")
    d._mouse_callback(cv2.EVENT_LBUTTONDOWN, 400, 350, 0, None)
    d._mouse_callback(cv2.EVENT_MOUSEMOVE, 300, 250, 0, None)
    d._mouse_callback(cv2.EVENT_MOUSEMOVE, 150, 120, 0, None)
    d._mouse_callback(cv2.EVENT_LBUTTONUP, 150, 120, 0, None)
    assert d.mode == "EDIT"
    assert d.polygon_points == [[150, 120], [400, 120], [400, 350], [150, 350]]


def test_drag_roi_ignores_tiny_drag(tmp_path):
    d = _drawer(tmp_path)
    _click_button(d, "roi_drag")
    _click(d, 200, 200)
    assert d.polygon_points == [] and d.mode == "ROI_DRAG"


def test_clear_roi_button(tmp_path):
    d = _drawer(tmp_path)
    _click_button(d, "clear_roi")
    assert d.polygon_points == []
    assert d.line_points == LINE  # the counting line is kept


def test_draw_line_button(tmp_path):
    d = _drawer(tmp_path)
    _click_button(d, "line")
    _click(d, 10, 200)
    _click(d, 600, 210)
    assert d.line_points == [[10, 200], [600, 210]]
    assert d.mode == "EDIT"


def test_quit_needs_confirmation_when_unsaved(tmp_path):
    d = _drawer(tmp_path)
    _click_button(d, "clear_roi")
    _click_button(d, "quit")
    assert not d._done
    _click_button(d, "quit")
    assert d._done


def test_editor_drag_moves_point(tmp_path):
    d = _drawer(tmp_path)
    d._mouse_callback(cv2.EVENT_LBUTTONDOWN, 82, 62, 0, None)   # grab POLY[0]
    d._mouse_callback(cv2.EVENT_MOUSEMOVE, 120, 90, 0, None)
    d._mouse_callback(cv2.EVENT_LBUTTONUP, 120, 90, 0, None)
    assert d.polygon_points[0] == [120, 90]
    assert len(d.polygon_points) == 4


def test_editor_right_click_removes_point(tmp_path):
    d = _drawer(tmp_path)
    d._mouse_callback(cv2.EVENT_RBUTTONDOWN, 560, 420, 0, None)
    assert [560, 420] not in d.polygon_points
    assert len(d.polygon_points) == 3


def test_editor_clicks_clamped_to_frame(tmp_path):
    d = _drawer(tmp_path, saved=False)
    d._mouse_callback(cv2.EVENT_LBUTTONDOWN, 900, 10, 0, None)
    assert d.polygon_points == [[639, 10]]


def test_editor_render_includes_toolbar(tmp_path):
    d = _drawer(tmp_path)
    img = d._render()
    assert img.shape == (480 + d.BAR_H, 640, 3)
    for mode in ("ROI_4PT", "ROI_DRAG", "LINE", "EDIT"):
        d.mode = mode
        d._render()


# --- pipeline ROI filter ---------------------------------------------------

def test_pipeline_drops_detections_outside_roi(replay_config, tmp_path, monkeypatch):
    from src.pipeline import Pipeline
    from src.yolox_detector import Detection

    zones = tmp_path / "zones_roi.json"
    save_gate(str(zones), "gate_01", LINE, "top_to_bottom",
              [[100, 100], [300, 100], [300, 300], [100, 300]], [640, 480])
    replay_config.counting["zones_file"] = str(zones)
    replay_config.counting["roi_filter"] = True

    pipeline = Pipeline(replay_config)
    inside, outside = Detection(180, 180, 220, 220, 0.9), Detection(480, 380, 520, 420, 0.9)
    monkeypatch.setattr(pipeline.detector, "detect", lambda *a, **k: [inside, outside])

    seen = []
    real_update = pipeline.tracker.update
    monkeypatch.setattr(pipeline.tracker, "update", lambda dets: seen.append(dets) or real_update(dets))

    pipeline.sensor.connect()
    try:
        pipeline._process_frame(show_window=False)
    finally:
        pipeline.sensor.disconnect()
    assert seen[0] == [inside]


def test_pipeline_update_zones_live_keeps_counts(replay_config, tmp_path):
    """GUI 'Save' hands zones to the running pipeline; counts must survive."""
    from src.pipeline import Pipeline

    pipeline = Pipeline(replay_config)
    pipeline.counter.total_in, pipeline.counter.total_out = 7, 3

    new_poly = [[10, 10], [200, 10], [200, 200]]
    zones = save_gate(str(tmp_path / "z.json"), "gate_01", LINE, "left_to_right", new_poly, [640, 480])
    pipeline.update_zones(zones)
    assert pipeline._roi_polygons[0].tolist() != new_poly  # not applied until next frame

    pipeline.sensor.connect()
    try:
        pipeline._process_frame(show_window=False)
    finally:
        pipeline.sensor.disconnect()

    assert pipeline._roi_polygons[0].tolist() == new_poly
    assert pipeline.counter.gates["gate_01"]["direction_in"] == "left_to_right"
    assert (pipeline.counter.total_in, pipeline.counter.total_out) == (7, 3)
    assert pipeline.frame_size == (640, 480)


def test_saved_zones_file_is_world_readable(tmp_path):
    """mkstemp makes 0600 files; zones.json must stay readable by other users (sudo runs)."""
    import os
    import stat

    path = tmp_path / "zones.json"
    save_gate(str(path), "gate_01", LINE, "top_to_bottom", POLY, [640, 480])
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o644


def test_restore_sudo_owner_hands_files_back(tmp_path, monkeypatch):
    import os

    from src import utils

    calls = []
    monkeypatch.setattr(os, "chown", lambda p, u, g: calls.append((str(p), u, g)))
    monkeypatch.setenv("SUDO_UID", "501")
    monkeypatch.setenv("SUDO_GID", "20")

    monkeypatch.setattr(os, "geteuid", lambda: 1000)  # not root: no-op
    utils.restore_sudo_owner(tmp_path)
    assert calls == []

    monkeypatch.setattr(os, "geteuid", lambda: 0)     # root via sudo: chown back
    utils.restore_sudo_owner(tmp_path)
    assert calls == [(str(tmp_path), 501, 20)]
