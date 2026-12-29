#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hand-drawn gate zones (ROI polygon + counting line): persistence and editing logic.

UI-agnostic: both the OpenCV editor (tools/define_zones.py) and the
CustomTkinter GUI (src/gui.py) drive a ZoneEditor with mouse events in
camera-frame pixel coordinates and draw its state themselves.
"""

import json
import os
import tempfile

from src.utils import restore_sudo_owner

DIRECTIONS = ["top_to_bottom", "bottom_to_top", "left_to_right", "right_to_left"]
GRAB_RADIUS = 12  # px: how close a click must be to grab an existing point


# =============================================================================
# zones.json persistence
# =============================================================================

def load_gate(path, gate_id, frame_size=None):
    """
    Load one gate's zones from a zones.json file.

    If the file stores the frame size the zones were drawn on and it differs
    from frame_size, points are rescaled to the new frame.

    Returns:
        dict with keys line (list of [x, y]), direction_in, polygon, max_occupancy.
        Empty line/polygon if the file or gate does not exist.
    """
    gate = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            gate = (json.load(f) or {}).get(gate_id, {})

    line_cfg = gate.get("counting_line", {})
    zone_cfg = gate.get("roi_zone", {})
    line = [line_cfg["start"], line_cfg["end"]] if "start" in line_cfg and "end" in line_cfg else []
    polygon = [list(p) for p in zone_cfg.get("polygon", [])]

    saved_size = gate.get("frame_size")
    if frame_size and saved_size and list(saved_size) != list(frame_size):
        sx = frame_size[0] / saved_size[0]
        sy = frame_size[1] / saved_size[1]
        line = [[round(x * sx), round(y * sy)] for x, y in line]
        polygon = [[round(x * sx), round(y * sy)] for x, y in polygon]

    return {
        "line": [list(p) for p in line],
        "direction_in": line_cfg.get("direction_in", "top_to_bottom"),
        "polygon": polygon,
        "max_occupancy": zone_cfg.get("max_occupancy", 2),
    }


def save_gate(path, gate_id, line, direction_in, polygon, frame_size, max_occupancy=2):
    """
    Save one gate into zones.json, keeping every other gate in the file.

    Written atomically (temp file + rename) so a crash never leaves a
    half-written zones.json behind.

    Returns:
        dict: the full zones config as written.
    """
    if len(line) != 2:
        raise ValueError("Counting line needs exactly 2 points")
    if polygon and len(polygon) < 3:
        raise ValueError("ROI polygon needs at least 3 points")

    zones = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            zones = json.load(f) or {}

    zones[gate_id] = {
        "frame_size": [int(frame_size[0]), int(frame_size[1])],
        "counting_line": {
            "start": [int(v) for v in line[0]],
            "end": [int(v) for v in line[1]],
            "direction_in": direction_in,
        },
        "roi_zone": {
            "polygon": [[int(x), int(y)] for x, y in polygon],
            "description": "Gate lane ROI, drawn by hand. "
                           "Detections outside are ignored when counting.roi_filter is true.",
            "max_occupancy": max_occupancy,
        },
    }

    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".json.tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(zones, f, indent=2)
        f.write("\n")
    os.chmod(tmp, 0o644)  # mkstemp creates 0600; zones.json must stay readable
    os.replace(tmp, path)
    restore_sudo_owner(path)
    return zones


# =============================================================================
# Editing state machine
# =============================================================================

class ZoneEditor:
    """
    Editing logic for one gate's ROI polygon and counting line.

    Modes:
        EDIT      drag existing points; right-click deletes an ROI corner
        ROI_4PT   next 4 clicks become the ROI corners
        ROI_DRAG  press-drag-release draws a rectangle ROI
        LINE      next 2 clicks become the counting line

    All coordinates are camera-frame pixels.
    """

    MODE_LABELS = {
        "EDIT": "Edit: drag points to adjust",
        "ROI_4PT": "4-Point ROI: click corner {n}/4",
        "ROI_DRAG": "Drag ROI: press, drag and release",
        "LINE": "Draw Line: click point {n}/2",
    }

    def __init__(self, output_path, gate_id, frame_size):
        self.output_path = output_path
        self.gate_id = gate_id
        self.frame_size = [int(frame_size[0]), int(frame_size[1])]  # [w, h]

        self._dragging = None     # ("line"|"polygon", index) while moving a point
        self._rect_start = None   # [x, y] while dragging a rectangle ROI
        self._rect_end = None
        self.message = ""
        self.revert()

    # --- state -----------------------------------------------------------

    def revert(self):
        """Reload the last saved zones from disk."""
        saved = load_gate(self.output_path, self.gate_id, self.frame_size)
        self.line_points = saved["line"]
        self.polygon_points = saved["polygon"]
        self.direction_in = saved["direction_in"]
        self.max_occupancy = saved["max_occupancy"]
        self._saved_state = self._state()
        self._rect_start = self._rect_end = None
        self.mode = "EDIT"

    def _state(self):
        return (json.dumps(self.line_points), json.dumps(self.polygon_points), self.direction_in)

    @property
    def dirty(self):
        return self._state() != self._saved_state

    @property
    def status(self):
        """One-line description of the current mode for a status bar."""
        n = len(self.polygon_points if self.mode.startswith("ROI") else self.line_points) + 1
        return self.MODE_LABELS[self.mode].format(n=n)

    @property
    def rect_preview(self):
        """(start, end) of the rectangle being dragged, or None."""
        if self._rect_start and self._rect_end:
            return self._rect_start, self._rect_end
        return None

    # --- actions ---------------------------------------------------------

    def action(self, name):
        """Apply a toolbar action. Returns True if it was handled."""
        self.message = ""
        if name == "roi_4pt":
            self.mode, self.polygon_points = "ROI_4PT", []
        elif name == "roi_drag":
            self.mode, self.polygon_points = "ROI_DRAG", []
            self._rect_start = self._rect_end = None
        elif name == "clear_roi":
            self.mode, self.polygon_points = "EDIT", []
            self.message = "ROI cleared"
        elif name == "line":
            self.mode, self.line_points = "LINE", []
        elif name == "direction":
            self.direction_in = DIRECTIONS[(DIRECTIONS.index(self.direction_in) + 1) % len(DIRECTIONS)]
            self.message = f"IN direction: {self.direction_in}"
        elif name == "undo":
            pts = self.line_points if self.mode == "LINE" else self.polygon_points
            if pts:
                pts.pop()
        elif name == "revert":
            self.revert()
            self.message = "Reverted to saved zones"
        elif name == "save":
            self.save()
        else:
            return False
        return True

    def save(self):
        """Write to zones.json. Returns the full zones dict, or None if invalid."""
        try:
            zones = save_gate(self.output_path, self.gate_id, self.line_points, self.direction_in,
                              self.polygon_points, self.frame_size, self.max_occupancy)
        except ValueError as e:
            self.message = f"Not saved: {e}"
            return None
        self._saved_state = self._state()
        self.mode = "EDIT"
        self.message = f"Saved to {os.path.basename(self.output_path)}"
        return zones

    # --- mouse (frame coordinates) ---------------------------------------

    def _clamp(self, x, y):
        w, h = self.frame_size
        return int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))

    def nearest(self, x, y, radius=GRAB_RADIUS):
        """Closest existing point within radius as (kind, index), or None."""
        best, best_d = None, radius ** 2
        for kind, pts in (("line", self.line_points), ("polygon", self.polygon_points)):
            for i, (px, py) in enumerate(pts):
                d = (px - x) ** 2 + (py - y) ** 2
                if d <= best_d:
                    best, best_d = (kind, i), d
        return best

    def press(self, x, y, radius=GRAB_RADIUS):
        x, y = self._clamp(x, y)
        if self.mode == "ROI_DRAG":
            self._rect_start = self._rect_end = [x, y]
        elif self.mode == "ROI_4PT":
            self.polygon_points.append([x, y])
            if len(self.polygon_points) == 4:
                self.mode = "EDIT"
                self.message = "ROI drawn - drag corners to adjust, then Save"
        elif self.mode == "LINE":
            self.line_points.append([x, y])
            if len(self.line_points) == 2:
                self.mode = "EDIT"
                self.message = "Counting line drawn"
        else:
            self._dragging = self.nearest(x, y, radius)

    def move(self, x, y):
        x, y = self._clamp(x, y)
        if self.mode == "ROI_DRAG" and self._rect_start:
            self._rect_end = [x, y]
        elif self._dragging:
            kind, i = self._dragging
            (self.line_points if kind == "line" else self.polygon_points)[i] = [x, y]

    def release(self, x, y):
        x, y = self._clamp(x, y)
        self._dragging = None
        if self.mode != "ROI_DRAG" or not self._rect_start:
            return
        (x1, y1), (x2, y2) = self._rect_start, [x, y]
        self._rect_start = self._rect_end = None
        if abs(x2 - x1) < 10 or abs(y2 - y1) < 10:
            self.message = "ROI too small, drag a bigger rectangle"
            return
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        self.polygon_points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        self.mode = "EDIT"
        self.message = "ROI drawn - drag corners to adjust, then Save"

    def right_click(self, x, y, radius=GRAB_RADIUS):
        if self.mode != "EDIT":
            return
        x, y = self._clamp(x, y)
        hit = self.nearest(x, y, radius)
        if hit and hit[0] == "polygon":
            self.polygon_points.pop(hit[1])
