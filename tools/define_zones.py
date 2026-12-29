#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive zone drawing tool for People Counter E-Gates.

Draw the counting line and the ROI polygon by hand on a live camera frame
(or a video / image) and save them to etc/zones.json. The saved zones are
loaded back the next time the tool opens, so you only adjust what changed.

Usage:
    python tools/define_zones.py                            # Frame from configured sensor
    python tools/define_zones.py --source video.mp4         # Frame from a video
    python tools/define_zones.py --image frame.png          # Frame from an image
    python tools/define_zones.py --gate-id gate_02          # Edit another gate
    python main.py --draw-zones                             # Draw, then start counting

Toolbar (bottom of the window, click a button):
    4-Point ROI      Click 4 corners; the ROI closes automatically
    Drag ROI         Press, drag and release to draw a rectangle ROI
    Clear ROI        Remove the ROI
    Draw Line        Click 2 points for the counting line
    Direction        Cycle the IN direction
    Save             Save to zones.json
    Quit             Close (click twice if there are unsaved changes)

Mouse (outside a drawing mode):
    Drag a point     Move an existing line/ROI corner
    Right click      Delete the nearest ROI corner

Keyboard shortcuts:
    4 = 4-Point ROI, G = Drag ROI, C = Clear ROI, L = Draw Line, D = Direction,
    U = undo last point, R = revert to saved, S = save, Q / ESC = quit
"""

import argparse
import os
import sys

import cv2
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.zone_editor import DIRECTIONS, ZoneEditor, load_gate, save_gate  # noqa: E402,F401


# =============================================================================
# OpenCV editor window
# =============================================================================

class ZoneDrawer(ZoneEditor):
    """ZoneEditor in an OpenCV window with a clickable toolbar under the frame."""

    BAR_H = 44
    BUTTONS = [
        ("roi_4pt", "4-Point ROI"),
        ("roi_drag", "Drag ROI"),
        ("clear_roi", "Clear ROI"),
        ("line", "Draw Line"),
        ("direction", "Direction"),
        ("save", "Save"),
        ("quit", "Quit"),
    ]
    KEYS = {ord("4"): "roi_4pt", ord("g"): "roi_drag", ord("c"): "clear_roi",
            ord("l"): "line", ord("d"): "direction", ord("u"): "undo",
            ord("r"): "revert", ord("s"): "save", ord("q"): "quit", 27: "quit"}

    def __init__(self, frame, output_path, gate_id="gate_01"):
        self.frame = frame.copy()
        super().__init__(output_path, gate_id, [frame.shape[1], frame.shape[0]])
        self._quit_armed = False
        self._done = False
        self._hover = None
        self._saved_any = False
        self.window_name = f"Define Zones [{gate_id}]"
        # Nothing saved yet: go straight into drawing an ROI
        if not self.polygon_points:
            self.mode = "ROI_4PT"

    def action(self, name):
        armed, self._quit_armed = self._quit_armed, False
        if name == "quit":
            if self.dirty and not armed:
                self._quit_armed = True
                self.message = "Unsaved changes! Click Quit again to discard, or Save."
            else:
                self._done = True
        else:
            super().action(name)
        if self.message:
            print(self.message)

    def save(self):
        zones = super().save()
        self._saved_any |= zones is not None
        return zones

    # Backwards-compatible name used by tests
    _save = save

    # --- main loop -------------------------------------------------------

    def run(self):
        """Run the editor. Returns True if zones were saved at least once."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.frame_size[0], self.frame_size[1] + self.BAR_H)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        if self.polygon_points or self.line_points:
            self.message = f"Loaded saved zones for {self.gate_id}"
        print(__doc__.split("Toolbar")[1])

        while not self._done:
            cv2.imshow(self.window_name, self._render())
            key = cv2.waitKey(30) & 0xFF
            if key in self.KEYS:
                self.action(self.KEYS[key])
            # Closing the window with its X button also quits
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyWindow(self.window_name)
        cv2.waitKey(1)
        return self._saved_any

    # --- mouse -----------------------------------------------------------

    def _button_rects(self):
        """[(name, label, x1, y1, x2, y2)] for the toolbar under the frame."""
        w, h = self.frame_size
        pad, n = 4, len(self.BUTTONS)
        bw = (w - pad * (n + 1)) / n
        return [
            (name, label, int(pad + i * (bw + pad)), h + pad, int(pad + i * (bw + pad) + bw), h + self.BAR_H - pad)
            for i, (name, label) in enumerate(self.BUTTONS)
        ]

    def _button_at(self, x, y):
        for name, _, x1, y1, x2, y2 in self._button_rects():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return name
        return None

    def _mouse_callback(self, event, x, y, flags, param):
        h = self.frame_size[1]
        busy = self._rect_start is not None or self._dragging is not None

        if y >= h and not busy:
            self._hover = self._button_at(x, y)
            if event == cv2.EVENT_LBUTTONDOWN and self._hover:
                self.action(self._hover)
            return
        self._hover = None

        if event == cv2.EVENT_LBUTTONDOWN:
            self.press(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            self.move(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.release(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.right_click(x, y)

    # --- rendering -------------------------------------------------------

    def _render(self):
        w, h = self.frame_size
        canvas = np.zeros((h + self.BAR_H, w, 3), dtype=np.uint8)
        canvas[:h] = self.frame
        img = canvas[:h]  # view: drawing on img draws on the canvas

        # ROI polygon (blue)
        if self.polygon_points:
            pts = np.array(self.polygon_points, dtype=np.int32)
            if len(pts) >= 3:
                overlay = img.copy()
                cv2.fillPoly(overlay, [pts], (255, 150, 0))
                cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
            cv2.polylines(img, [pts], len(pts) >= 3 and self.mode != "ROI_4PT", (255, 150, 0), 2)
            for p in self.polygon_points:
                cv2.circle(img, tuple(p), 6, (255, 150, 0), -1)
                cv2.circle(img, tuple(p), 6, (255, 255, 255), 1)
            cv2.putText(img, "ROI", (pts[0][0] + 6, pts[0][1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 150, 0), 1)

        # Rectangle being dragged
        if self.rect_preview:
            cv2.rectangle(img, tuple(self.rect_preview[0]), tuple(self.rect_preview[1]), (255, 150, 0), 2)

        # Counting line (green) with IN arrow
        for p in self.line_points:
            cv2.circle(img, tuple(p), 6, (0, 255, 0), -1)
        if len(self.line_points) == 2:
            p1, p2 = map(tuple, self.line_points)
            cv2.line(img, p1, p2, (0, 255, 0), 2)
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            dx, dy = {"top_to_bottom": (0, 30), "bottom_to_top": (0, -30),
                      "left_to_right": (30, 0), "right_to_left": (-30, 0)}[self.direction_in]
            cv2.arrowedLine(img, (mx, my), (mx + dx, my + dy), (0, 255, 0), 2, tipLength=0.3)
            cv2.putText(img, "IN", (mx + dx + 12, my + dy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Status line at the top of the frame
        status = self.status + "   |   " + ("UNSAVED" if self.dirty else "saved")
        if self.message:
            status += "   |   " + self.message
        cv2.rectangle(img, (0, 0), (w, 24), (0, 0, 0), -1)
        cv2.putText(img, status, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 200, 255) if self.dirty else (220, 220, 220), 1)

        # Toolbar
        canvas[h:] = (40, 40, 40)
        active = {"ROI_4PT": "roi_4pt", "ROI_DRAG": "roi_drag", "LINE": "line"}.get(self.mode)
        for name, label, x1, y1, x2, y2 in self._button_rects():
            if name == active:
                color = (180, 110, 0)
            elif name == "save" and self.dirty:
                color = (0, 140, 0)
            elif name == self._hover:
                color = (95, 95, 95)
            else:
                color = (70, 70, 70)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (150, 150, 150), 1)
            scale = 0.42
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            while tw > (x2 - x1 - 6) and scale > 0.25:
                scale -= 0.02
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(canvas, label, ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas


# =============================================================================
# Background frame
# =============================================================================

def grab_frame(config, source=None, image=None):
    """Get one BGR frame to draw on: image file, video file, or configured sensor."""
    if image:
        frame = cv2.imread(image)
        if frame is None:
            raise RuntimeError(f"Cannot load image: {image}")
        return frame

    from src.sensor import FemtoBoltSensor, FileSensor

    sensor_cfg = config.sensor
    if source or sensor_cfg.get("type") == "file":
        sensor = FileSensor(source or sensor_cfg.get("source", ""),
                            sensor_cfg.get("floor_distance_mm", 2800))
    else:
        sensor = FemtoBoltSensor(sensor_cfg)

    sensor.connect()
    frame = None
    try:
        for _ in range(60):  # let auto-exposure settle / wait for first frames
            _, color = sensor.get_frames()
            if color is not None:
                frame = color
    finally:
        sensor.disconnect()
    if frame is None:
        raise RuntimeError("Could not get a frame from the sensor")
    return frame


def draw_zones(config, source=None, image=None, gate_id="gate_01", output=None):
    """Open the editor on a fresh frame. Returns True if zones were saved."""
    from pathlib import Path

    output = output or config.counting.get("zones_file", "etc/zones.json")
    if not Path(output).is_absolute():
        output = str(Path(config.project_root) / output)

    frame = grab_frame(config, source=source, image=image)
    return ZoneDrawer(frame, output, gate_id).run()


def parse_args():
    parser = argparse.ArgumentParser(description="Draw counting line and ROI zones")
    parser.add_argument("--config", default="etc/config.json", help="Config file")
    parser.add_argument("--image", default=None, help="Draw on an image file")
    parser.add_argument("--source", default=None, help="Draw on a frame from a video file")
    parser.add_argument("--output", default=None, help="Zones JSON (default: counting.zones_file)")
    parser.add_argument("--gate-id", default="gate_01", help="Gate identifier")
    return parser.parse_args()


def main():
    args = parse_args()
    os.chdir(project_root)

    from src.config_loader import ConfigLoader

    config = ConfigLoader(args.config)
    try:
        draw_zones(config, source=args.source, image=args.image,
                   gate_id=args.gate_id, output=args.output)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
