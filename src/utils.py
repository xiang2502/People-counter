#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utilities for the People Counter E-Gates project.

Contains:
- Geometry helpers (point-in-polygon, line intersection)
- Frame annotation / drawing
- CSV + JSONL log writers
- Depth visualization helpers
"""

import csv
import json
import os
import time
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def restore_sudo_owner(*paths):
    """
    When running under sudo (needed for the Orbbec camera on macOS), hand files
    and directories we create back to the invoking user so later non-root runs,
    tests and git can still read and write them. No-op when not under sudo.
    """
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if os.geteuid() != 0 or not uid:
        return
    for path in paths:
        try:
            os.chown(path, int(uid), int(gid or -1))
        except OSError as e:
            logger.warning(f"Could not restore ownership of {path}: {e}")


# =============================================================================
# Drawing / Visualization
# =============================================================================

# Color palette (BGR)
COLOR_GREEN = (0, 220, 100)
COLOR_RED = (0, 0, 220)
COLOR_BLUE = (220, 150, 0)
COLOR_YELLOW = (0, 220, 220)
COLOR_CYAN = (220, 220, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_ORANGE = (0, 140, 255)
COLOR_MAGENTA = (220, 0, 220)


def draw_overlay(frame, tracks, counter_state, zones_config,
                 anomaly_events=None, fps=0.0):
    """
    Draw bounding boxes, track IDs, counting line, ROI zone, and counts on frame.

    Args:
        frame: np.ndarray (H, W, 3) BGR image to annotate (modified in-place)
        tracks: list[Track]
        counter_state: dict with total_in, total_out, occupancy
        zones_config: dict from etc/zones.json
        anomaly_events: list[AnomalyEvent] (optional)
        fps: float, current FPS

    Returns:
        np.ndarray: Annotated frame
    """
    if frame is None:
        return frame

    overlay = frame.copy()

    # Draw ROI zones and counting lines
    for gate_id, gate_cfg in zones_config.items():
        # Counting line
        line_cfg = gate_cfg.get("counting_line", {})
        start = tuple(line_cfg.get("start", [0, 0]))
        end = tuple(line_cfg.get("end", [640, 240]))
        cv2.line(overlay, start, end, COLOR_GREEN, 2)
        cv2.putText(overlay, f"Counting Line ({gate_id})",
                    (start[0], start[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GREEN, 1)

        # ROI zone polygon
        zone_cfg = gate_cfg.get("roi_zone", {})
        polygon = zone_cfg.get("polygon", [])
        if len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32)
            cv2.polylines(overlay, [pts], True, COLOR_BLUE, 2)
            # Semi-transparent fill
            zone_overlay = frame.copy()
            cv2.fillPoly(zone_overlay, [pts], COLOR_BLUE)
            cv2.addWeighted(zone_overlay, 0.15, overlay, 0.85, 0, overlay)

    # Draw tracked bounding boxes
    for track in tracks:
        head = getattr(track, "head_bbox", track.bbox)
        x1, y1, x2, y2 = [int(v) for v in head]
        coasting = getattr(track, "coasting", False)  # detection missed this frame; ID kept
        color = (150, 150, 150) if coasting else COLOR_CYAN

        # Draw head bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1 if coasting else 2)

        # Parallax correction: line from the head to the floor point used for counting
        dx, dy = getattr(track, "head_offset", (0.0, 0.0))
        if abs(dx) + abs(dy) >= 2:
            gx, gy = int(track.cx), int(track.cy)
            cv2.line(overlay, ((x1 + x2) // 2, (y1 + y2) // 2), (gx, gy), COLOR_YELLOW, 1, cv2.LINE_AA)
            cv2.drawMarker(overlay, (gx, gy), COLOR_YELLOW, cv2.MARKER_TILTED_CROSS, 10, 2)

        # Track ID label
        label = f"ID:{track.id}"
        if track.height_mm is not None:
            label += f" {track.height_mm:.0f}mm"
        cv2.putText(overlay, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw centroid
        cv2.circle(overlay, (int(track.cx), int(track.cy)), 4, color, -1)

        # Draw track trail (last 20 positions)
        if len(track.history) > 1:
            trail = track.history[-20:]
            for i in range(1, len(trail)):
                pt1 = (int(trail[i - 1][0]), int(trail[i - 1][1]))
                pt2 = (int(trail[i][0]), int(trail[i][1]))
                cv2.line(overlay, pt1, pt2, color, 1)

    # Draw counters HUD (top-left)
    hud_y = 30
    total_in = counter_state.get("total_in", 0)
    total_out = counter_state.get("total_out", 0)
    occupancy = counter_state.get("occupancy", 0)

    cv2.putText(overlay, f"IN:  {total_in}", (10, hud_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_GREEN, 2)
    cv2.putText(overlay, f"OUT: {total_out}", (10, hud_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_RED, 2)
    cv2.putText(overlay, f"OCC: {occupancy}", (10, hud_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_YELLOW, 2)
    cv2.putText(overlay, f"FPS: {fps:.1f}", (10, hud_y + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1)

    # Draw anomaly alerts (top-right, flashing)
    if anomaly_events:
        alert_x = frame.shape[1] - 250
        for i, event in enumerate(anomaly_events[-3:]):  # Show last 3
            color = COLOR_RED if event.severity == "CRITICAL" else COLOR_ORANGE
            text = f"! {event.anomaly_type}"
            cv2.putText(overlay, text, (alert_x, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return overlay


def colorize_depth(depth_frame, min_depth=500, max_depth=4000):
    """
    Convert depth frame to colorized visualization.

    Args:
        depth_frame: np.ndarray (H, W) uint16 depth in mm
        min_depth: Minimum depth for color mapping
        max_depth: Maximum depth for color mapping

    Returns:
        np.ndarray (H, W, 3) BGR colorized depth image
    """
    if depth_frame is None:
        return None

    # Normalize to 0-255
    depth_clipped = np.clip(depth_frame.astype(float), min_depth, max_depth)
    depth_norm = ((depth_clipped - min_depth) / (max_depth - min_depth) * 255).astype(np.uint8)

    # Apply colormap
    colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

    # Set invalid pixels (depth == 0) to black
    colored[depth_frame == 0] = [0, 0, 0]

    return colored


# =============================================================================
# Logging / IO
# =============================================================================

class CSVLogger:
    """Append-only CSV logger for count events."""

    def __init__(self, filepath, fieldnames=None):
        self.filepath = Path(filepath)
        self.fieldnames = fieldnames or [
            "timestamp", "gate", "event", "direction", "track_id",
            "height_mm", "total_in", "total_out", "occupancy"
        ]

        # Create directory and write header if new file
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self.filepath.exists():
            with open(self.filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()
            restore_sudo_owner(self.filepath.parent, self.filepath)

    def log(self, event):
        """
        Log a CountEvent to CSV.

        Args:
            event: CountEvent object
        """
        row = {
            "timestamp": datetime.now().isoformat(),
            "gate": event.gate_id,
            "event": event.event_type,
            "direction": event.direction or "",
            "track_id": event.track_id,
            "height_mm": event.height_mm or "",
            "total_in": event.total_in,
            "total_out": event.total_out,
            "occupancy": event.occupancy,
        }

        with open(self.filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


class JSONLLogger:
    """Append-only JSONL logger for structured events."""

    def __init__(self, log_dir="log/events"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        restore_sudo_owner(self.log_dir)

    def log(self, event_dict):
        """
        Log a dict as a single JSONL line to today's file.

        Args:
            event_dict: dict to serialize
        """
        today = datetime.now().strftime("%Y-%m-%d")
        filepath = self.log_dir / f"{today}.jsonl"

        event_dict["ts"] = datetime.now().isoformat()

        is_new = not filepath.exists()
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(json.dumps(event_dict, default=str) + "\n")
        if is_new:
            restore_sudo_owner(filepath)

    def log_count_event(self, event):
        """Log a CountEvent."""
        self.log({
            "event": event.event_type,
            "gate": event.gate_id,
            "dir": event.direction,
            "track_id": event.track_id,
            "height_mm": event.height_mm,
            "in": event.total_in,
            "out": event.total_out,
            "occ": event.occupancy,
        })

    def log_anomaly_event(self, event):
        """Log an AnomalyEvent."""
        self.log(event.to_dict())


def setup_logging(config):
    """
    Configure Python logging based on config.

    Args:
        config: DotDict with logging section from config.json
    """
    log_dir = Path(config.get("dir", "log"))
    log_dir.mkdir(parents=True, exist_ok=True)
    level = config.get("level", "INFO")

    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "app.log", encoding="utf-8"),
        ],
    )

    restore_sudo_owner(log_dir, log_dir / "app.log")
    logger.info(f"Logging initialized: level={level}, dir={log_dir}")
