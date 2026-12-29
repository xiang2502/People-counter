#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bidirectional line counter + zone occupancy counter.

Detects when a tracked person moves from one side of the counting line to the
other (IN or OUT) and counts how many tracked people are inside the ROI zone.

The counting line and ROI zone are defined in etc/zones.json.

Architecture:
    Tracks (from ByteTrack) → Side of the line (with dead band) → IN/OUT count
                            → Point-in-polygon test   → Zone occupancy

Usage:
    counter = Counter(zones_config)
    events = counter.update(tracks)
    print(counter.total_in, counter.total_out, counter.occupancy)
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class CountEvent:
    """A single counting event (line crossing or occupancy change)."""

    def __init__(self, event_type, gate_id, track_id, direction=None,
                 height_mm=None, total_in=0, total_out=0, occupancy=0):
        self.event_type = event_type  # "LINE_CROSSING" | "OCCUPANCY_CHANGE"
        self.gate_id = gate_id
        self.track_id = track_id
        self.direction = direction    # "IN" | "OUT" | None
        self.height_mm = height_mm
        self.total_in = total_in
        self.total_out = total_out
        self.occupancy = occupancy

    def __repr__(self):
        return (
            f"CountEvent({self.event_type}, gate={self.gate_id}, "
            f"track={self.track_id}, dir={self.direction}, "
            f"in={self.total_in}, out={self.total_out}, occ={self.occupancy})"
        )


class Counter:
    """
    Bidirectional people counter with zone occupancy.

    IN / OUT is decided by which side of the counting line a track stands on, not by a
    single frame's movement:
      - each track has a settled side; positions within dead_band_px of the line
        (a person standing on it, box jitter) never change it
      - the side only changes after settle_frames frames in a row on the other side
      - every change of side is one count (IN when the new side is the IN side), so the
        same ID can go IN and later OUT; a track needs cooldown_frames between counts
      - coasting tracks (predicted positions) never count
      - hand-over: when a track is lost at the line and a new track appears on the other
        side close by within handover_frames, the new one takes over and the crossing counts
        (the tracker lost the ID right at the line, e.g. a fast step or a detection gap)

    Also watches how people move: if most tracks walk along the line instead of across
    it, line_warning explains that the line should be redrawn.
    """

    DIRECTIONS = {"top_to_bottom": (0, 1), "bottom_to_top": (0, -1),
                  "left_to_right": (1, 0), "right_to_left": (-1, 0)}

    def __init__(self, zones_config, dead_band_px=20.0, settle_frames=2, cooldown_frames=10,
                 forget_frames=60, handover_frames=15, handover_px=150.0, count_point="head"):
        """
        Args:
            zones_config: dict loaded from etc/zones.json
                {
                    "gate_01": {
                        "counting_line": {"start": [x,y], "end": [x,y], "direction_in": "top_to_bottom"},
                        "roi_zone": {"polygon": [[x,y],...], "max_occupancy": 2}
                    }
                }
        """
        self.gates = {}
        self.total_in = 0
        self.total_out = 0
        self.occupancy = 0
        self.dead_band_px = float(dead_band_px)
        self.settle_frames = int(settle_frames)
        self.cooldown_frames = int(cooldown_frames)
        self.forget_frames = int(forget_frames)
        self.handover_frames = int(handover_frames)
        self.handover_px = float(handover_px)
        # "head": where the head appears (what you see when drawing the line; covers the whole
        # image). "floor": the floor point below it (parallax-free, but with a low camera it only
        # moves through a narrow strip in the middle of the image)
        self.count_point = count_point
        self.line_warning = None
        self._frame = 0
        self._state = {}      # (gate_id, track_id) -> side state
        self._motions = []    # (gate_id, angle to the line in degrees, stopped short) of finished tracks

        # Parse gate definitions
        for gate_id, gate_cfg in zones_config.items():
            line_cfg = gate_cfg.get("counting_line", {})
            zone_cfg = gate_cfg.get("roi_zone", {})
            start = np.array(line_cfg.get("start", [0, 0]), dtype=float)
            end = np.array(line_cfg.get("end", [640, 240]), dtype=float)
            direction_in = line_cfg.get("direction_in", "top_to_bottom")
            along = end - start
            length = float(np.hypot(*along)) or 1.0
            move = np.array(self.DIRECTIONS.get(direction_in, (0, 1)), dtype=float)
            in_side = np.sign(along[0] * move[1] - along[1] * move[0])
            if in_side == 0:
                logger.warning(f"[{gate_id}] direction_in '{direction_in}' runs along the counting line: "
                               f"nobody can cross it. Redraw the line across the lane.")
                in_side = 1.0
            self.gates[gate_id] = {
                "line_start": start,
                "line_end": end,
                "along": along / length,
                "length": length,
                "in_side": in_side,
                "direction_in": direction_in,
                "polygon": np.array(zone_cfg.get("polygon", []), dtype=float),
                "max_occupancy": zone_cfg.get("max_occupancy", 2),
            }

        logger.info(f"Counter initialized with {len(self.gates)} gate(s).")

    def _point(self, track):
        if self.count_point == "head" and hasattr(track, "head_bbox"):
            x1, y1, x2, y2 = track.head_bbox
            return (x1 + x2) / 2, (y1 + y2) / 2
        return track.cx, track.cy

    def _signed_distance(self, gate, x, y):
        """Pixels from the line (+ / - = side), or None beyond the ends of the line."""
        rel = np.array([x, y], dtype=float) - gate["line_start"]
        t = float(rel @ gate["along"])
        if t < -self.dead_band_px or t > gate["length"] + self.dead_band_px:
            return None
        return float(gate["along"][0] * rel[1] - gate["along"][1] * rel[0])

    def update(self, tracks):
        """
        Process tracks and detect line crossings + update occupancy.

        Args:
            tracks: list[Track] from ByteTracker.update()

        Returns:
            list[CountEvent]: Events generated this frame.
        """
        self._frame += 1
        events = []

        for gate_id, gate in self.gates.items():
            for track in tracks:
                if getattr(track, "coasting", False):
                    continue
                key = (gate_id, track.id)
                st = self._state.get(key)
                if st is None:
                    st = self._state[key] = {"side": 0, "cand": 0, "n": 0, "last_count": -10 ** 9,
                                             "start": self._point(track), "end": self._point(track),
                                             "seen": self._frame}
                x, y = self._point(track)
                st["seen"] = self._frame
                st["end"] = (x, y)

                dist = self._signed_distance(gate, x, y)
                if dist is None or abs(dist) <= self.dead_band_px:
                    continue  # past the ends of the line, or on it: side unchanged
                side = 1.0 if dist > 0 else -1.0
                if side == st["side"]:
                    st["cand"], st["n"] = 0, 0
                    continue
                if side != st["cand"]:
                    st["cand"], st["n"] = side, 0
                st["n"] += 1
                if st["n"] < self.settle_frames:
                    continue
                if st["side"] != 0 and self._frame - st["last_count"] < self.cooldown_frames:
                    continue
                previous, st["side"], st["cand"], st["n"] = st["side"], side, 0, 0
                if previous == 0:
                    # First settled side: where the track started, unless it takes over a track
                    # lost on the other side of the line just before (the same person)
                    lost = self._handover_from(gate_id, key, side, x, y)
                    if lost is None:
                        continue
                    lost["handed_over"] = True
                st["last_count"] = self._frame
                direction = "IN" if side == gate["in_side"] else "OUT"
                if direction == "IN":
                    self.total_in += 1
                else:
                    self.total_out += 1
                events.append(CountEvent(
                    event_type="LINE_CROSSING",
                    gate_id=gate_id,
                    track_id=track.id,
                    direction=direction,
                    height_mm=track.height_mm,
                    total_in=self.total_in,
                    total_out=self.total_out,
                    occupancy=self.occupancy,
                ))
                logger.info(f"[{gate_id}] Track {track.id} crossed {direction} | IN={self.total_in} OUT={self.total_out}")

            # --- Zone occupancy ---
            polygon = gate["polygon"]
            if len(polygon) >= 3:
                occ_count = 0
                for track in tracks:
                    if self._point_in_polygon(track.cx, track.cy, polygon):
                        occ_count += 1

                if occ_count != self.occupancy:
                    self.occupancy = occ_count
                    events.append(CountEvent(
                        event_type="OCCUPANCY_CHANGE",
                        gate_id=gate_id,
                        track_id=-1,
                        total_in=self.total_in,
                        total_out=self.total_out,
                        occupancy=self.occupancy,
                    ))

        self._forget_old_tracks()
        return events

    def _handover_from(self, gate_id, key, side, x, y):
        """A track of this gate lost recently on the other side of the line, close to (x, y)."""
        best, best_d = None, self.handover_px
        for other, st in self._state.items():
            if other == key or other[0] != gate_id or st.get("handed_over") or st["side"] != -side:
                continue
            gone = self._frame - st["seen"]
            if not 1 <= gone <= self.handover_frames:
                continue
            if self._frame - st["last_count"] < self.cooldown_frames:
                continue  # it was just counted: this is not a missed crossing
            d = float(np.hypot(st["end"][0] - x, st["end"][1] - y))
            if d < best_d:
                best, best_d = st, d
        return best

    def _forget_old_tracks(self):
        for key in [k for k, st in self._state.items() if self._frame - st["seen"] > self.forget_frames]:
            st = self._state.pop(key)
            gate = self.gates[key[0]]
            move = np.subtract(st["end"], st["start"])
            if np.hypot(*move) < 80:
                continue  # did not walk anywhere
            cos = abs(float(move @ gate["along"])) / float(np.hypot(*move))
            # Never counted, stayed on one side, and started or ended right at the line: the person
            # was only tracked on one side of it (lost just before it, or first seen just after it)
            d0 = self._signed_distance(gate, *st["start"])
            d1 = self._signed_distance(gate, *st["end"])
            short = (st["last_count"] < 0 and not st.get("handed_over") and d0 is not None and d1 is not None and d0 * d1 > 0
                     and min(abs(d0), abs(d1)) < 4 * self.dead_band_px)
            self._motions.append((key[0], float(np.degrees(np.arccos(min(1.0, cos)))), short))
            self._motions = self._motions[-50:]
            self._check_line_setup()

    def _check_line_setup(self, min_tracks=5, max_angle=30, share=0.7, short_share=0.5):
        """Warn when most people walk along the line (under max_angle to it) instead of across,
        or when many walk up to the line and are lost just before it (line at the edge of the
        area where people are tracked)."""
        for gate_id in self.gates:
            motions = [(a, s) for g, a, s in self._motions if g == gate_id]
            if len(motions) < min_tracks:
                continue
            if np.mean([a < max_angle for a, _ in motions]) >= share:
                self.line_warning = (f"[{gate_id}] Most people walk along the counting line, not across it, "
                                     f"so IN/OUT cannot count them. Redraw the line across the lane.")
                return
            if np.mean([s for _, s in motions]) >= short_share:
                self.line_warning = (f"[{gate_id}] People are only tracked on one side of the counting line (lost "
                                     f"just before it, or first seen just after it), so they are never counted. "
                                     f"Move the line into the middle of the area where people are tracked.")
                return
        self.line_warning = None

    @staticmethod
    def _segments_intersect(p1, p2, p3, p4):
        """
        Check if line segment p1-p2 intersects with segment p3-p4.

        Uses the cross-product orientation test.
        """
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        d1 = cross(p3, p4, p1)
        d2 = cross(p3, p4, p2)
        d3 = cross(p1, p2, p3)
        d4 = cross(p1, p2, p4)

        if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
           ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
            return True

        # Collinear cases (treat as no crossing for simplicity)
        return False

    @staticmethod
    def _point_in_polygon(x, y, polygon):
        """
        Ray-casting point-in-polygon test.

        Args:
            x, y: Point to test
            polygon: np.ndarray (N, 2) of polygon vertices

        Returns:
            bool: True if point is inside the polygon.
        """
        n = len(polygon)
        inside = False

        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i

        return inside

    def reset(self):
        """Reset all counters to zero."""
        self.total_in = 0
        self.total_out = 0
        self.occupancy = 0
        self._state.clear()
        self._motions.clear()
        self.line_warning = None
        logger.info("Counter reset.")

    def get_state(self):
        """Get current counter state as dict."""
        return {
            "total_in": self.total_in,
            "total_out": self.total_out,
            "occupancy": self.occupancy,
            "net": self.total_in - self.total_out,
        }
