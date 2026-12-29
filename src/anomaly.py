#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Anomaly detection inside the ROI zone.

Detects three types of anomalies at e-gates:

1. **Tailgating**: Two people crossing the counting line too close together
   (temporally or spatially), indicating unauthorized passage.

2. **Wrong direction**: A person crosses the line in the prohibited direction
   (e.g., going OUT through an IN-only gate).

3. **Loitering**: A person remains inside the ROI zone for too long,
   indicating a potential blockage or security concern.

Usage:
    anomaly_detector = AnomalyDetector(config.anomaly, zones_config)
    anomaly_events = anomaly_detector.check(tracks, count_events)
"""

import time
import logging

import numpy as np

logger = logging.getLogger(__name__)


class AnomalyEvent:
    """A detected anomaly event."""

    def __init__(self, anomaly_type, gate_id, track_ids, severity="WARNING", details=None):
        """
        Args:
            anomaly_type: "TAILGATING" | "WRONG_DIRECTION" | "LOITERING"
            gate_id: Which gate this occurred at
            track_ids: list of involved track IDs
            severity: "WARNING" | "CRITICAL"
            details: dict with extra context
        """
        self.anomaly_type = anomaly_type
        self.gate_id = gate_id
        self.track_ids = track_ids
        self.severity = severity
        self.details = details or {}
        self.timestamp = time.time()

    def __repr__(self):
        return (
            f"AnomalyEvent({self.anomaly_type}, gate={self.gate_id}, "
            f"tracks={self.track_ids}, severity={self.severity})"
        )

    def to_dict(self):
        return {
            "type": self.anomaly_type,
            "gate": self.gate_id,
            "tracks": self.track_ids,
            "severity": self.severity,
            "details": self.details,
            "timestamp": self.timestamp,
        }


def describe_anomaly(alert):
    """
    Operator-facing (title, detail) for an anomaly dict from AnomalyEvent.to_dict().
    """
    atype = alert.get("type", "")
    d = alert.get("details") or {}
    tracks = alert.get("tracks") or []
    who = f"track {tracks[0]}" if len(tracks) == 1 else "tracks " + " & ".join(str(t) for t in tracks)
    gate = alert.get("gate", "")

    if atype == "WRONG_DIRECTION":
        return ("WRONG DIRECTION",
                f"Person walked {d.get('detected_direction', '?')} at {gate} "
                f"(only {d.get('allowed_direction', '?')} allowed), {who}")
    if atype == "TAILGATING":
        if d.get("method") == "occupancy":
            return ("TAILGATING", f"{d.get('people', '?')} people in the gate at {gate}")
        if d.get("method") == "temporal":
            how = f"crossed {d.get('frame_gap', '?')} frames apart"
        else:
            how = f"only {d.get('separation_mm', '?')} mm apart"
        if d.get("method") == "depth":
            return ("TAILGATING", f"Two people {how} at {gate} (measured by depth)")
        return ("TAILGATING", f"Two people {how} at {gate}, {who}")
    if atype == "OBJECT_IN_GATE":
        h = d.get("height_mm")
        size = f"{h / 1000:.1f} m tall " if isinstance(h, (int, float)) else ""
        area = d.get("footprint_m2")
        foot = f" ({area:.2f} m²)" if isinstance(area, (int, float)) else ""
        return ("OBJECT IN GATE", f"{size}object{foot} left in the gate at {gate}, not a person")
    if atype == "EXTRA_PERSON":
        return ("EXTRA PERSON", f"Depth sees {d.get('depth_people', '?')} people at {gate}, "
                                f"camera detected {d.get('detected_people', '?')}")
    if atype == "LOITERING":
        secs = d.get("dwell_seconds") or d.get("dwell_s") or d.get("seconds")
        extra = f" for {secs:.0f} s" if isinstance(secs, (int, float)) else ""
        return ("LOITERING", f"Person staying in the gate{extra}, {who}")
    if atype == "LINE_SETUP":
        return ("CHECK COUNTING LINE", d.get("message", "Redraw the counting line across the lane"))
    return (atype.replace("_", " ") or "ALERT", str(d) if d else gate)


class AnomalyDetector:
    """
    Detects tailgating, wrong-direction, and loitering anomalies
    inside the ROI zone at e-gates.
    """

    def __init__(self, anomaly_config, zones_config):
        """
        Args:
            anomaly_config: DotDict with anomaly section from config.json
            zones_config: dict loaded from etc/zones.json
        """
        # Tailgating config
        tailgate_cfg = anomaly_config.get("tailgating", {})
        self.tailgate_enabled = tailgate_cfg.get("enabled", True)
        self.tailgate_min_gap_frames = tailgate_cfg.get("min_gap_frames", 5)
        self.tailgate_min_separation_mm = tailgate_cfg.get("min_separation_mm", 400)
        # "occupancy" (default): 2+ people in the gate ROI at once is tailgating, no distances.
        # "distance": the older checks (crossings close in time, heads close together).
        self.tailgate_mode = tailgate_cfg.get("mode", "occupancy")
        self.tailgate_min_people = int(tailgate_cfg.get("min_people", 2))
        # min_people must be seen in confirm_frames of the last confirm_window frames: a second
        # person walking close behind is often seen by YOLOX or depth only every other frame
        self.tailgate_confirm_frames = int(tailgate_cfg.get("confirm_frames", 2))
        self.tailgate_confirm_window = max(self.tailgate_confirm_frames,
                                           int(tailgate_cfg.get("confirm_window", 4)))
        self._crowd_history = []    # recent people counts (last confirm_window frames)
        self._clear_frames = 0      # consecutive frames below min_people
        self._crowd_alerted = 0     # people count last alerted in this episode (0 = none)
        # Pixel-distance proxy; the pipeline turns it off when depth analysis measures real distances
        self.spatial_enabled = True

        # Wrong direction config
        wrong_dir_cfg = anomaly_config.get("wrong_direction", {})
        self.wrong_dir_enabled = wrong_dir_cfg.get("enabled", True)

        # Loitering config
        loiter_cfg = anomaly_config.get("loitering", {})
        self.loiter_enabled = loiter_cfg.get("enabled", True)
        self.loiter_max_dwell = loiter_cfg.get("max_dwell_seconds", 30)

        # Parse zone polygons for occupancy checking
        self.zones = {}
        for gate_id, gate_cfg in zones_config.items():
            zone_cfg = gate_cfg.get("roi_zone", {})
            self.zones[gate_id] = {
                "polygon": np.array(zone_cfg.get("polygon", []), dtype=float),
            }

        # State tracking
        self._recent_crossings = []   # (frame_count, track_id, gate_id, direction)
        self._track_dwell_start = {}  # track_id → first_seen_timestamp
        self._alerted_tailgate = set()  # (track_id_a, track_id_b) pairs already alerted
        self._alerted_loiter = set()    # track_id already alerted for loitering
        self._frame_count = 0

        logger.info(
            f"AnomalyDetector: tailgating={self.tailgate_enabled}, "
            f"wrong_dir={self.wrong_dir_enabled}, loitering={self.loiter_enabled}"
        )

    def check(self, tracks, count_events, allowed_direction="IN", depth_people=0):
        """
        Check for anomalies based on current tracks and counting events.

        Args:
            tracks: list[Track] from ByteTracker
            count_events: list[CountEvent] from Counter.update()
            allowed_direction: "IN" | "OUT" | "BOTH" — which direction is permitted
            depth_people: people depth sees in the gate this frame (validated heads); the
                          tailgating count uses the larger of this and the tracked people

        Returns:
            list[AnomalyEvent]: Detected anomalies this frame.
        """
        self._frame_count += 1
        anomalies = []

        # --- Tailgating detection ---
        if self.tailgate_enabled and self.tailgate_mode == "occupancy":
            anomalies.extend(self._check_tailgating_occupancy(tracks, depth_people))
        elif self.tailgate_enabled:
            anomalies.extend(self._check_tailgating(count_events, tracks))

        # --- Wrong direction detection ---
        if self.wrong_dir_enabled and allowed_direction != "BOTH":
            anomalies.extend(self._check_wrong_direction(count_events, allowed_direction))

        # --- Loitering detection ---
        if self.loiter_enabled:
            anomalies.extend(self._check_loitering(tracks))

        return anomalies

    def people_in_gate(self, tracks):
        """Tracked people inside the ROI (every track when no ROI is drawn), like OCCUPANCY."""
        polygons = [z["polygon"] for z in self.zones.values() if len(z["polygon"]) >= 3]
        if not polygons:
            return len(tracks)
        return sum(1 for t in tracks if any(self._point_in_polygon(t.cx, t.cy, p) for p in polygons))

    def _check_tailgating_occupancy(self, tracks, depth_people=0):
        """
        Tailgating = min_people (2) or more people in the gate at once, seen in confirm_frames (2)
        of the last confirm_window (4) frames, so a one-frame glitch does not alert. One alert
        per episode, again if more people join; re-armed once the gate has been below
        min_people for confirm_window frames.
        """
        # YOLOX may see one person where depth sees two (and the other way round): take the larger
        n = max(self.people_in_gate(tracks), int(depth_people))
        self._crowd_history = (self._crowd_history + [n])[-self.tailgate_confirm_window:]
        if n < self.tailgate_min_people:
            self._clear_frames += 1
            if self._clear_frames >= self.tailgate_confirm_window:
                self._crowd_alerted = 0
            return []
        self._clear_frames = 0
        crowded = [c for c in self._crowd_history if c >= self.tailgate_min_people]
        if len(crowded) < self.tailgate_confirm_frames:
            return []
        n = sorted(crowded)[-self.tailgate_confirm_frames]  # people seen in enough frames
        if n <= self._crowd_alerted:
            return []
        self._crowd_alerted = n
        gate = next(iter(self.zones), "unknown")
        logger.warning(f"TAILGATING at {gate}: {n} people in the gate")
        return [AnomalyEvent(
            anomaly_type="TAILGATING",
            gate_id=gate,
            track_ids=[t.id for t in tracks],
            severity="CRITICAL",
            details={"people": n, "method": "occupancy"},
        )]

    def _check_tailgating(self, count_events, tracks):
        """
        Detect tailgating: two crossings too close in time or space.

        Method 1 (temporal): Two LINE_CROSSING events within min_gap_frames.
        Method 2 (spatial): Two tracked heads within min_separation_mm at the counting line.
        """
        anomalies = []

        # Record new crossings
        for event in count_events:
            if event.event_type == "LINE_CROSSING":
                self._recent_crossings.append(
                    (self._frame_count, event.track_id, event.gate_id, event.direction)
                )

        # Clean old crossings (keep last 100 frames worth)
        self._recent_crossings = [
            c for c in self._recent_crossings
            if self._frame_count - c[0] < 100
        ]

        # Temporal tailgating: two crossings at same gate within min_gap_frames
        for i, (frame_a, tid_a, gate_a, dir_a) in enumerate(self._recent_crossings):
            for frame_b, tid_b, gate_b, dir_b in self._recent_crossings[i + 1:]:
                if gate_a != gate_b:
                    continue
                if tid_a == tid_b:
                    continue

                pair_key = tuple(sorted([tid_a, tid_b]))
                if pair_key in self._alerted_tailgate:
                    continue

                frame_gap = abs(frame_b - frame_a)
                if frame_gap <= self.tailgate_min_gap_frames:
                    self._alerted_tailgate.add(pair_key)
                    anomalies.append(AnomalyEvent(
                        anomaly_type="TAILGATING",
                        gate_id=gate_a,
                        track_ids=[tid_a, tid_b],
                        severity="CRITICAL",
                        details={
                            "frame_gap": frame_gap,
                            "method": "temporal",
                        },
                    ))
                    logger.warning(
                        f"TAILGATING at {gate_a}: tracks {tid_a} & {tid_b} "
                        f"crossed {frame_gap} frames apart"
                    )

        # Spatial tailgating: two heads too close together (pixel proxy, only without depth analysis)
        if self.spatial_enabled and len(tracks) >= 2:
            for i, track_a in enumerate(tracks):
                for track_b in tracks[i + 1:]:
                    if track_a.height_mm is None or track_b.height_mm is None:
                        continue

                    # Pixel distance as proxy (TODO: convert to mm using depth)
                    pixel_dist = np.sqrt(
                        (track_a.cx - track_b.cx) ** 2 +
                        (track_a.cy - track_b.cy) ** 2
                    )

                    # Rough pixel-to-mm conversion for overhead Femto Bolt at ~2.8m
                    # FOV ~65° horizontal over 640px → ~1px ≈ 4.3mm at 2.8m
                    mm_dist = pixel_dist * 4.3

                    pair_key = tuple(sorted([track_a.id, track_b.id]))
                    if pair_key in self._alerted_tailgate:
                        continue

                    if mm_dist < self.tailgate_min_separation_mm:
                        self._alerted_tailgate.add(pair_key)
                        anomalies.append(AnomalyEvent(
                            anomaly_type="TAILGATING",
                            gate_id=list(self.zones.keys())[0] if self.zones else "unknown",
                            track_ids=[track_a.id, track_b.id],
                            severity="WARNING",
                            details={
                                "separation_mm": round(mm_dist),
                                "method": "spatial",
                            },
                        ))
                        logger.warning(
                            f"TAILGATING (spatial): tracks {track_a.id} & {track_b.id} "
                            f"are {mm_dist:.0f}mm apart"
                        )

        return anomalies

    def _check_wrong_direction(self, count_events, allowed_direction):
        """Detect crossing in the wrong direction."""
        anomalies = []

        for event in count_events:
            if event.event_type != "LINE_CROSSING":
                continue

            if event.direction != allowed_direction:
                anomalies.append(AnomalyEvent(
                    anomaly_type="WRONG_DIRECTION",
                    gate_id=event.gate_id,
                    track_ids=[event.track_id],
                    severity="WARNING",
                    details={
                        "detected_direction": event.direction,
                        "allowed_direction": allowed_direction,
                    },
                ))
                logger.warning(
                    f"WRONG DIRECTION at {event.gate_id}: track {event.track_id} "
                    f"went {event.direction} (allowed: {allowed_direction})"
                )

        return anomalies

    def _check_loitering(self, tracks):
        """Detect tracks dwelling too long inside the ROI zone."""
        anomalies = []
        now = time.time()

        # Track which IDs are currently in any zone
        active_track_ids = set()

        for gate_id, zone in self.zones.items():
            polygon = zone["polygon"]
            if len(polygon) < 3:
                continue

            for track in tracks:
                if self._point_in_polygon(track.cx, track.cy, polygon):
                    active_track_ids.add(track.id)

                    # First time seeing this track in zone
                    if track.id not in self._track_dwell_start:
                        self._track_dwell_start[track.id] = now

                    # Check dwell time
                    dwell_time = now - self._track_dwell_start[track.id]

                    if dwell_time > self.loiter_max_dwell and track.id not in self._alerted_loiter:
                        self._alerted_loiter.add(track.id)
                        anomalies.append(AnomalyEvent(
                            anomaly_type="LOITERING",
                            gate_id=gate_id,
                            track_ids=[track.id],
                            severity="WARNING",
                            details={
                                "dwell_seconds": round(dwell_time, 1),
                                "max_allowed": self.loiter_max_dwell,
                            },
                        ))
                        logger.warning(
                            f"LOITERING at {gate_id}: track {track.id} "
                            f"in zone for {dwell_time:.1f}s (max: {self.loiter_max_dwell}s)"
                        )

        # Clean up tracks no longer in any zone
        exited = [tid for tid in self._track_dwell_start if tid not in active_track_ids]
        for tid in exited:
            del self._track_dwell_start[tid]
            self._alerted_loiter.discard(tid)

        return anomalies

    @staticmethod
    def _point_in_polygon(x, y, polygon):
        """Ray-casting point-in-polygon test."""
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
        """Clear all anomaly tracking state."""
        self._recent_crossings.clear()
        self._track_dwell_start.clear()
        self._alerted_tailgate.clear()
        self._alerted_loiter.clear()
        self._frame_count = 0
        self._crowd_history = []
        self._clear_frames = self._crowd_alerted = 0
