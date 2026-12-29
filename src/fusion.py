#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOX + depth fusion: one list of person detections for ByteTrack.

Depth head peaks (depth_analysis.detect_heads) are stable and separate people well;
YOLOX confirms that a peak is a person. Each head becomes one detection whose
score tells ByteTrack how much to trust it:

    depth head + YOLOX box   both      high score: starts and keeps tracks
    depth head, no YOLOX     depth     below the start threshold: keeps an existing
                                       track alive (YOLOX flickered); after
                                       depth_confirm_frames in a row it may start one
                                       (a person YOLOX keeps missing)
    YOLOX box, no depth head yolox     YOLOX's own score, placed on the top of what
                                       depth sees in the box (head cut off at the edge
                                       of the depth view); kept only if depth shows
                                       something standing there or cannot tell
                                       (dark hair returns no depth); dropped when depth
                                       sees only the empty gate (kiosk, poster)

Every detection is a box of the same real size (head_box_mm) centred on the head, so
ByteTrack's overlap and distance gates mean the same thing everywhere in the view.
"""

from dataclasses import dataclass

import numpy as np

from src.yolox_detector import Detection


@dataclass
class FusionStats:
    both: int = 0
    depth: int = 0
    yolox: int = 0
    dropped: int = 0   # YOLOX boxes on the empty gate, or a second box on the same head


class DetectionFuser:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.enabled = cfg.get("enabled", True)
        self.head_box_mm = float(cfg.get("head_box_mm", 250))
        self.depth_confirm_frames = int(cfg.get("depth_confirm_frames", 5))
        self.drop_yolox_on_background = cfg.get("drop_yolox_on_background", True)
        self.match_grow = float(cfg.get("match_grow", 0.25))   # YOLOX box grown by this to take a head
        self.duplicate_mm = float(cfg.get("duplicate_mm", 220))  # closer than this = the same head
        self.stats = FusionStats()
        self._depth_only = []   # [(u, v, frames_seen, last_frame)] depth heads without YOLOX
        self._frame = 0

    def reset(self):
        self._depth_only = []
        self.stats = FusionStats()

    def _box(self, u, v, height_mm, k, camera_height_mm):
        half = self.head_box_mm / 2 * k.fx / max(300.0, camera_height_mm - height_mm)
        return u - half, v - half, u + half, v + half

    def fuse(self, detections, heads, k, camera_height_mm, track_thresh, low_thresh=0.0,
             is_foreground=None, default_head_height_mm=1600.0, head_in_box=None):
        """
        Args:
            detections: YOLOX detections (low-confidence ones included)
            heads: validated depth heads (DepthHead: u, v, height_mm), full-res pixels
            k: intrinsics for this frame size
            track_thresh: score a detection needs to start a track (the GUI slider)
            low_thresh: lowest score ByteTrack still uses (to keep a track alive)
            is_foreground: callable(box) -> True / False / None (see DepthAnalyzer.is_foreground)
            head_in_box: callable(box) -> (u, v, height_mm) or None: top of what stands in the box,
                         so a YOLOX-only box sits on the head at the head's height, like fused ones
        Returns:
            list[Detection] with .source set to "both", "depth" or "yolox"
        """
        self._frame += 1
        stats = FusionStats()
        heads = list(heads)
        dets = sorted(detections, key=lambda d: -d.score)

        # Each head goes to the most confident YOLOX box that contains it (greedy, one to one)
        taken, pairs = set(), []
        for d in dets:
            gw, gh = (d.x2 - d.x1) * self.match_grow, (d.y2 - d.y1) * self.match_grow
            best, best_dist = None, None
            for i, h in enumerate(heads):
                if i in taken or not (d.x1 - gw <= h.u <= d.x2 + gw and d.y1 - gh <= h.v <= d.y2 + gh):
                    continue
                dist = np.hypot(h.u - d.cx, h.v - d.cy)
                if best is None or dist < best_dist:
                    best, best_dist = i, dist
            if best is not None:
                taken.add(best)
            pairs.append((d, best))

        out = []
        for d, i in pairs:
            if i is not None:
                h = heads[i]
                f = Detection(*self._box(h.u, h.v, h.height_mm, k, camera_height_mm),
                              max(d.score, 0.9), d.class_id, height_mm=h.height_mm)
                f.source = "both"
                stats.both += 1
                out.append(f)
                continue
            seen = is_foreground((d.x1, d.y1, d.x2, d.y2)) if is_foreground else None
            if seen is False and self.drop_yolox_on_background:
                stats.dropped += 1
                continue
            top = head_in_box((d.x1, d.y1, d.x2, d.y2)) if head_in_box and seen is not None else None
            if top is not None:
                u, v, hh = top
                height = hh
            else:
                u, v, height = d.cx, d.cy, d.height_mm
                hh = height if height and 500 < height < camera_height_mm - 300 else default_head_height_mm
            f = Detection(*self._box(u, v, hh, k, camera_height_mm), d.score, d.class_id, height_mm=height)
            f.source = "yolox"
            stats.yolox += 1
            out.append(f)

        # Depth heads YOLOX did not see: remembered across frames so a steady one can start a track
        start = min(1.0, max(track_thresh, 0.05))
        low = min(start - 0.001, max(start - 0.05, low_thresh + 0.001))
        memory = []
        for i, h in enumerate(heads):
            if i in taken:
                continue
            r = self.head_box_mm / 2 * k.fx / max(300.0, camera_height_mm - h.height_mm)
            count = 1
            for u, v, n, last in self._depth_only:
                if last == self._frame - 1 and np.hypot(u - h.u, v - h.v) <= r:
                    count = n + 1
                    break
            memory.append((h.u, h.v, count, self._frame))
            f = Detection(*self._box(h.u, h.v, h.height_mm, k, camera_height_mm),
                          start if count >= self.depth_confirm_frames else low, 0, height_mm=h.height_mm)
            f.source = "depth"
            stats.depth += 1
            out.append(f)
        self._depth_only = memory

        # One detection per head: several YOLOX boxes on one person land on the same head
        rank = {"both": 0, "depth": 1, "yolox": 2}
        kept = []
        for f in sorted(out, key=lambda f: (rank[f.source], -f.score)):
            hh = f.height_mm if f.height_mm and 500 < f.height_mm < camera_height_mm - 300 \
                else default_head_height_mm
            r = self.duplicate_mm * k.fx / max(300.0, camera_height_mm - hh)
            if any(np.hypot(f.cx - g.cx, f.cy - g.cy) < r for g in kept):
                setattr(stats, f.source, getattr(stats, f.source) - 1)
                stats.dropped += 1
                continue
            kept.append(f)
        self.stats = stats
        return kept
