#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Depth analysis: what is physically in the gate, independent of the color detector.

Combines the live depth frame with a background depth of the empty gate
(captured during floor calibration) to find everything that was not there
before, then cross-checks it against YOLOX tracks:

    foreground (closer than background) inside the ROI
        -> blobs with real height (mm) and footprint (m²)
        -> head peaks (1.2-2.1 m, >= head_separation_mm apart)
        -> head check: a peak is a person only if it looks like a head from above
           (round cap 11-26 cm wide, drops away on all sides, shoulders below it,
           not joined to a taller head without a dip); stretched arms, hands,
           backpacks and boxes fail and are ignored

    blob with no person in it, present for object_alert_seconds  -> OBJECT_IN_GATE
    more depth heads than YOLOX-detected heads                    -> EXTRA_PERSON
    two depth heads closer than tailgating.min_separation_mm      -> TAILGATING (depth)

Each condition must hold for confirm_frames consecutive frames before an
event fires, and fires once until the condition clears.

Only runs on the live depth camera (video replay has no real depth).
"""

import logging
import os
import tempfile
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.anomaly import AnomalyEvent

logger = logging.getLogger(__name__)


# =============================================================================
# Background (empty gate) persistence
# =============================================================================

def save_background(depth_mm, path):
    from src.utils import restore_sudo_owner

    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".npz")
    os.close(fd)
    np.savez_compressed(tmp, depth=np.nan_to_num(depth_mm, nan=0).astype(np.uint16))
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    restore_sudo_owner(path)


def load_background(path):
    if not os.path.exists(path):
        return None
    try:
        with np.load(path) as data:
            return data["depth"].astype(np.float32)
    except (OSError, ValueError, KeyError) as e:
        logger.warning(f"Ignoring invalid background depth {path}: {e}")
        return None


def median_depth(frames):
    """Per-pixel median of depth frames, ignoring invalid (0) readings; 0 where never valid."""
    import warnings

    stack = np.stack([np.asarray(f, dtype=np.float32) for f in frames])
    stack[stack <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    return np.nan_to_num(med, nan=0).astype(np.float32)


# =============================================================================
# Results
# =============================================================================

@dataclass
class DepthHead:
    u: float            # full-res pixel
    v: float
    height_mm: float
    matched: bool       # a YOLOX track is on this head
    reason: str = ""    # why this height peak is not a head ("" = it is one)


@dataclass
class DepthObject:
    id: int
    u: float
    v: float
    height_mm: float
    footprint_m2: float
    seconds: float
    contour: np.ndarray  # full-res polygon for drawing


@dataclass
class DepthResult:
    active: bool = False
    reason: str = ""
    heads: list = field(default_factory=list)
    rejected: list = field(default_factory=list)  # height peaks that failed the head check
    objects: list = field(default_factory=list)
    events: list = field(default_factory=list)

    @property
    def people(self):
        return len(self.heads)


class _Debounce:
    """Fire once after `frames` consecutive true updates; re-arm after `frames` false ones."""

    def __init__(self, frames):
        self.frames = frames
        self.on = self.off = 0
        self.fired = False

    def update(self, condition):
        if condition:
            self.on, self.off = self.on + 1, 0
            if not self.fired and self.on >= self.frames:
                self.fired = True
                return True
        else:
            self.on, self.off = 0, self.off + 1
            if self.off >= self.frames:
                self.fired = False
        return False


# =============================================================================
# Analyzer
# =============================================================================

class DepthAnalyzer:
    def __init__(self, cfg=None, head_min_mm=1200, head_max_mm=2100, min_separation_mm=400):
        cfg = cfg or {}
        self.enabled = cfg.get("enabled", True)
        self.min_object_height = float(cfg.get("min_object_height_mm", 150))
        self.min_object_area_mm2 = float(cfg.get("min_object_area_cm2", 250)) * 100
        self.object_alert_s = float(cfg.get("object_alert_seconds", 3))
        self.head_separation = float(cfg.get("head_separation_mm", 250))
        self.confirm_frames = int(cfg.get("confirm_frames", 5))
        self.downsample = int(cfg.get("downsample", 2))
        self.validate_heads = cfg.get("validate_heads", True)
        self.distance_tailgating = True   # off when tailgating is decided by people count
        self.head_min, self.head_max = float(head_min_mm), float(head_max_mm)
        self.min_separation = float(min_separation_mm)

        self.background = None
        self._roi_cache = {}
        self.reset()

    def reset(self):
        self._objects = {}      # id -> {"u","v","first","last","alerted"}
        self._frame = None      # this frame's foreground + heads (detect_heads)
        self._next_obj = 1
        self._extra = _Debounce(self.confirm_frames)
        self._close = _Debounce(self.confirm_frames)

    def set_background(self, depth_mm):
        self.background = None if depth_mm is None else np.asarray(depth_mm, dtype=np.float32)
        self.reset()

    def ready(self, depth_shape):
        return (self.enabled and self.background is not None
                and self.background.shape == tuple(depth_shape))

    # --- helpers -------------------------------------------------------------

    def _roi_mask(self, shape, polygons):
        key = (shape, tuple(tuple(map(tuple, p.astype(int).tolist())) for p in polygons))
        if key not in self._roi_cache:
            self._roi_cache.clear()
            mask = np.zeros(shape, np.uint8)
            if polygons:
                ds = self.downsample
                for p in polygons:
                    cv2.fillPoly(mask, [np.round(np.asarray(p) / ds).astype(np.int32)], 1)
            else:
                mask[:] = 1
            self._roi_cache[key] = mask.astype(bool)
        return self._roi_cache[key]

    # --- main ------------------------------------------------------------------

    def detect_heads(self, depth_mm, height_map, intrinsics, roi_polygons=(), camera_height_mm=2800.0):
        """
        People seen by depth in this frame: (heads, rejected peaks). Runs before tracking so
        the heads can be fused with YOLOX; update() reuses the result for the same frame.
        ([], []) when depth analysis is not ready.
        """
        if depth_mm is None or height_map is None or not self.ready(depth_mm.shape):
            self._frame = None
            return [], []
        if self._frame is not None and self._frame["depth"] is depth_mm:
            return self._frame["heads"], self._frame["rejected"]

        # 1. Foreground: clearly closer than the empty gate, inside the ROI
        fg, hm, k = self._foreground(depth_mm, height_map, intrinsics, roi_polygons)

        # 2. Head peaks: local height maxima in the head range, >= head_separation apart
        heads = self._find_heads(hm, fg.astype(bool), k, camera_height_mm)
        rejected = []
        if self.validate_heads:
            # lightly smoothed so a single noisy pixel does not decide a head's height or position
            fg_hm = np.where(fg.astype(bool), cv2.medianBlur(hm.astype(np.float32), 5), 0).astype(np.float32)
            ds = self.downsample
            invalid = depth_mm[::ds, ::ds] == 0
            for h in heads:
                h.reason = self._head_check(fg_hm, h, k, camera_height_mm, invalid)
            self._check_attached(fg_hm, heads, k, camera_height_mm)
            rejected = [h for h in heads if h.reason]
            heads = [h for h in heads if not h.reason]
        self._frame = {"depth": depth_mm, "fg": fg, "hm": hm, "k": k, "heads": heads, "rejected": rejected}
        return heads, rejected

    def is_foreground(self, depth_mm, box, min_fraction=0.1, min_valid=0.4):
        """
        What depth says about an image box: True = something stands there (closer than the
        empty gate), False = only the empty gate (e.g. a false detection on the kiosk or
        a poster), None = too few valid depth readings to tell (dark hair, glare).
        """
        if self.background is None or depth_mm is None or self.background.shape != depth_mm.shape:
            return None
        h, w = depth_mm.shape
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        d = depth_mm[y1:y2, x1:x2].astype(np.float32)
        bg = self.background[y1:y2, x1:x2]
        valid = (d > 0) & (bg > 0)
        if valid.mean() < min_valid:
            return None
        return bool(((bg - d) > self.min_object_height)[valid].mean() >= min_fraction)

    def head_in_box(self, depth_mm, height_map, box, top_band_mm=60, min_pixels=30):
        """
        Top of whatever stands inside an image box: (u, v, height_mm) of the highest foreground
        surface, or None. Used when YOLOX sees a person but the head check found no head there
        (head cut off at the edge of the depth view, too close to the camera), so that box is
        still placed on the head at the head's height instead of on the body's middle.
        """
        if self.background is None or depth_mm is None or height_map is None \
                or self.background.shape != depth_mm.shape:
            return None
        h, w = depth_mm.shape
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        d = depth_mm[y1:y2, x1:x2].astype(np.float32)
        bg = self.background[y1:y2, x1:x2]
        hm = height_map[y1:y2, x1:x2]
        fg = (d > 0) & (bg > 0) & ((bg - d) > self.min_object_height) & (hm > 0)
        if fg.sum() < min_pixels:
            return None
        top = float(np.percentile(hm[fg], 98))
        if top < self.head_min or top > self.head_max:
            return None
        sel = fg & (hm >= top - top_band_mm)
        ys, xs = np.nonzero(sel)
        return float(x1 + xs.mean()), float(y1 + ys.mean()), float(np.median(hm[sel]))

    def _foreground(self, depth_mm, height_map, intrinsics, roi_polygons):
        """Downsampled foreground mask (closer than the empty gate, inside the ROI), height map, intrinsics."""
        ds = self.downsample
        d = depth_mm[::ds, ::ds].astype(np.float32)
        bg = self.background[::ds, ::ds]
        hm = height_map[::ds, ::ds].astype(np.float32)
        k = intrinsics.scaled_to(depth_mm.shape[1], depth_mm.shape[0])
        fg = (d > 0) & (bg > 0) & ((bg - d) > self.min_object_height)
        fg &= self._roi_mask(d.shape, list(roi_polygons))
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return fg, hm, k

    def update(self, depth_mm, height_map, intrinsics, tracks, roi_polygons=(),
               camera_height_mm=2800.0, gate_id="gate_01", now=None):
        """
        Analyse one frame.

        Args:
            depth_mm: (H, W) depth aligned to the color image
            height_map: (H, W) height above floor (mm), calibrated if available
            intrinsics: calibration.Intrinsics for this frame size
            tracks: tracker output (Track objects, with head_bbox)
            roi_polygons: list of (N, 2) arrays in full-res pixels; empty = whole frame
            camera_height_mm: camera height above floor (from calibration)
        """
        now = time.monotonic() if now is None else now
        if depth_mm is None or not self.ready(depth_mm.shape):
            reason = ("off" if not self.enabled else
                      "no background: run Calibrate Floor with the gate empty" if self.background is None else
                      "background size differs from camera: recalibrate")
            return DepthResult(active=False, reason=reason)

        ds = self.downsample
        d = depth_mm[::ds, ::ds].astype(np.float32)

        # 1-2. Foreground and validated head peaks (already found before tracking, if so)
        heads, rejected = self.detect_heads(depth_mm, height_map, intrinsics, roi_polygons, camera_height_mm)
        fg, hm, k = self._frame["fg"], self._frame["hm"], self._frame["k"]
        head_boxes = [getattr(t, "head_bbox", t.bbox) for t in tracks]
        for h in heads:
            h.matched = any(_inside(h.u, h.v, b, grow=0.25) for b in head_boxes)

        # 3. Blobs: objects are blobs without a head or a tracked person in them
        n, labels, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
        pix_area = (d / k.fx * ds) * (d / k.fy * ds)  # mm² covered by each (downsampled) pixel
        track_pts = [(((b[0] + b[2]) / 2) / ds, ((b[1] + b[3]) / 2) / ds) for b in head_boxes]
        seen_objects = []
        for i in range(1, n):
            blob = labels == i
            area = float(pix_area[blob].sum())
            if area < self.min_object_area_mm2:
                continue
            has_head = any(blob[int(h.v / ds), int(h.u / ds)] for h in heads
                           if 0 <= int(h.v / ds) < blob.shape[0] and 0 <= int(h.u / ds) < blob.shape[1])
            has_track = any(0 <= int(y) < blob.shape[0] and 0 <= int(x) < blob.shape[1] and blob[int(y), int(x)]
                            for x, y in track_pts)
            if has_head or has_track:
                continue
            cu, cv_ = cents[i] * ds
            height = float(np.percentile(hm[blob], 95))
            contours, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = (max(contours, key=cv2.contourArea) * ds).astype(np.int32) if contours else None
            seen_objects.append((cu, cv_, height, area / 1e6, contour))

        objects, events = self._track_objects(seen_objects, now, gate_id)

        # 4. Cross-checks with the color detector
        unmatched = [h for h in heads if not h.matched]
        if self._extra.update(len(unmatched) > 0):
            events.append(AnomalyEvent(
                "EXTRA_PERSON", gate_id, [], "WARNING",
                {"depth_people": len(heads), "detected_people": len(heads) - len(unmatched)}))
            logger.warning(f"EXTRA PERSON: depth sees {len(heads)} people, "
                           f"camera detected {len(heads) - len(unmatched)}")

        closest = self._closest_pair_mm(heads, k, camera_height_mm)
        if self.distance_tailgating and self._close.update(closest is not None and closest < self.min_separation):
            events.append(AnomalyEvent(
                "TAILGATING", gate_id, [], "CRITICAL",
                {"separation_mm": round(closest), "method": "depth"}))
            logger.warning(f"TAILGATING (depth): two heads {closest:.0f} mm apart")

        return DepthResult(active=True, heads=heads, rejected=rejected, objects=objects, events=events)

    def _find_heads(self, hm, fg, k, camera_height_mm):
        ds = self.downsample
        cand = np.where(fg & (hm >= self.head_min) & (hm <= self.head_max), hm, 0).astype(np.float32)
        if not cand.any():
            return []
        cand = cv2.GaussianBlur(cand, (5, 5), 0)
        # Break ties on flat head tops towards the middle of the region (not an arbitrary edge pixel)
        inner = cv2.distanceTransform((cand > 0).astype(np.uint8), cv2.DIST_L2, 3)
        cand = np.where(cand > 0, cand + 0.01 * inner, 0).astype(np.float32)
        # separation in pixels at typical head distance from the camera
        dist = max(300.0, camera_height_mm - 0.5 * (self.head_min + self.head_max))
        r = max(2, int(round(self.head_separation * k.fx / dist / ds / 2)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        peaks = (cand >= cv2.dilate(cand, kernel) - 1e-3) & (cand >= self.head_min)
        ys, xs = np.nonzero(peaks)
        order = np.argsort(-cand[ys, xs])
        chosen = []
        for i in order:  # non-maximum suppression (plateaus give several equal peaks)
            y, x = ys[i], xs[i]
            if all((x - cx) ** 2 + (y - cy) ** 2 > (2 * r) ** 2 for cx, cy in chosen):
                chosen.append((x, y))
        return [DepthHead(float(x * ds), float(y * ds), float(hm[y, x]), False) for x, y in chosen]

    # Head check (overhead view), all sizes in mm
    CAP_DROP = 60          # the head's cap: everything within this of the peak height
    CAP_WIDTH = (110, 260)  # narrower = hand / arm, wider = backpack / box / shoulders
    CAP_MAX_LENGTH = 330
    CAP_MAX_ELONGATION = 2.0
    EDGE_RADIUS = 170      # within this distance the height must drop ...
    EDGE_DROP = 80         # ... by this much ...
    EDGE_MIN_SIDES = 7     # ... in at least this many of 8 directions
    SHOULDER_RING = (60, 300)    # look for shoulders this far out from the point below the head ...
    SHOULDER_BAND = (100, 600)   # ... this much lower than the head ...
    SHOULDER_MIN_SIDES = 3       # ... in at least this many of 16 directions
    ATTACH_DIST = 450      # a lower peak this close to a taller head ...
    ATTACH_DIP = 150       # ... with no dip this deep between them is part of that person

    def _head_check(self, fg_hm, head, k, camera_height_mm, invalid=None):
        """
        "" if the height peak looks like a head seen from above, else the reason it does not:
            "thin"         cap narrower than a head: hand, arm
            "long"         cap long and narrow: stretched arm
            "wide"         cap wider than a head: backpack, box, shoulders
            "no edge"      height does not drop away on all sides: part of a higher or level body
            "no shoulders" nothing 10-60 cm lower around it: a hand held out, a standalone object
        ("attached" is decided afterwards by _check_attached.)
        fg_hm: downsampled height map, 0 outside the foreground.
        """
        ds = self.downsample
        H, W = fg_hm.shape
        top = head.height_mm
        ppm = k.fx / max(300.0, camera_height_mm - top) / ds   # downsampled pixels per mm
        y0 = min(H - 1, max(0, int(round(head.v / ds))))
        x0 = min(W - 1, max(0, int(round(head.u / ds))))

        # 1. Cap shape: connected region within CAP_DROP of the top, in a window around the peak
        rw = int(np.ceil(1.2 * self.CAP_MAX_LENGTH * ppm))
        ya, yb, xa, xb = max(0, y0 - rw), min(H, y0 + rw + 1), max(0, x0 - rw), min(W, x0 + rw + 1)
        win = fg_hm[ya:yb, xa:xb]
        cap = (win >= top - self.CAP_DROP).astype(np.uint8)
        _, labels = cv2.connectedComponents(cap, connectivity=8)
        label = labels[y0 - ya, x0 - xa]
        if label == 0:
            return "no edge"
        cap = labels == label
        ys, xs = np.nonzero(cap)
        border = (ys.min() == 0 and ya > 0) or (xs.min() == 0 and xa > 0) or \
                 (ys.max() == cap.shape[0] - 1 and yb < H) or (xs.max() == cap.shape[1] - 1 and xb < W)
        if border:
            return "wide"
        # measure from the middle of the cap (noise moves the single highest pixel around)
        y0, x0 = ya + int(round(ys.mean())), xa + int(round(xs.mean()))
        top = float(fg_hm[y0, x0]) or top
        head.u, head.v, head.height_mm = float(x0 * ds), float(y0 * ds), top
        (_, _), (rw_px, rh_px), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        width, length = sorted(((rw_px + 1) / ppm, (rh_px + 1) / ppm))
        # A head cut off by the image border or by the band without depth readings along it
        # cannot be judged by its shape (it looks thin or long) nor by its shoulders (out of
        # view): only "not too wide" and the edge check apply
        cut_off = ya + ys.min() == 0 or xa + xs.min() == 0 or ya + ys.max() == H - 1 or xa + xs.max() == W - 1
        if not cut_off and invalid is not None:
            ring = cv2.dilate(cap.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~cap
            cut_off = bool(invalid[ya:yb, xa:xb][ring].mean() > 0.2) if ring.any() else False
        if cut_off and width > self.CAP_WIDTH[1]:
            return "wide"
        if not cut_off and (length > self.CAP_MAX_LENGTH or length > self.CAP_MAX_ELONGATION * width):
            return "long" if width < self.CAP_WIDTH[1] else "wide"
        if not cut_off and width < self.CAP_WIDTH[0]:
            return "thin"
        if width > self.CAP_WIDTH[1]:
            return "wide"

        # 2. Edge: walking out from the peak, the height falls away (not level, not rising)
        steps = max(2, int(np.ceil(self.EDGE_RADIUS * ppm)))
        sides = 0
        for a in np.arange(8) * np.pi / 4:
            for t in range(1, steps + 1):
                y, x = int(round(y0 + t * np.sin(a))), int(round(x0 + t * np.cos(a)))
                if not (0 <= y < H and 0 <= x < W):
                    sides += 1
                    break
                val = fg_hm[y, x]
                if val > top + 40:
                    break                   # rises: part of something taller
                if val <= top - self.EDGE_DROP:
                    sides += 1
                    break
        if sides < self.EDGE_MIN_SIDES:
            return "no edge"

        if cut_off:
            return ""

        # 3. Shoulders: a clearly lower surface (not floor) around the point below the head.
        #    Off-centre the camera sees the head shifted outward from the shoulders (parallax),
        #    so search from where the shoulders are in the image, not from the head.
        z_top = max(300.0, camera_height_mm - top)
        z_sh = max(300.0, camera_height_mm - (top - 250))
        cx, cy = k.cx / ds, k.cy / ds
        ys0, xs0 = cy + (y0 - cy) * z_top / z_sh, cx + (x0 - cx) * z_top / z_sh
        ppm_sh = k.fx / z_sh / ds
        t0, t1 = (int(np.ceil(r * ppm_sh)) for r in self.SHOULDER_RING)
        sides = 0
        for a in np.arange(16) * np.pi / 8:
            for t in range(t0, t1 + 1):
                y, x = int(round(ys0 + t * np.sin(a))), int(round(xs0 + t * np.cos(a)))
                if not (0 <= y < H and 0 <= x < W):
                    break
                if top - self.SHOULDER_BAND[1] <= fg_hm[y, x] <= top - self.SHOULDER_BAND[0]:
                    sides += 1
                    break
        if sides < self.SHOULDER_MIN_SIDES:
            return "no shoulders"
        return ""

    def _check_attached(self, fg_hm, heads, k, camera_height_mm):
        """
        A lower peak joined to a taller head by a ridge that never dips ATTACH_DIP below the
        lower peak belongs to the same body (a tall backpack above the shoulders). Two people
        side by side always dip to shoulder level between their heads.
        """
        ds = self.downsample
        H, W = fg_hm.shape
        kept = sorted((h for h in heads if not h.reason), key=lambda h: -h.height_mm)
        pos = {id(h): self._plane_mm(h, k, camera_height_mm) for h in kept}
        for i, low in enumerate(kept):
            for high in kept[:i]:
                if high.reason or high.height_mm <= low.height_mm:
                    continue
                (ax, ay), (bx, by) = pos[id(low)], pos[id(high)]
                if np.hypot(ax - bx, ay - by) > self.ATTACH_DIST:
                    continue
                n = int(max(abs(high.u - low.u), abs(high.v - low.v)) / ds) + 2
                us = np.clip(np.round(np.linspace(low.u, high.u, n) / ds).astype(int), 0, W - 1)
                vs = np.clip(np.round(np.linspace(low.v, high.v, n) / ds).astype(int), 0, H - 1)
                if fg_hm[vs, us].min() > low.height_mm - self.ATTACH_DIP:
                    low.reason = "attached"
                    break

    @staticmethod
    def _plane_mm(h, k, camera_height_mm):
        """Horizontal position of a head in mm (camera axis = 0)."""
        z = max(100.0, camera_height_mm - h.height_mm)
        return (h.u - k.cx) * z / k.fx, (h.v - k.cy) * z / k.fy

    @staticmethod
    def _closest_pair_mm(heads, k, camera_height_mm):
        """Smallest horizontal distance between two depth heads (mm)."""
        if len(heads) < 2:
            return None
        pts = [DepthAnalyzer._plane_mm(h, k, camera_height_mm) for h in heads]
        best = None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dist = float(np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
                best = dist if best is None else min(best, dist)
        return best

    def _track_objects(self, seen, now, gate_id, match_px=40.0, forget_s=1.0):
        """Follow objects across frames by position; alert once when one stays long enough."""
        events, current = [], []
        used = set()
        for cu, cv_, height, area_m2, contour in seen:
            best, best_d = None, match_px
            for oid, o in self._objects.items():
                dist = float(np.hypot(o["u"] - cu, o["v"] - cv_))
                if oid not in used and dist < best_d:
                    best, best_d = oid, dist
            if best is None:
                best = self._next_obj
                self._next_obj += 1
                self._objects[best] = {"first": now, "alerted": False}
            o = self._objects[best]
            used.add(best)
            o.update(u=cu, v=cv_, last=now)
            seconds = now - o["first"]
            if not o["alerted"] and seconds >= self.object_alert_s:
                o["alerted"] = True
                events.append(AnomalyEvent(
                    "OBJECT_IN_GATE", gate_id, [], "WARNING",
                    {"height_mm": round(height), "footprint_m2": round(area_m2, 2), "seconds": round(seconds, 1)}))
                logger.warning(f"OBJECT IN GATE: {height:.0f} mm tall, {area_m2:.2f} m², {seconds:.1f} s")
            current.append(DepthObject(best, cu, cv_, height, area_m2, seconds, contour))
        for oid in [oid for oid, o in self._objects.items() if now - o["last"] > forget_s]:
            del self._objects[oid]
        return current, events


def _inside(u, v, box, grow=0.0):
    x1, y1, x2, y2 = box
    gw, gh = (x2 - x1) * grow, (y2 - y1) * grow
    return x1 - gw <= u <= x2 + gw and y1 - gh <= v <= y2 + gh
