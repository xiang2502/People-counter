#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Floor calibration and parallax correction for the overhead depth camera.

The camera sees a cone: a head is much closer to the lens than the floor, so
away from the image centre the head appears displaced outward from where the
person actually stands (at 2.8 m mount, a 1.7 m head at the image edge sits
~1 m from the floor point under that pixel). Counting lines and ROIs are drawn
on the floor, so heads must be mapped to their ground point first.

This module:
    1. Fits the floor plane from depth frames of an empty gate (RANSAC) ->
       camera height and tilt, no manual measuring.
    2. Computes true height above the (possibly tilted) floor for every pixel.
    3. Maps a head pixel + its height to the image pixel of the floor point
       directly below it (the person's ground position).

Camera frame: X right, Y down, Z forward (optical axis), millimetres.
Floor plane: n . P + d = 0, with the unit normal n pointing from the floor
towards the camera, so d = camera height above the floor and
n . P + d = height of point P above the floor.
Orbbec depth is Z-depth (along the optical axis), not ray length.
"""

import json
import logging
import math
import os
import tempfile
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)

# Femto Bolt 4:3 color field of view (datasheet), used only when the SDK cannot supply intrinsics
DEFAULT_HFOV_DEG = 65.0
DEFAULT_VFOV_DEG = 51.0


# =============================================================================
# Intrinsics
# =============================================================================

@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    source: str = "sdk"  # "sdk" (factory calibration) or "estimate" (default FOV)

    @classmethod
    def from_fov(cls, width, height, hfov_deg=DEFAULT_HFOV_DEG, vfov_deg=DEFAULT_VFOV_DEG):
        fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        fy = (height / 2) / math.tan(math.radians(vfov_deg) / 2)
        return cls(fx, fy, width / 2, height / 2, int(width), int(height), "estimate")

    def scaled_to(self, width, height):
        """Same camera at another image resolution."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy,
                          int(width), int(height), self.source)

    def rays(self):
        """Per-pixel ray directions with Z = 1: arrays (x/z, y/z) of shape (H, W)."""
        u = (np.arange(self.width, dtype=np.float32) - self.cx) / self.fx
        v = (np.arange(self.height, dtype=np.float32) - self.cy) / self.fy
        return np.meshgrid(u, v)

    def backproject(self, u, v, z):
        return np.array([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], dtype=float)

    def project(self, p):
        return (self.fx * p[0] / p[2] + self.cx, self.fy * p[1] / p[2] + self.cy)


# =============================================================================
# Floor calibration
# =============================================================================

@dataclass
class FloorCalibration:
    intrinsics: Intrinsics
    normal: tuple          # unit normal, floor -> camera
    d: float               # camera height above floor (mm)
    inlier_ratio: float = 0.0
    rms_mm: float = 0.0
    frames: int = 0
    created_at: str = ""

    # --- derived -----------------------------------------------------------

    @property
    def camera_height_mm(self):
        return float(self.d)

    @property
    def tilt_deg(self):
        """Angle between the optical axis and straight down."""
        n = np.asarray(self.normal)
        return float(math.degrees(math.acos(min(1.0, max(-1.0, -n[2])))))

    def scaled_to(self, width, height):
        k = self.intrinsics.scaled_to(width, height)
        if k is self.intrinsics:
            return self
        return FloorCalibration(k, self.normal, self.d, self.inlier_ratio, self.rms_mm,
                                self.frames, self.created_at)

    # --- geometry ----------------------------------------------------------

    def height_of(self, p):
        return float(np.dot(self.normal, p) + self.d)

    def height_map(self, depth_mm):
        """Height above the floor (mm) for every pixel; 0 where depth is invalid."""
        h, w = depth_mm.shape
        cache = self.__dict__.setdefault("_ray_cache", {})
        if (w, h) not in cache:
            rx, ry = self.intrinsics.scaled_to(w, h).rays()
            n = self.normal
            cache[(w, h)] = (n[0] * rx + n[1] * ry + n[2]).astype(np.float32)  # n . ray
        n_dot_ray = cache[(w, h)]
        z = depth_mm.astype(np.float32)
        hmap = z * n_dot_ray + np.float32(self.d)
        hmap[z <= 0] = 0
        return np.clip(hmap, 0, self.d)

    def ground_pixel(self, u, v, head_height_mm):
        """
        Image pixel of the floor point directly below a head seen at (u, v)
        that is head_height_mm above the floor.
        """
        k = self.intrinsics
        ray = np.array([(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0])
        n = np.asarray(self.normal)
        n_dot_ray = float(np.dot(n, ray))
        if abs(n_dot_ray) < 1e-6:
            return float(u), float(v)
        t = (head_height_mm - self.d) / n_dot_ray       # Z of the head point
        if t <= 0:
            return float(u), float(v)
        head = t * ray
        foot = head - (np.dot(n, head) + self.d) * n    # drop onto the floor plane
        if foot[2] <= 0:
            return float(u), float(v)
        return k.project(foot)

    # --- persistence ---------------------------------------------------------

    def to_dict(self):
        return {
            "intrinsics": asdict(self.intrinsics),
            "floor_plane": {"normal": [float(x) for x in self.normal], "d": float(self.d)},
            "camera_height_mm": round(self.camera_height_mm, 1),
            "tilt_deg": round(self.tilt_deg, 2),
            "quality": {"inlier_ratio": round(self.inlier_ratio, 3), "rms_mm": round(self.rms_mm, 1),
                        "frames": self.frames},
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data):
        plane = data["floor_plane"]
        q = data.get("quality", {})
        return cls(Intrinsics(**data["intrinsics"]), tuple(plane["normal"]), float(plane["d"]),
                   q.get("inlier_ratio", 0.0), q.get("rms_mm", 0.0), q.get("frames", 0),
                   data.get("created_at", ""))


def save_calibration(calib, path):
    """Write calibration JSON atomically (readable, owned by the sudo user)."""
    from src.utils import restore_sudo_owner

    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, suffix=".json.tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(calib.to_dict(), f, indent=2)
        f.write("\n")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    restore_sudo_owner(path)


def load_calibration(path):
    """Load calibration JSON, or None if the file does not exist or is invalid."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return FloorCalibration.from_dict(json.load(f))
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(f"Ignoring invalid calibration file {path}: {e}")
        return None


class CalibrationError(RuntimeError):
    pass


def fit_floor(depth_frames, intrinsics, stride=4, iterations=300, inlier_mm=25.0,
              max_tilt_deg=45.0, min_inlier_ratio=0.3, seed=0):
    """
    Fit the floor plane from depth frames of an empty gate.

    Frames are median-combined to suppress noise, back-projected to 3D, and a
    plane is found with RANSAC, keeping only planes roughly facing the camera
    (so walls or cabinets are not taken as the floor), then refined by least
    squares on the inliers.

    Raises:
        CalibrationError: not enough valid depth, or no floor-like plane found.
    """
    frames = [np.asarray(f, dtype=np.float32) for f in depth_frames if f is not None]
    if not frames:
        raise CalibrationError("No depth frames captured")
    stack = np.stack(frames)
    stack[stack <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels stay NaN
        depth = np.nanmedian(stack, axis=0)

    h, w = depth.shape
    k = intrinsics.scaled_to(w, h)
    rx, ry = k.rays()
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < 500:
        raise CalibrationError("Too few valid depth pixels: is the camera covered or too close?")
    z = z[valid]
    pts = np.stack([rx[::stride, ::stride][valid] * z, ry[::stride, ::stride][valid] * z, z], axis=1)

    rng = np.random.default_rng(seed)
    cos_max_tilt = math.cos(math.radians(max_tilt_deg))
    best_mask, best_count, best_d = None, 0, 0.0
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        d = -np.dot(n, a)
        if d < 0:                      # orient normal floor -> camera (camera side positive)
            n, d = -n, -d
        if -n[2] < cos_max_tilt:       # not facing the camera: wall, not floor
            continue
        mask = np.abs(pts @ n + d) < inlier_mm
        count = int(mask.sum())
        # Most support wins; among near-ties prefer the farther plane (floor, not a table top)
        if count > best_count * 1.05 or (count > best_count * 0.95 and d > best_d):
            best_mask, best_count, best_d = mask, count, d

    if best_mask is None:
        raise CalibrationError("No floor plane found: point the camera at the floor")
    ratio = best_count / len(pts)
    if ratio < min_inlier_ratio:
        raise CalibrationError(
            f"Floor covers only {ratio:.0%} of the view: clear the gate of people and objects")

    # Least-squares refinement on inliers
    inl = pts[best_mask]
    centroid = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
    n = vt[2]
    d = -np.dot(n, centroid)
    if d < 0:
        n, d = -n, -d
    rms = float(np.sqrt(np.mean((inl @ n + d) ** 2)))

    return FloorCalibration(
        intrinsics=k, normal=tuple(float(x) for x in n), d=float(d),
        inlier_ratio=float(ratio), rms_mm=rms, frames=len(frames),
        created_at=datetime.now().isoformat(timespec="seconds"),
    )

