#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lightweight ICAO passport/ID photo compliance check for tracked faces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .detector import TrackedFace


@dataclass
class ICAOResult:
    passed: bool
    checks: dict[str, bool]
    summary: str
    crop_bgr: Optional[np.ndarray] = None


class ICAOChecker:
    """Evaluates basic ICAO geometry, sharpness, and eye visibility on a face."""

    def __init__(self, eye_cascade_path: str | Path = "weights/haarcascade_eye.xml") -> None:
        self._eye_cascade = None
        ep = Path(eye_cascade_path)
        if ep.is_file() and hasattr(cv2, "CascadeClassifier"):
            c = cv2.CascadeClassifier(str(ep))
            if not c.empty():
                self._eye_cascade = c

    def evaluate(self, bgr: np.ndarray, face: TrackedFace) -> ICAOResult:
        fh, fw = bgr.shape[:2]
        x, y, w, h = face.rect
        if w < 30 or h < 30:
            return ICAOResult(False, {"face_size": False}, "Face too small", None)

        # Padded portrait crop (ICAO framing)
        pad_x = int(w * 0.45)
        pad_top = int(h * 0.50)
        pad_bot = int(h * 0.65)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_top)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_bot)
        crop = bgr[y1:y2, x1:x2].copy()

        # 1. Face size in frame
        size_ok = (h / float(fh)) >= 0.14

        # 2. Centeredness
        cx = x + w / 2.0
        cy = y + h / 2.0
        centered_ok = abs(cx - fw / 2.0) <= fw * 0.28 and abs(cy - fh / 2.0) <= fh * 0.28

        # 3. Sharpness (Laplacian variance)
        face_roi = bgr[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)]
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if face_roi.size > 0 else np.zeros((10, 10), np.uint8)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_ok = sharpness >= 35.0

        # 4. Eyes / tilt check (YuNet landmarks preferred, Haar fallback)
        eyes_ok = True
        level_ok = True
        if face.landmarks is not None and len(face.landmarks) >= 2:
            re_x, re_y = face.landmarks[0]
            le_x, le_y = face.landmarks[1]
            dx = abs(le_x - re_x)
            dy = abs(le_y - re_y)
            level_ok = dx > 5 and (dy / dx) <= 0.18
        elif self._eye_cascade is not None:
            upper = gray[: max(1, gray.shape[0] // 2), :]
            eyes = self._eye_cascade.detectMultiScale(upper, 1.1, 3, minSize=(12, 12))
            eyes_ok = len(eyes) >= 2

        checks = {
            "face_size": size_ok,
            "centered": centered_ok,
            "sharpness": sharp_ok,
            "eyes_visible": eyes_ok,
            "head_level": level_ok,
        }
        passed = all(checks.values())
        failed = [k for k, v in checks.items() if not v]
        summary = "ICAO PASS" if passed else f"FAIL: {', '.join(failed)}"
        return ICAOResult(passed=passed, checks=checks, summary=summary, crop_bgr=crop)
