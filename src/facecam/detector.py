#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YuNet face detector + IoU/EMA temporal face tracker for smooth RTSP face tracing.
Falls back to Haar cascade if the YuNet ONNX model is unavailable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FaceDetection:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    landmarks: Optional[np.ndarray] = None  # (5, 2) if YuNet


@dataclass
class TrackedFace:
    track_id: int
    x: float
    y: float
    w: float
    h: float
    score: float
    age: int = 1
    missed: int = 0
    landmarks: Optional[np.ndarray] = None

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (int(round(self.x)), int(round(self.y)), int(round(self.w)), int(round(self.h)))


class FaceDetector:
    """YuNet (ONNX) face detector with Haar cascade fallback."""

    def __init__(
        self,
        yunet_path: str | Path = "weights/face_detection_yunet_2023mar.onnx",
        haar_path: str | Path = "weights/haarcascade_frontalface_default.xml",
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        detect_size: tuple[int, int] = (320, 240),
    ) -> None:
        self.detect_size = (int(detect_size[0]), int(detect_size[1]))
        self._yunet = None
        self._haar = None
        self.backend = "none"

        yp = Path(yunet_path)
        if yp.is_file() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(yp), "", self.detect_size, float(score_threshold), float(nms_threshold), 5000
                )
                self.backend = "yunet"
                logger.info(f"FaceDetector initialized with YuNet ({yp.name}, input={self.detect_size})")
            except Exception as e:
                logger.warning(f"YuNet init failed ({e}); falling back to Haar cascade.")

        if self._yunet is None:
            hp = Path(haar_path)
            if not hp.is_file() or not hasattr(cv2, "CascadeClassifier"):
                raise FileNotFoundError(f"YuNet ({yp}) unavailable and CascadeClassifier unsupported.")
            self._haar = cv2.CascadeClassifier(str(hp))
            if self._haar.empty():
                raise FileNotFoundError(f"Failed to load Haar cascade: {hp}")
            self.backend = "haar"
            logger.info(f"FaceDetector initialized with Haar cascade ({hp.name})")

    def detect(self, bgr: np.ndarray) -> list[FaceDetection]:
        if bgr is None or bgr.size == 0:
            return []
        fh, fw = bgr.shape[:2]

        if self._yunet is not None:
            dw, dh = self.detect_size
            resized = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_LINEAR) if (fw != dw or fh != dh) else bgr
            self._yunet.setInputSize((dw, dh))
            _, raw = self._yunet.detect(resized)
            if raw is None or len(raw) == 0:
                return []
            sx = fw / float(dw)
            sy = fh / float(dh)
            out: list[FaceDetection] = []
            for row in raw:
                x, y, w, h = row[0] * sx, row[1] * sy, row[2] * sx, row[3] * sy
                lm = row[4:14].reshape(5, 2).copy()
                lm[:, 0] *= sx
                lm[:, 1] *= sy
                out.append(FaceDetection(float(x), float(y), float(w), float(h), float(row[14]), lm))
            return out

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(rects) == 0:
            return []
        return [FaceDetection(float(x), float(y), float(w), float(h), 1.0, None) for (x, y, w, h) in rects]


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FaceTracker:
    """
    Temporal IoU + centroid face tracker with EMA box smoothing.
    Prevents single-frame flicker and keeps persistent track IDs across frames.
    """

    def __init__(self, iou_thresh: float = 0.25, max_missed: int = 8, ema_alpha: float = 0.55) -> None:
        self.iou_thresh = float(iou_thresh)
        self.max_missed = int(max_missed)
        self.ema_alpha = float(ema_alpha)
        self._next_id = 1
        self._tracks: list[TrackedFace] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[FaceDetection]) -> list[TrackedFace]:
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Greedy IoU matching (highest IoU pairs first)
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            t_box = (tr.x, tr.y, tr.w, tr.h)
            for di, det in enumerate(detections):
                score = _iou(t_box, (det.x, det.y, det.w, det.h))
                if score >= self.iou_thresh:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda item: -item[0])

        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            tr = self._tracks[ti]
            det = detections[di]
            a = self.ema_alpha
            tr.x = a * det.x + (1.0 - a) * tr.x
            tr.y = a * det.y + (1.0 - a) * tr.y
            tr.w = a * det.w + (1.0 - a) * tr.w
            tr.h = a * det.h + (1.0 - a) * tr.h
            tr.score = det.score
            tr.landmarks = det.landmarks
            tr.age += 1
            tr.missed = 0

        # Coast unmatched tracks up to max_missed
        surviving: list[TrackedFace] = []
        for ti, tr in enumerate(self._tracks):
            if ti in matched_tracks:
                surviving.append(tr)
            else:
                tr.missed += 1
                if tr.missed <= self.max_missed:
                    surviving.append(tr)

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            surviving.append(
                TrackedFace(
                    track_id=self._next_id,
                    x=det.x,
                    y=det.y,
                    w=det.w,
                    h=det.h,
                    score=det.score,
                    age=1,
                    missed=0,
                    landmarks=det.landmarks,
                )
            )
            self._next_id += 1

        self._tracks = surviving
        return list(self._tracks)
