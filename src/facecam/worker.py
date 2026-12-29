#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Background worker thread for Hikvision RTSP Face Looking + ICAO capture.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from src.sensor import RTSPSensor
from .detector import FaceDetector, FaceTracker, TrackedFace
from .icao import ICAOChecker, ICAOResult

logger = logging.getLogger(__name__)


class FaceCamWorker:
    """Runs RTSPSensor + YuNet FaceDetector + FaceTracker on a dedicated thread."""

    def __init__(
        self,
        rtsp_url: str = "rtsp://admin:Password12345@192.168.1.64:554/Streaming/Channels/102",
        output_resolution: tuple[int, int] = (640, 480),
        save_dir: str = "log/face_captures",
        target_fps: float = 15.0,
    ) -> None:
        self.rtsp_url = rtsp_url
        self.output_resolution = output_resolution
        self.save_dir = save_dir
        self.target_fps = max(1.0, float(target_fps))

        self.frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self.stats_queue: queue.Queue = queue.Queue(maxsize=1)

        self._sensor = RTSPSensor({
            "url": rtsp_url,
            "output_resolution": list(output_resolution),
            "reconnect_attempts": 3,
            "reconnect_delay_sec": 2,
        })
        self._detector = FaceDetector()
        self._tracker = FaceTracker(iou_thresh=0.25, max_missed=8, ema_alpha=0.55)
        self._icao = ICAOChecker()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._save_on_change = False
        self._last_saved_ids: set[int] = set()
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_tracks: list[TrackedFace] = []
        self.status_text = "Stopped"

    @property
    def is_running(self) -> bool:
        return self._running

    def set_save_on_change(self, enabled: bool) -> None:
        self._save_on_change = bool(enabled)

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._tracker.reset()
        self._running = True
        self.status_text = "Connecting..."
        self._thread = threading.Thread(target=self._run, name="FaceCamWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._running = False
        self.status_text = "Stopped"

    def capture_icao(self) -> Optional[ICAOResult]:
        """Evaluate ICAO on the largest currently tracked face."""
        with self._lock:
            bgr = None if self._latest_bgr is None else self._latest_bgr.copy()
            tracks = list(self._latest_tracks)
        if bgr is None or not tracks:
            return None
        largest = max(tracks, key=lambda t: t.w * t.h)
        res = self._icao.evaluate(bgr, largest)
        if res.crop_bgr is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.save_dir, f"icao_{ts}_id{largest.track_id}.jpg")
            cv2.imwrite(path, res.crop_bgr)
        return res

    def _push_latest(self, q: queue.Queue, item) -> None:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass

    def _run(self) -> None:
        try:
            self._sensor.connect()
            self.status_text = f"Live ({self._detector.backend})"
        except Exception as e:
            logger.error(f"FaceCamWorker connect failed: {e}")
            self.status_text = f"Error: {e}"
            self._push_latest(self.stats_queue, {
                "faces": 0, "fps": 0.0, "latency_ms": 0.0,
                "backend": self._detector.backend, "status": self.status_text,
            })
            self._running = False
            return

        fps_ema = 0.0
        frame_interval = 1.0 / self.target_fps
        last_infer_at = 0.0
        try:
            while not self._stop_event.is_set():
                now = time.perf_counter()
                if now - last_infer_at < frame_interval:
                    # Keep draining RTSP buffer without decoding/running YuNet
                    self._sensor.grab_frame()
                    self._stop_event.wait(0.01)
                    continue

                t0 = now
                last_infer_at = now
                _, bgr = self._sensor.get_frames(with_depth=False)
                if bgr is None:
                    self._stop_event.wait(0.05)
                    continue

                dets = self._detector.detect(bgr)
                tracks = self._tracker.update(dets)

                with self._lock:
                    self._latest_bgr = bgr
                    self._latest_tracks = tracks

                if self._save_on_change:
                    self._maybe_save_new_faces(bgr, tracks)

                vis = self._draw_faces(bgr, tracks)
                rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)

                proc_dt = time.perf_counter() - t0
                inst_fps = 1.0 / max(1e-6, proc_dt)
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                self._push_latest(self.frame_queue, rgb)
                self._push_latest(self.stats_queue, {
                    "faces": len(tracks),
                    "fps": min(self.target_fps, fps_ema),
                    "latency_ms": proc_dt * 1000.0,
                    "backend": self._detector.backend,
                    "status": self.status_text,
                })
        finally:
            self._sensor.disconnect()
            self._running = False

    def _maybe_save_new_faces(self, bgr: np.ndarray, tracks: list[TrackedFace]) -> None:
        fh, fw = bgr.shape[:2]
        active_ids = {t.track_id for t in tracks if t.missed == 0 and t.age >= 2}
        new_ids = active_ids - self._last_saved_ids
        if new_ids:
            os.makedirs(self.save_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            for t in tracks:
                if t.track_id in new_ids:
                    x, y, w, h = t.rect
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(fw, x + w), min(fh, y + h)
                    if x2 > x1 and y2 > y1:
                        cv2.imwrite(
                            os.path.join(self.save_dir, f"face_{ts}_id{t.track_id}.jpg"),
                            bgr[y1:y2, x1:x2],
                        )
        self._last_saved_ids |= active_ids

    @staticmethod
    def _draw_faces(bgr: np.ndarray, tracks: list[TrackedFace]) -> np.ndarray:
        out = bgr.copy()
        for t in tracks:
            x, y, w, h = t.rect
            color = (0, 220, 120) if t.missed == 0 else (0, 180, 255)
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            label = f"ID {t.track_id} ({t.score:.2f})"
            cv2.putText(out, label, (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if t.landmarks is not None and t.missed == 0:
                for lx, ly in t.landmarks:
                    cv2.circle(out, (int(lx), int(ly)), 2, (255, 220, 0), -1)
        return out
