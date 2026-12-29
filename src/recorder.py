#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RGB + depth recording of the live camera, for replaying real gate traffic offline.

A recording is a folder:

    recordings/rec_20260929_153000/
        color.mp4            color frames
        depth/000000.png     depth per frame, 16-bit PNG in mm (lossless)
        meta.json            format, frame count, camera intrinsics, timestamps
        calibration.json     floor calibration in use while recording (if any)
        background.npz       empty-gate depth in use while recording (if any)

Replay it with Add Video (pick its color.mp4) or `main.py --source recordings/rec_...`:
the FileSensor then returns the real depth, so fusion, depth analysis and the
depth height filter run exactly as on the live camera.
"""

import dataclasses
import json
import logging
import os
import shutil
import time
from datetime import datetime

import cv2
import numpy as np

logger = logging.getLogger(__name__)

FORMAT = "rgbd-v1"


def is_recording(path):
    """True for a recording folder, or the color.mp4 inside one."""
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    return os.path.isfile(os.path.join(folder, "meta.json")) and os.path.isdir(os.path.join(folder, "depth"))


def load_meta(folder):
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


class DepthRecorder:
    def __init__(self, root, fps=15.0, intrinsics=None, calibration_path=None, background_path=None):
        """Starts a new recording folder under root."""
        from src.utils import restore_sudo_owner

        self._restore_owner = restore_sudo_owner
        self.folder = os.path.join(root, datetime.now().strftime("rec_%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.folder, "depth"), exist_ok=True)
        restore_sudo_owner(root)
        self.fps = float(fps)
        self.intrinsics = intrinsics
        self.frames = 0
        self.started = time.time()
        self._timestamps = []
        self._writer = None
        for src, name in ((calibration_path, "calibration.json"), (background_path, "background.npz")):
            if src and os.path.isfile(src):
                shutil.copyfile(src, os.path.join(self.folder, name))
        self._write_meta()  # replayable even if the app stops without close()
        logger.info(f"Recording RGB + depth to {self.folder}")

    @property
    def seconds(self):
        return time.time() - self.started

    def write(self, color_bgr, depth_mm):
        if self._writer is None:
            h, w = color_bgr.shape[:2]
            self._writer = cv2.VideoWriter(os.path.join(self.folder, "color.mp4"),
                                           cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._writer.write(color_bgr)
        depth = np.zeros(color_bgr.shape[:2], np.uint16) if depth_mm is None else \
            np.clip(np.nan_to_num(depth_mm), 0, 65535).astype(np.uint16)
        cv2.imwrite(os.path.join(self.folder, "depth", f"{self.frames:06d}.png"), depth)
        self._timestamps.append(round(time.time() - self.started, 3))
        self.frames += 1

    def close(self):
        """Finish the files; returns the recording folder."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        meta = self._write_meta()
        for dirpath, _, files in os.walk(self.folder):
            self._restore_owner(dirpath)
            for name in files:
                self._restore_owner(os.path.join(dirpath, name))
        logger.info(f"Recording saved: {self.folder} ({self.frames} frames, {meta['seconds']} s)")
        return self.folder

    def _write_meta(self):
        meta = {
            "format": FORMAT,
            "created": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
            "frames": self.frames,
            "seconds": round(self.seconds, 1),
            "intrinsics": dataclasses.asdict(self.intrinsics) if self.intrinsics is not None else None,
            "timestamps": self._timestamps,
        }
        with open(os.path.join(self.folder, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        return meta
