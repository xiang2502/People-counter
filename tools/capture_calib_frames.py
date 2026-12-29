#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Capture real RGB calibration frames from the Orbbec Femto Bolt (or a video)
for Hailo DFC INT8 quantization.

Opens ONLY the color stream on the Femto Bolt (no depth engine / EGL needed,
so it works even without /dev/dri/renderD128 access).

Frames are saved letterboxed with pad=114 in BGR uint8 (0..255), matching
YOLOX ValTransform(legacy=False).

Usage:
    .venv/bin/python tools/capture_calib_frames.py --count 100 --out calib_images
    .venv/bin/python tools/capture_calib_frames.py --source video.mp4 --count 100
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import ConfigLoader
from src.sensor import FemtoBoltSensor, FileSensor


class ColorOnlyFemtoSensor(FemtoBoltSensor):
    """Femto Bolt wrapper that opens only the RGB stream (skips EGL depth engine)."""

    def connect(self):
        import pyorbbecsdk as ob

        self._ob = ob
        self._closed = False
        self._pipeline = ob.Pipeline()
        self._config = ob.Config()
        color_profiles = self._pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        color_profile = self._pick_profile(color_profiles, "color")
        self._config.enable_stream(color_profile)
        self._align = None
        self._pipeline.start(self._config)
        self._connected = True
        print(
            f"Color stream: {color_profile.get_width()}x{color_profile.get_height()} "
            f"@ {color_profile.get_fps()}fps ({color_profile.get_format()})"
        )

    def get_color(self):
        frameset = self._pipeline.wait_for_frames(1000)
        if frameset is None:
            return None
        color = frameset.get_color_frame()
        if color is None:
            return None
        img = self._convert_color_format(color)
        if img is not None and self._output_size and img.shape[1::-1] != self._output_size:
            img = cv2.resize(img, self._output_size, interpolation=cv2.INTER_AREA)
        return img


def letterbox_bgr(img, height, width, pad=114):
    """Top-left letterbox identical to yolox.data.data_augment.preproc."""
    out = np.full((height, width, 3), pad, dtype=np.uint8)
    r = min(height / img.shape[0], width / img.shape[1])
    new_w, new_h = int(img.shape[1] * r), int(img.shape[0] * r)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out[:new_h, :new_w] = resized
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Capture calibration frames for Hailo DFC INT8 quantization")
    p.add_argument("--config", default="etc/config.json", help="Path to config.json")
    p.add_argument("--source", default=None, help="Optional video file instead of live camera")
    p.add_argument("--out", default="calib_images", help="Output directory for .png frames")
    p.add_argument("--count", type=int, default=100, help="Number of frames to capture")
    p.add_argument("--interval", type=float, default=0.3, help="Seconds between captured frames")
    p.add_argument("--height", type=int, default=480, help="Target ONNX input height")
    p.add_argument("--width", type=int, default=640, help="Target ONNX input width")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = ConfigLoader(args.config)

    if args.source:
        sensor = FileSensor(args.source, loop=False)
    else:
        sensor = ColorOnlyFemtoSensor(cfg.sensor)
    sensor.connect()

    saved = 0
    last_t = 0.0
    print(f"Capturing {args.count} frames ({args.width}x{args.height}, BGR 0..255) to {args.out}/ ...")
    print("Walk in and out of the gate under normal lighting for best INT8 accuracy.")
    try:
        while saved < args.count:
            color = sensor.get_frames()[1] if args.source else sensor.get_color()
            if color is None:
                if args.source:
                    break
                time.sleep(0.01)
                continue
            now = time.time()
            if now - last_t < args.interval:
                continue
            last_t = now
            frame = letterbox_bgr(color, args.height, args.width)
            path = os.path.join(args.out, f"calib_{saved:04d}.png")
            cv2.imwrite(path, frame)
            saved += 1
            if saved % 10 == 0 or saved == args.count:
                print(f"  saved {saved}/{args.count}")
    finally:
        sensor.disconnect()

    print(f"Done. Saved {saved} frames to {args.out}/")


if __name__ == "__main__":
    main()
