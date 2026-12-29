#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compile weights/kepala_version_4_hailo.onnx to a Hailo-8 .hef binary using
the Hailo Dataflow Compiler (DFC >= v3.32.0 for Python 3.12).

Note: Hailo DFC must be downloaded from https://hailo.ai/developer-zone/software-downloads/
and installed in your environment (typically a separate Linux/WSL2 PC with 16-32 GB RAM).

Usage:
    python tools/compile_hailo.py \
        --onnx weights/kepala_version_4_hailo.onnx \
        --calib-dir calib_images \
        --output weights/kepala_version_4.hef \
        --hw-arch hailo8
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

OUTPUT_NAMES = [
    "reg_s8", "obj_s8", "cls_s8",
    "reg_s16", "obj_s16", "cls_s16",
    "reg_s32", "obj_s32", "cls_s32",
]


def load_calib_dataset(calib_dir, height, width, max_images=100):
    paths = sorted(
        glob.glob(os.path.join(calib_dir, "*.png"))
        + glob.glob(os.path.join(calib_dir, "*.jpg"))
        + glob.glob(os.path.join(calib_dir, "*.jpeg"))
    )[:max_images]
    if not paths:
        raise FileNotFoundError(
            f"No .png/.jpg calibration images found in '{calib_dir}'. "
            "Run tools/capture_calib_frames.py first."
        )
    batch = np.empty((len(paths), height, width, 3), dtype=np.float32)
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            raise RuntimeError(f"Failed to read calibration image: {p}")
        if img.shape[0] != height or img.shape[1] != width:
            canvas = np.full((height, width, 3), 114, dtype=np.uint8)
            r = min(height / img.shape[0], width / img.shape[1])
            nw, nh = int(img.shape[1] * r), int(img.shape[0] * r)
            canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            img = canvas
        # Keep BGR [0..255] float32 to match yolox.data.data_augment.ValTransform(legacy=False)
        batch[i] = img.astype(np.float32)
    print(f"Loaded {len(batch)} calibration images (shape={batch.shape}, BGR 0..255 float32).")
    return batch


def parse_args():
    p = argparse.ArgumentParser(description="Compile YOLOX ONNX to Hailo HEF")
    p.add_argument("--onnx", default="weights/kepala_version_4_hailo.onnx", help="Input ONNX path")
    p.add_argument("--calib-dir", default="calib_images", help="Folder of calibration images")
    p.add_argument("--output", default="weights/kepala_version_4.hef", help="Output HEF path")
    p.add_argument("--har", default=None, help="Optional intermediate HAR path")
    p.add_argument("--hw-arch", default="hailo8", help="Target Hailo arch (hailo8, hailo8l)")
    p.add_argument("--height", type=int, default=480, help="ONNX input height")
    p.add_argument("--width", type=int, default=640, help="ONNX input width")
    p.add_argument("--calib-count", type=int, default=100, help="Max calibration images")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        from hailo_sdk_client import ClientRunner
    except ImportError as e:
        print(
            "ERROR: hailo_sdk_client (Hailo Dataflow Compiler) is not installed.\n"
            "Download hailo_dataflow_compiler (>= v3.32.0 for Python 3.12) from:\n"
            "  https://hailo.ai/developer-zone/software-downloads/\n"
            "and install with: pip install hailo_dataflow_compiler-*.whl",
            file=sys.stderr,
        )
        raise SystemExit(1) from e

    calib_data = load_calib_dataset(args.calib_dir, args.height, args.width, args.calib_count)

    model_name = os.path.splitext(os.path.basename(args.output))[0]
    runner = ClientRunner(hw_arch=args.hw_arch)

    print(f"[1/3] Parsing ONNX model: {args.onnx}")
    runner.translate_onnx_model(
        args.onnx,
        model_name,
        start_node_names=["images"],
        end_node_names=OUTPUT_NAMES,
        net_input_shapes={"images": [1, 3, args.height, args.width]},
    )

    if args.har:
        os.makedirs(os.path.dirname(os.path.abspath(args.har)), exist_ok=True)
        runner.save_har(args.har)
        print(f"Saved parsed HAR: {args.har}")

    print("[2/3] Quantizing model (INT8) with calibration images...")
    # Input stays in BGR [0..255] matching ValTransform(legacy=False).
    runner.optimize(calib_data)

    print(f"[3/3] Compiling HEF for {args.hw_arch}...")
    hef = runner.compile()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(hef)
    print(f"Done! Wrote {args.output} ({len(hef) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
