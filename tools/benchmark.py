#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FPS and latency benchmark for the People Counter pipeline.

Measures:
- YOLOX inference time (ms)
- Tracker update time (ms)
- Counter update time (ms)
- End-to-end pipeline FPS
- GPU memory usage (if CUDA)

Usage:
    python tools/benchmark.py                       # 100-frame test
    python tools/benchmark.py --frames 500          # Custom frame count
    python tools/benchmark.py --warmup 50           # Warmup frames
    python tools/benchmark.py --source video.mp4    # From video file
"""

import argparse
import sys
import os
import time



project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
os.chdir(project_root)


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline Benchmark")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to benchmark")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup frames (excluded from timing)")
    parser.add_argument("--source", default=None, help="Video file (or uses synthetic frames)")
    parser.add_argument("--config", default="etc/config.json", help="Config file path")
    return parser.parse_args()


def main():
    args = parse_args()

    import cv2
    import numpy as np

    from src.config_loader import ConfigLoader
    from src.yolox_detector import YOLOXDetector
    from src.tracker import ByteTracker

    # Load config
    config = ConfigLoader(args.config)

    # Init detector
    print("Loading YOLOX model...")
    detector = YOLOXDetector(config.detector, config.get("depth_filter", {}))
    detector.load_model(str(config.project_root))

    # Init tracker
    trk_cfg = config.tracking
    tracker = ByteTracker(
        track_thresh=trk_cfg.get("track_thresh", 0.45),
        track_buffer=trk_cfg.get("track_buffer", trk_cfg.get("max_age", 30)),
        match_thresh=trk_cfg.get("match_thresh", trk_cfg.get("iou_threshold", 0.8)),
        low_thresh=trk_cfg.get("low_thresh", 0.1),
    )

    # Get frames
    if args.source:
        cap = cv2.VideoCapture(args.source)
        frames = []
        while len(frames) < args.frames + args.warmup:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret:
                    break
            frames.append(frame)
        cap.release()
        print(f"Loaded {len(frames)} frames from {args.source}")
    else:
        # Synthetic frames (random noise — tests pure computation speed)
        print("Using synthetic 640x480 frames (no video source specified)")
        frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                  for _ in range(args.frames + args.warmup)]

    total_frames = min(len(frames), args.frames + args.warmup)

    # Benchmark
    detect_times = []
    track_times = []
    total_times = []

    print(f"\nBenchmarking {args.frames} frames (+ {args.warmup} warmup)...")
    print("-" * 50)

    for i in range(total_frames):
        frame = frames[i]
        is_warmup = i < args.warmup

        t_total_start = time.perf_counter()

        # Detection
        t_detect_start = time.perf_counter()
        detections = detector.detect(frame)
        t_detect = (time.perf_counter() - t_detect_start) * 1000

        # Tracking
        t_track_start = time.perf_counter()
        tracks = tracker.update(detections)
        t_track = (time.perf_counter() - t_track_start) * 1000

        t_total = (time.perf_counter() - t_total_start) * 1000

        if not is_warmup:
            detect_times.append(t_detect)
            track_times.append(t_track)
            total_times.append(t_total)

        # Progress
        if (i + 1) % 20 == 0 or i == total_frames - 1:
            status = "warmup" if is_warmup else "bench"
            print(f"  [{status}] Frame {i+1}/{total_frames} — "
                  f"detect: {t_detect:.1f}ms, track: {t_track:.1f}ms, "
                  f"total: {t_total:.1f}ms, dets: {len(detections)}, tracks: {len(tracks)}")

    # Results
    if not detect_times:
        print("No benchmark frames collected!")
        return

    detect_arr = np.array(detect_times)
    track_arr = np.array(track_times)
    total_arr = np.array(total_times)

    print("\n" + "=" * 50)
    print("BENCHMARK RESULTS")
    print("=" * 50)
    print(f"Frames benchmarked: {len(total_times)}")
    print(f"Input size: {config.detector.get('input_size', [416, 416])}")
    print(f"Device: {config.detector.get('device', 'cpu')}")
    print()

    print(f"{'Component':<20} {'Mean':>8} {'Median':>8} {'P95':>8} {'Min':>8} {'Max':>8}")
    print("-" * 60)
    for name, arr in [("YOLOX Detect", detect_arr), ("ByteTrack", track_arr), ("Total", total_arr)]:
        print(f"{name:<20} {np.mean(arr):>7.1f}ms {np.median(arr):>7.1f}ms "
              f"{np.percentile(arr, 95):>7.1f}ms {np.min(arr):>7.1f}ms {np.max(arr):>7.1f}ms")

    avg_fps = 1000.0 / np.mean(total_arr)
    min_fps = 1000.0 / np.max(total_arr)
    max_fps = 1000.0 / np.min(total_arr)

    print()
    print(f"FPS: {avg_fps:.1f} avg / {min_fps:.1f} min / {max_fps:.1f} max")
    print()

    # GPU info
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            mem = torch.cuda.memory_allocated(0) / 1024 / 1024
            print(f"GPU Memory Used: {mem:.1f} MB")
    except ImportError:
        pass

    # Verdict
    if avg_fps >= 30:
        print("✅ PASS — Real-time (≥30 FPS)")
    elif avg_fps >= 15:
        print("⚠️  MARGINAL — Usable but not real-time (15-30 FPS)")
    else:
        print("❌ FAIL — Too slow (<15 FPS). Consider: GPU, smaller model, or lower resolution.")


if __name__ == "__main__":
    main()
