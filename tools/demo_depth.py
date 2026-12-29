#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Orbbec Femto Bolt depth stream visualizer.

Validates sensor connectivity and displays live depth data.
Use this to verify the sensor works before running the full pipeline.

Usage:
    python tools/demo_depth.py                      # Live Femto Bolt depth view
    python tools/demo_depth.py --colormap JET        # Change colormap
    python tools/demo_depth.py --show-height         # Show height-from-floor overlay
    python tools/demo_depth.py --save-frame          # Save one frame to disk

Controls:
    Q / ESC  — Quit
    S        — Save current frame as PNG
    H        — Toggle height-from-floor overlay
    C        — Cycle colormaps (JET, BONE, HOT, RAINBOW)
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

COLORMAP_NAMES = ["JET", "BONE", "HOT", "RAINBOW"]


def parse_args():
    parser = argparse.ArgumentParser(description="Orbbec Femto Bolt Depth Stream Viewer")
    parser.add_argument("--colormap", default="JET", choices=COLORMAP_NAMES,
                        help="Initial colormap (default: JET)")
    parser.add_argument("--show-height", action="store_true",
                        help="Show height-from-floor overlay")
    parser.add_argument("--floor-distance", type=int, default=2800,
                        help="Floor-to-sensor distance in mm (default: 2800)")
    parser.add_argument("--save-frame", action="store_true",
                        help="Save one frame and exit")
    return parser.parse_args()


def main():
    args = parse_args()

    import cv2
    import numpy as np

    colormaps = {
        "JET": cv2.COLORMAP_JET,
        "BONE": cv2.COLORMAP_BONE,
        "HOT": cv2.COLORMAP_HOT,
        "RAINBOW": cv2.COLORMAP_RAINBOW,
    }

    from src.config_loader import ConfigLoader
    from src.sensor import FemtoBoltSensor

    # Load config (for sensor params)
    try:
        config = ConfigLoader("etc/config.json")
        sensor = FemtoBoltSensor(config.sensor)
    except FileNotFoundError:
        # Run without config file — use defaults
        from src.config_loader import DotDict
        sensor_cfg = DotDict({
            "depth_resolution": [640, 576],
            "depth_fps": 30,
            "color_resolution": [1280, 960],
            "color_fps": 30,
            "floor_distance_mm": args.floor_distance,
            "reconnect_attempts": 3,
            "reconnect_delay_sec": 2,
        })
        sensor = FemtoBoltSensor(sensor_cfg)

    print("Connecting to Orbbec Femto Bolt...")
    sensor.connect()
    print("Connected! Press Q to quit, S to save frame, H to toggle height.")

    colormap_idx = COLORMAP_NAMES.index(args.colormap)
    show_height = args.show_height
    floor_dist = args.floor_distance
    frame_count = 0
    fps_timer = time.time()
    fps = 0.0

    try:
        while True:
            depth_frame, color_frame = sensor.get_frames()

            if depth_frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1

            # FPS calculation
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_timer = time.time()

            # Colorize depth
            cmap = colormaps[COLORMAP_NAMES[colormap_idx]]
            depth_clipped = np.clip(depth_frame.astype(float), 300, 4000)
            depth_norm = ((depth_clipped - 300) / 3700 * 255).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_norm, cmap)
            depth_colored[depth_frame == 0] = [0, 0, 0]

            # Height overlay
            if show_height:
                height_map = sensor.get_height_map(depth_frame)
                if height_map is not None:
                    # Draw height values at grid points
                    h, w = height_map.shape
                    for gy in range(40, h, 80):
                        for gx in range(40, w, 80):
                            height_val = height_map[gy, gx]
                            if height_val > 0:
                                text = f"{int(height_val)}"
                                cv2.putText(depth_colored, text, (gx - 15, gy + 5),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            # HUD
            cv2.putText(depth_colored, f"Colormap: {COLORMAP_NAMES[colormap_idx]}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(depth_colored, f"FPS: {fps:.1f}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if show_height:
                cv2.putText(depth_colored, f"Height mode (floor={floor_dist}mm)", (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # Show depth stats at cursor position (center of frame)
            ch, cw = depth_frame.shape
            center_depth = depth_frame[ch // 2, cw // 2]
            cv2.putText(depth_colored, f"Center: {center_depth}mm", (10, ch - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Orbbec Femto Bolt - Depth", depth_colored)

            # Show color if available
            if color_frame is not None:
                cv2.imshow("Orbbec Femto Bolt - Color", color_frame)

            # Save frame mode
            if args.save_frame:
                cv2.imwrite("depth_frame.png", depth_colored)
                if color_frame is not None:
                    cv2.imwrite("color_frame.png", color_frame)
                print("Frames saved: depth_frame.png, color_frame.png")
                break

            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("s"):
                fname = f"depth_{int(time.time())}.png"
                cv2.imwrite(fname, depth_colored)
                print(f"Saved: {fname}")
            elif key == ord("h"):
                show_height = not show_height
                print(f"Height overlay: {'ON' if show_height else 'OFF'}")
            elif key == ord("c"):
                colormap_idx = (colormap_idx + 1) % len(COLORMAP_NAMES)
                print(f"Colormap: {COLORMAP_NAMES[colormap_idx]}")

    finally:
        sensor.disconnect()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
