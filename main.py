#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entry point for People Counter E-Gates.

Usage:
    # 1. Commissioning Mode (CustomTkinter Desktop GUI with live viewer):
    python main.py
    python main.py --config etc/config.json
    python main.py --source video.mp4
    python main.py --source videos/ --no-gui   # every video in a folder, prints a summary
    python main.py --draw-zones        # draw/edit ROI + counting line first

    # 2. Production Mode (Headless background service, low overhead):
    python main.py --no-gui
    python main.py --no-gui --no-window
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser(
        description="People Counter E-Gates — YOLOX + Orbbec Femto Bolt + ByteTrack"
    )
    parser.add_argument(
        "--config", default="etc/config.json",
        help="Path to JSON config file (default: etc/config.json)"
    )
    parser.add_argument(
        "--source", default=None,
        help="Video file, folder of videos, or RGB + depth recording to replay instead of the "
             "camera (GUI: or click 'Add Video')"
    )
    parser.add_argument(
        "--record", action="store_true",
        help="Record the live camera as RGB + depth from the start (GUI: or click 'Record')"
    )
    parser.add_argument(
        "--loop", action="store_true",
        help="Loop the replay video(s) instead of stopping at the end"
    )
    parser.add_argument(
        "--no-gui", action="store_true",
        help="Run in headless production mode without the CustomTkinter GUI"
    )
    parser.add_argument(
        "--no-window", action="store_true",
        help="Disable OpenCV debug window in headless mode"
    )
    parser.add_argument(
        "--draw-zones", action="store_true",
        help="Open the zone editor (ROI + counting line) before starting; saved to zones_file"
    )
    parser.add_argument(
        "--device", default=None,
        help="Override detection device (cpu, cuda:0)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from src.config_loader import ConfigLoader

    # Load JSON config
    config = ConfigLoader(args.config)

    # Apply CLI overrides
    if args.source:
        if args.source.startswith("rtsp://"):
            config.sensor["type"] = "rtsp"
        else:
            config.sensor["type"] = "file"
        config.sensor["source"] = args.source
    config.sensor["loop"] = args.loop

    if args.device:
        config.detector["device"] = args.device

    if args.draw_zones:
        from tools.define_zones import draw_zones
        draw_zones(config, source=args.source)

    # Determine execution mode: Commissioning GUI vs Production Headless
    gui_enabled = not args.no_gui and config.get("gui", {}).get("enabled", True)

    if gui_enabled:
        try:
            from src.gui import PeopleCounterApp
            app = PeopleCounterApp(config)
            if args.record:
                app.pipeline.start_recording()
            app.mainloop()
            return
        except ImportError as e:
            print(f"[WARNING] CustomTkinter GUI unavailable ({e}). Falling back to headless mode.")

    # Headless Production Service
    from src.pipeline import Pipeline
    pipeline = Pipeline(config)
    pipeline.exit_on_finish = True  # headless replay ends with the videos (and prints a summary)
    if args.record:
        pipeline.start_recording()
    pipeline.run(show_window=not args.no_window)


if __name__ == "__main__":
    main()
