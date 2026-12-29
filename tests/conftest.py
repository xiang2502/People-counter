"""Shared fixtures for the People Counter test suite."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import ConfigLoader  # noqa: E402


@pytest.fixture(scope="session")
def config():
    """The real etc/config.json, as shipped."""
    return ConfigLoader(str(PROJECT_ROOT / "etc" / "config.json"))


@pytest.fixture(scope="session")
def weights_path(config):
    """Path to the configured weights; skips if the (gitignored) file is absent."""
    path = PROJECT_ROOT / config.detector["weights"]
    if not path.exists():
        pytest.skip(f"Weights not present: {path} (gitignored, copy it into weights/)")
    return path


@pytest.fixture(scope="session")
def loaded_detector(config, weights_path):
    """A YOLOXDetector loaded once for the whole session (loading is slow)."""
    from src.yolox_detector import YOLOXDetector

    detector = YOLOXDetector(config.detector, None)
    detector.load_model(str(PROJECT_ROOT))
    return detector


@pytest.fixture
def synthetic_video(tmp_path):
    """A short 640x480 video with a dark blob moving top-to-bottom."""
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 480))
    assert writer.isOpened(), "OpenCV cannot write test video"
    for i in range(20):
        frame = np.full((480, 640, 3), 200, dtype=np.uint8)
        cy = 60 + i * 18
        cv2.circle(frame, (320, cy), 40, (30, 30, 30), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def replay_config(tmp_path, synthetic_video):
    """Config pointing at the synthetic video, logging into tmp_path, GUI off."""
    cfg = ConfigLoader(str(PROJECT_ROOT / "etc" / "config.json"))
    if not (PROJECT_ROOT / cfg.detector["weights"]).exists():
        pytest.skip("Weights not present")
    cfg.sensor["type"] = "file"
    cfg.sensor["source"] = str(synthetic_video)
    cfg.logging["dir"] = str(tmp_path / "log")
    cfg.gui["enabled"] = False

    # Own zones file: tests must not depend on (or be able to modify) the operator's etc/zones.json
    zones = {
        "gate_01": {
            "frame_size": [640, 480],
            "counting_line": {"start": [120, 240], "end": [520, 240], "direction_in": "top_to_bottom"},
            "roi_zone": {"polygon": [[80, 60], [560, 60], [560, 420], [80, 420]], "max_occupancy": 2},
        }
    }
    zones_path = tmp_path / "zones.json"
    zones_path.write_text(json.dumps(zones))
    cfg.counting["zones_file"] = str(zones_path)
    # Never pick up the operator's etc/calibration.json
    cfg["calibration"] = {**cfg.get("calibration", {}), "file": str(tmp_path / "calibration.json")}
    cfg["depth_analysis"] = {**cfg.get("depth_analysis", {}), "background_file": str(tmp_path / "bg.npz")}
    return cfg
