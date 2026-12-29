"""The configured exp file and weights belong together, and the detector runs."""

import numpy as np
import pytest
import torch

from tests.conftest import PROJECT_ROOT


def _load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("model", ckpt)


def test_weights_match_exp_exactly(config, weights_path):
    from yolox.exp import get_exp

    exp = get_exp(str(PROJECT_ROOT / config.detector["exp_file"]), None)
    model_state = exp.get_model().state_dict()
    ckpt_state = _load_state_dict(weights_path)

    mismatched = [k for k, v in ckpt_state.items()
                  if k in model_state and v.shape != model_state[k].shape]
    missing = [k for k in model_state if k not in ckpt_state]
    unexpected = [k for k in ckpt_state if k not in model_state]

    assert not mismatched, f"Shape mismatches: {mismatched[:5]}"
    assert not missing, f"Missing in checkpoint: {missing[:5]}"
    assert not unexpected, f"Unexpected in checkpoint: {unexpected[:5]}"


def test_detector_rejects_mismatched_exp(config, weights_path):
    """The loader must fail loudly rather than run with random layers."""
    from src.yolox_detector import YOLOXDetector

    wrong_cfg = dict(config.detector)
    wrong_cfg["exp_file"] = "model/people_counter_exp.py"  # YOLOX-Tiny, width 0.375
    detector = YOLOXDetector(wrong_cfg, None)
    with pytest.raises(RuntimeError, match="do not match"):
        detector.load_model(str(PROJECT_ROOT))


def test_torchvision_nms_available():
    """Catches torch/torchvision version mismatches in the environment."""
    from torchvision.ops import nms

    keep = nms(torch.tensor([[0., 0., 10., 10.], [1., 1., 10., 10.]]),
               torch.tensor([0.9, 0.8]), 0.5)
    assert keep.tolist() == [0]


def test_detect_blank_frame_returns_list(loaded_detector):
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    detections = loaded_detector.detect(frame)
    assert isinstance(detections, list)


def test_detect_none_frame(loaded_detector):
    assert loaded_detector.detect(None) == []


def test_detections_are_within_frame(loaded_detector):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for det in loaded_detector.detect(frame):
        assert 0 <= det.x1 <= det.x2 <= 640
        assert 0 <= det.y1 <= det.y2 <= 480
        assert 0.0 <= det.score <= 1.0
