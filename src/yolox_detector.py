#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOX head detector — primary detection engine for people counting.

Wraps the YOLOX Predictor for single-class head/person detection.
Detections are optionally filtered by depth (height-from-floor) to reject
non-human objects like bags, trolleys, and carts.

Architecture:
    Color frame → YOLOX inference → person bboxes → depth filter → confirmed heads

Usage:
    detector = YOLOXDetector(config)
    detector.load_model()
    detections = detector.detect(color_frame, depth_frame=None, height_map=None)
"""

import os
import sys
import time
import logging

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


def suppress_contained(detections, threshold=0.6):
    """
    Drop a box when at least `threshold` of the smaller of it and a more confident box lies
    in their overlap (intersection over the smaller area). One person, one box.
    """
    if not threshold or len(detections) < 2:
        return detections
    kept = []
    for d in sorted(detections, key=lambda d: -d.score):
        area = max(1e-6, d.w * d.h)
        duplicate = False
        for k in kept:
            ix = max(0.0, min(d.x2, k.x2) - max(d.x1, k.x1))
            iy = max(0.0, min(d.y2, k.y2) - max(d.y1, k.y1))
            if ix * iy / min(area, max(1e-6, k.w * k.h)) >= threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept


class Detection:
    """Single detection result from YOLOX."""

    __slots__ = ["x1", "y1", "x2", "y2", "score", "class_id", "height_mm", "ground_offset", "source"]

    def __init__(self, x1, y1, x2, y2, score, class_id=0, height_mm=None):
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.score = float(score)
        self.class_id = int(class_id)
        self.height_mm = height_mm  # Height from floor (if depth available)
        self.ground_offset = (0.0, 0.0)  # (dx, dy) from head centre to the floor point below it
        self.source = "yolox"  # "yolox", "depth" or "both" (see src/fusion.py)

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2.0

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    @property
    def bbox(self):
        return [self.x1, self.y1, self.x2, self.y2]

    def __repr__(self):
        h = f", height={self.height_mm}mm" if self.height_mm else ""
        return f"Detection(({self.x1:.0f},{self.y1:.0f})-({self.x2:.0f},{self.y2:.0f}), score={self.score:.2f}{h})"


class YOLOXDetector:
    """
    YOLOX-based head/person detector for overhead e-gate counting.

    This is the PRIMARY detection engine. It runs YOLOX inference on
    color frames and returns bounding boxes. When depth is available,
    detections are filtered by height-from-floor to reject non-human objects.
    """

    def __init__(self, detector_config, depth_filter_config=None):
        """
        Args:
            detector_config: DotDict with detector section from config.json
            depth_filter_config: DotDict with depth_filter section (optional)
        """
        self.config = detector_config
        self.depth_config = depth_filter_config

        # YOLOX params
        self.conf_threshold = detector_config.get("conf_threshold", 0.45)
        # When set (by the pipeline), also output boxes down to this score so ByteTrack's
        # low-confidence stage can keep flickering tracks alive
        self.min_output_conf = None
        self.nms_threshold = detector_config.get("nms_threshold", 0.45)
        # Boxes mostly inside (or around) a more confident box are the same person: a head box
        # inside a body box, a leg at the image edge, a whole-lane ghost box. NMS misses them
        # because their IoU is low. 0 = off.
        self.containment_threshold = detector_config.get("containment_threshold", 0.6)
        self.input_size = tuple(detector_config.get("input_size", [416, 416]))
        self.device = detector_config.get("device", "cpu")
        self.fp16 = detector_config.get("fp16", False)
        self.num_classes = detector_config.get("num_classes", 1)

        # Depth filter params
        self.depth_filter_enabled = False
        self.min_head_height = 1200
        self.max_head_height = 2100
        if depth_filter_config:
            self.depth_filter_enabled = depth_filter_config.get("enabled", True)
            self.min_head_height = depth_filter_config.get("min_head_height_mm", 1200)
            self.max_head_height = depth_filter_config.get("max_head_height_mm", 2100)

        # Model objects (initialized on load_model)
        self._model = None
        self._exp = None
        self._preproc = None
        self._openvino = None  # compiled model for Intel CPUs, when openvino is installed
        self._hailo_vdevice = None
        self._hailo_ng = None
        self._hailo_activation = None
        self._hailo_infer = None
        self._hailo_input_name = None
        self._hailo_input_buf = None
        self._hailo_output_map = None
        self._hailo_grids = {}
        self._hailo_root = None
        self._backend = "pytorch"  # "hailo" | "openvino" | "pytorch"

    def load_model(self, project_root=None):
        """
        Load YOLOX model from experiment file and weight checkpoint (or Hailo HEF).

        Args:
            project_root: Path to project root for resolving relative paths.
        """
        from yolox.exp import get_exp
        from yolox.data.data_augment import ValTransform
        from yolox.utils import fuse_model, get_model_info

        # Resolve paths
        root = project_root or os.getcwd()
        exp_file = os.path.join(root, self.config.get("exp_file", "model/people_counter_exp.py"))
        weights_file = os.path.join(root, self.config.get("weights", "weights/yolox_tiny.pth"))
        hef_cfg = self.config.get("hef")
        hef_file = os.path.join(root, hef_cfg) if hef_cfg else None

        # Try Hailo-8 NPU first when a .hef is configured and device allows it
        self._hailo_root = root
        if hef_file and self.device in ("auto", "hailo"):
            if os.path.exists(hef_file):
                if self._load_hailo(hef_file):
                    self.device = "hailo"
                    self._backend = "hailo"
                    self._model = True  # sentinel: detector is ready
                    self._preproc = ValTransform(legacy=False)
                    logger.info("YOLOX detector ready (Hailo-8 NPU).")
                    return
                if self.device == "hailo":
                    raise RuntimeError(f"Failed to initialize Hailo-8 detector with {hef_file}.")
            else:
                logger.warning(f"Hailo HEF not found: {hef_file}. Falling back to CPU/GPU.")
                if self.device == "hailo":
                    raise FileNotFoundError(f"Hailo HEF not found: {hef_file}")

        # Load experiment config
        logger.info(f"Loading experiment: {exp_file}")
        self._exp = get_exp(exp_file, None)
        self._exp.test_conf = self.conf_threshold
        self._exp.nmsthre = self.nms_threshold
        self._exp.test_size = self.input_size

        # Build model
        self._model = self._exp.get_model()
        logger.info(f"Model: {get_model_info(self._model, self._exp.test_size)}")

        # Resolve device: "auto" picks CUDA, then Apple GPU (MPS), then CPU
        if self.device in ("auto", "hailo"):
            if torch.cuda.is_available():
                self.device = "gpu"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        if self.device == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS (Apple GPU) not available; using CPU.")
            self.device = "cpu"
        logger.info(f"Detector device: {self.device}")

        if self.device.startswith("cuda") or self.device == "gpu":
            self._model.cuda()
            if self.fp16:
                self._model.half()
        elif self.device == "mps":
            self._model.to("mps")  # float32: fp16 on MPS is not worth the accuracy risk

        self._model.eval()

        # Load weights
        if os.path.exists(weights_file):
            logger.info(f"Loading weights: {weights_file}")
            # Training checkpoints also hold optimizer state, which PyTorch >= 2.6
            # refuses to load with the default weights_only=True.
            ckpt = torch.load(weights_file, map_location="cpu", weights_only=False)

            # Handle weight format: some are {"model": state_dict}, some are raw
            state_dict = ckpt.get("model", ckpt)

            # Refuse to run with a partially loaded model: any shape mismatch or
            # missing/extra layer means exp_file and weights don't belong together.
            model_state = self._model.state_dict()
            mismatched = [
                k for k, v in state_dict.items()
                if k in model_state and v.shape != model_state[k].shape
            ]
            missing = [k for k in model_state if k not in state_dict]
            unexpected = [k for k in state_dict if k not in model_state]

            if mismatched or missing or unexpected:
                raise RuntimeError(
                    f"Weights {weights_file} do not match experiment {exp_file}: "
                    f"{len(mismatched)} shape mismatches (e.g. {mismatched[:3]}), "
                    f"{len(missing)} missing, {len(unexpected)} unexpected. "
                    f"Check depth/width/num_classes in the exp file."
                )

            self._model.load_state_dict(state_dict)
            logger.info("All weights loaded successfully.")
        else:
            logger.warning(f"Weight file not found: {weights_file}. Using random initialization.")

        if self.device == "cpu":
            self._openvino = self._compile_openvino()
            self._backend = "openvino" if self._openvino is not None else "pytorch"
        else:
            self._backend = "pytorch"

        # Preprocessing transform
        self._preproc = ValTransform(legacy=False)

        logger.info("YOLOX detector ready.")

    def _load_hailo(self, hef_file):
        """Initialize persistent Hailo-8 HEF inference pipeline. Returns True on success."""
        try:
            import re
            from hailo_platform import (
                HEF,
                VDevice,
                HailoStreamInterface,
                ConfigureParams,
                InputVStreamParams,
                OutputVStreamParams,
                InferVStreams,
                FormatType,
            )
        except ImportError:
            logger.info("hailo_platform not installed; skipping Hailo-8 backend.")
            return False

        try:
            hef = HEF(hef_file)
            in_infos = hef.get_input_vstream_infos()
            out_infos = hef.get_output_vstream_infos()
            in_info = in_infos[0]
            h_in, w_in = int(in_info.shape[0]), int(in_info.shape[1])
            if (h_in, w_in) != tuple(self.input_size):
                logger.warning(
                    f"HEF input size {(h_in, w_in)} differs from config {tuple(self.input_size)}; "
                    f"using HEF size {(h_in, w_in)}."
                )
                self.input_size = (h_in, w_in)

            # Map (reg, obj, cls) layer names per stride (8, 16, 32)
            explicit_map = self.config.get("hailo_outputs")
            if explicit_map:
                output_map = [tuple(entry) for entry in explicit_map]
            else:
                output_map = []
                for stride in (8, 16, 32):
                    gh, gw = h_in // stride, w_in // stride
                    group = [o for o in out_infos if int(o.shape[0]) == gh and int(o.shape[1]) == gw]
                    regs = [o.name for o in group if int(o.shape[2]) == 4]
                    singles = [o.name for o in group if int(o.shape[2]) == self.num_classes]
                    if len(regs) != 1 or len(singles) != 2:
                        raise RuntimeError(
                            f"Unexpected Hailo outputs for stride {stride} ({gh}x{gw}): "
                            f"{[(o.name, o.shape) for o in group]}"
                        )
                    def _conv_idx(name):
                        m = re.search(r"(\d+)$", name)
                        return int(m.group(1)) if m else 0
                    cls_name, obj_name = sorted(singles, key=_conv_idx)
                    output_map.append((regs[0], obj_name, cls_name))

            vdevice = VDevice()
            cfg = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
            ng = vdevice.configure(hef, cfg)[0]
            in_params = InputVStreamParams.make(ng, format_type=FormatType.UINT8)
            out_params = OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
            activation = ng.activate(ng.create_params())
            activation.__enter__()
            infer = InferVStreams(ng, in_params, out_params)
            infer.__enter__()

            self._hailo_vdevice = vdevice
            self._hailo_ng = ng
            self._hailo_activation = activation
            self._hailo_infer = infer
            self._hailo_input_name = in_info.name
            self._hailo_input_buf = np.full((1, h_in, w_in, 3), 114, dtype=np.uint8)
            self._hailo_output_map = output_map
            self._hailo_grids = {}
            logger.info(f"Detection runs on Hailo-8 NPU: {hef_file} ({h_in}x{w_in}).")
            return True
        except Exception as e:
            logger.warning(f"Hailo-8 unavailable, falling back to CPU/GPU: {e}")
            self.close()
            return False

    def _decode_hailo_outputs(self, outputs_by_name, strides=(8, 16, 32)):
        """Decode the 9 Hailo raw NHWC head tensors into (1, N, 5 + C) float32."""
        decoded = []
        for (reg_name, obj_name, cls_name), stride in zip(self._hailo_output_map, strides):
            reg = outputs_by_name[reg_name]  # (1, H, W, 4)
            obj = outputs_by_name[obj_name]  # (1, H, W, 1)
            cls = outputs_by_name[cls_name]  # (1, H, W, C)
            bs, h, w, _ = reg.shape
            grid = self._hailo_grids.get((h, w))
            if grid is None:
                yy, xx = np.meshgrid(
                    np.arange(h, dtype=np.float32),
                    np.arange(w, dtype=np.float32),
                    indexing="ij",
                )
                grid = np.stack((xx, yy), axis=-1).reshape(1, h * w, 2)
                self._hailo_grids[(h, w)] = grid
            reg_f = reg.reshape(bs, h * w, 4)
            xy = (reg_f[..., :2] + grid) * stride
            wh = np.exp(np.clip(reg_f[..., 2:4], -20.0, 20.0)) * stride
            obj_f = 1.0 / (1.0 + np.exp(-np.clip(obj.reshape(bs, h * w, 1), -50.0, 50.0)))
            cls_f = 1.0 / (1.0 + np.exp(-np.clip(cls.reshape(bs, h * w, cls.shape[-1]), -50.0, 50.0)))
            decoded.append(np.concatenate([xy, wh, obj_f, cls_f], axis=-1))
        return torch.from_numpy(np.concatenate(decoded, axis=1).astype(np.float32, copy=False))

    @staticmethod
    def _letterbox_uint8_into(img, dst, pad=114):
        """Top-left letterbox into a pre-allocated BGR uint8 NHWC buffer."""
        h_in, w_in = dst.shape[:2]
        if img.shape[0] == h_in and img.shape[1] == w_in:
            np.copyto(dst, img)
            return dst
        dst.fill(pad)
        r = min(h_in / img.shape[0], w_in / img.shape[1])
        nw, nh = int(img.shape[1] * r), int(img.shape[0] * r)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dst[:nh, :nw] = resized
        return dst

    @staticmethod
    def _letterbox_uint8(img, input_size, pad=114):
        """Top-left letterbox identical to ValTransform(legacy=False), keeping BGR uint8 NHWC."""
        h_in, w_in = input_size
        out = np.empty((h_in, w_in, 3), dtype=np.uint8)
        return YOLOXDetector._letterbox_uint8_into(img, out, pad=pad)

    def close(self):
        """Release Hailo-8 resources cleanly (idempotent)."""
        if self._hailo_infer is not None:
            try:
                self._hailo_infer.__exit__(None, None, None)
            except Exception:
                pass
            self._hailo_infer = None
        if self._hailo_activation is not None:
            try:
                self._hailo_activation.__exit__(None, None, None)
            except Exception:
                pass
            self._hailo_activation = None
        if self._hailo_vdevice is not None:
            try:
                self._hailo_vdevice.release()
            except Exception:
                pass
            self._hailo_vdevice = None
        self._hailo_ng = None
        self._hailo_input_buf = None

    def _compile_openvino(self):
        """Same network and weights, about 1.5x faster than PyTorch on Intel CPUs. None = use PyTorch."""
        try:
            import openvino as ov
        except ImportError:
            logger.info("openvino not installed: detection runs on PyTorch (slower on Intel CPUs).")
            return None
        try:
            shape = [1, 3, *self.input_size]
            example = torch.zeros(shape)
            if hasattr(torch.jit, "trace"):
                model = ov.convert_model(self._model, example_input=example, input=shape)
            else:
                # PyTorch >= 2.16 removed torch.jit.trace; export via torch.export instead.
                exported = torch.export.export(self._model, (example,))
                model = ov.convert_model(exported)
            compiled = ov.Core().compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
            logger.info("Detection runs on OpenVINO (CPU).")
            return compiled.create_infer_request()
        except Exception as e:
            logger.warning(f"OpenVINO could not load the model, using PyTorch: {e}")
            return None

    def detect(self, color_frame, depth_frame=None, height_map=None):
        """
        Run YOLOX inference on a color frame.

        Args:
            color_frame: np.ndarray (H, W, 3) BGR image
            depth_frame: np.ndarray (H, W) uint16 depth in mm (optional)
            height_map: np.ndarray (H, W) float32 height from floor in mm (optional)

        Returns:
            list[Detection]: Detected heads/persons, optionally filtered by depth.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if color_frame is None:
            return []

        # Store original dimensions for bbox rescaling
        orig_h, orig_w = color_frame.shape[:2]

        # Inference
        with torch.no_grad():
            t0 = time.time()
            if self._hailo_infer is not None:
                try:
                    self._letterbox_uint8_into(color_frame, self._hailo_input_buf[0])
                    raw = self._hailo_infer.infer({self._hailo_input_name: self._hailo_input_buf})
                    outputs = self._decode_hailo_outputs(raw)
                except Exception as e:
                    logger.error(f"Hailo-8 inference failed ({e}); disabling Hailo and falling back to CPU.")
                    self.close()
                    self.device = "cpu"
                    self.load_model(self._hailo_root)
                    return self.detect(color_frame, depth_frame, height_map)
            else:
                # Preprocess
                img, _ = self._preproc(color_frame, None, self.input_size)
                img = torch.from_numpy(img).unsqueeze(0).float()

                if self.device.startswith("cuda") or self.device == "gpu":
                    img = img.cuda()
                    if self.fp16:
                        img = img.half()
                elif self.device == "mps":
                    img = img.to("mps")

                if self._openvino is not None:
                    outputs = torch.from_numpy(self._openvino.infer([img.numpy()])[0].copy())
                else:
                    outputs = self._model(img)
                if self.device == "mps":
                    outputs = outputs.float().cpu()  # NMS on CPU (torchvision ops are reliable there)

            # Postprocess (NMS)
            from yolox.utils import postprocess
            outputs = postprocess(
                outputs,
                self.num_classes,
                self.conf_threshold if self.min_output_conf is None
                else min(self.conf_threshold, self.min_output_conf),
                self.nms_threshold,
                class_agnostic=True,
            )
            infer_time = time.time() - t0

        # Parse detections
        detections = []
        if outputs[0] is not None:
            output = outputs[0].cpu().numpy()

            # Compute scale ratio
            ratio = min(
                self.input_size[0] / orig_h,
                self.input_size[1] / orig_w,
            )

            # output format: [x1, y1, x2, y2, obj_conf, cls_conf, cls_id]
            bboxes = output[:, :4] / ratio  # Scale back to original image
            scores = output[:, 4] * output[:, 5]  # obj_conf * cls_conf
            class_ids = output[:, 6].astype(int)

            for i in range(len(bboxes)):
                x1, y1, x2, y2 = bboxes[i]
                score = scores[i]

                # Clip to image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(orig_w, x2)
                y2 = min(orig_h, y2)

                det = Detection(x1, y1, x2, y2, score, class_ids[i])

                # Depth filtering: compute median height in bbox
                if height_map is not None and self.depth_filter_enabled:
                    det.height_mm = self._compute_head_height(
                        height_map, int(x1), int(y1), int(x2), int(y2)
                    )
                    # Reject if outside height range
                    if det.height_mm is not None:
                        if det.height_mm < self.min_head_height or det.height_mm > self.max_head_height:
                            logger.debug(
                                f"Rejected detection: height={det.height_mm:.0f}mm "
                                f"(range: {self.min_head_height}-{self.max_head_height}mm)"
                            )
                            continue

                detections.append(det)

        detections = suppress_contained(detections, self.containment_threshold)
        logger.debug(f"YOLOX: {len(detections)} detections in {infer_time*1000:.1f}ms")
        return detections

    @staticmethod
    def _compute_head_height(height_map, x1, y1, x2, y2):
        """
        Head height above the floor within a bounding box (90th percentile: the top of the head).

        Uses the center 60% of the bbox to avoid edge noise.

        Returns:
            float: Height in mm, or None if no valid pixels.
        """
        h, w = height_map.shape

        # Clamp to image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        # Use center 60% of bbox for more stable reading
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        bw = (x2 - x1) * 0.3
        bh = (y2 - y1) * 0.3
        roi_x1 = int(max(0, cx - bw))
        roi_y1 = int(max(0, cy - bh))
        roi_x2 = int(min(w, cx + bw))
        roi_y2 = int(min(h, cy + bh))

        roi = height_map[roi_y1:roi_y2, roi_x1:roi_x2]
        valid = roi[roi > 0]

        if len(valid) == 0:
            return None

        # The head is the highest part of the box; the median also takes in shoulders, which
        # dominate when the camera is low (the box then covers much of the body)
        return float(np.percentile(valid, 90))
