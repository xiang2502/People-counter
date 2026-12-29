#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export YOLOX head detector (.pth) to a Hailo-8 friendly ONNX model.

Instead of exporting the flattened/decoded YOLO output (which hurts INT8
quantization and compiler routing on Hailo), this wrapper exports the 9 raw
head conv tensors (reg, obj, cls) at strides 8, 16, and 32:

    reg_s8  (1, 4, H/8,  W/8),   obj_s8  (1, 1, H/8,  W/8),   cls_s8  (1, C, H/8,  W/8)
    reg_s16 (1, 4, H/16, W/16),  obj_s16 (1, 1, H/16, W/16),  cls_s16 (1, C, H/16, W/16)
    reg_s32 (1, 4, H/32, W/32),  obj_s32 (1, 1, H/32, W/32),  cls_s32 (1, C, H/32, W/32)

Sigmoid + grid decode + NMS run on the host CPU in <1 ms.

Usage:
    .venv/bin/python tools/export_hailo_onnx.py
    .venv/bin/python tools/export_hailo_onnx.py --height 480 --width 640 \
        --weights weights/kepala_version_4.pth --output weights/kepala_version_4_hailo.onnx
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module

OUTPUT_NAMES = [
    "reg_s8", "obj_s8", "cls_s8",
    "reg_s16", "obj_s16", "cls_s16",
    "reg_s32", "obj_s32", "cls_s32",
]


class HailoYOLOXWrapper(nn.Module):
    """Runs YOLOX backbone + decoupled head and returns raw conv tensors."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, x):
        fpn_outs = self.backbone(x)
        outputs = []
        for k, feat in enumerate(fpn_outs):
            stem = self.head.stems[k](feat)
            cls_feat = self.head.cls_convs[k](stem)
            reg_feat = self.head.reg_convs[k](stem)
            reg_out = self.head.reg_preds[k](reg_feat)
            obj_out = self.head.obj_preds[k](reg_feat)
            cls_out = self.head.cls_preds[k](cls_feat)
            outputs.extend([reg_out, obj_out, cls_out])
        return tuple(outputs)


def decode_raw_heads_np(raw_outputs, strides=(8, 16, 32)):
    """
    Reconstruct standard YOLOX decoded tensor (1, N, 5 + C) from the 9 raw
    conv outputs (NCHW numpy arrays).
    """
    decoded = []
    for k, stride in enumerate(strides):
        reg = raw_outputs[3 * k]
        obj = raw_outputs[3 * k + 1]
        cls = raw_outputs[3 * k + 2]
        bs, _, h, w = reg.shape
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32),
                             np.arange(w, dtype=np.float32), indexing="ij")
        grid = np.stack((xx, yy), axis=-1).reshape(1, h * w, 2)

        reg_f = reg.reshape(bs, 4, h * w).transpose(0, 2, 1)
        xy = (reg_f[..., :2] + grid) * stride
        wh = np.exp(np.clip(reg_f[..., 2:4], -20.0, 20.0)) * stride

        obj_f = 1.0 / (1.0 + np.exp(-np.clip(obj.reshape(bs, 1, h * w).transpose(0, 2, 1), -50.0, 50.0)))
        cls_f = 1.0 / (1.0 + np.exp(-np.clip(cls.reshape(bs, cls.shape[1], h * w).transpose(0, 2, 1), -50.0, 50.0)))
        decoded.append(np.concatenate([xy, wh, obj_f, cls_f], axis=-1))
    return np.concatenate(decoded, axis=1)


def parse_args():
    p = argparse.ArgumentParser(description="Export YOLOX .pth to Hailo-ready ONNX")
    p.add_argument("--exp", default="model/yolox_voc_s.py", help="YOLOX exp file")
    p.add_argument("--weights", default="weights/kepala_version_4.pth", help="PyTorch checkpoint")
    p.add_argument("--output", default="weights/kepala_version_4_hailo.onnx", help="Output ONNX path")
    p.add_argument("--height", type=int, default=480, help="Static input height (multiple of 32)")
    p.add_argument("--width", type=int, default=640, help="Static input width (multiple of 32)")
    p.add_argument("--opset", type=int, default=11, help="ONNX opset version (ignored when dynamo=True)")
    p.add_argument("--replace-silu", action="store_true",
                   help="Replace nn.SiLU with explicit x * sigmoid(x) (recommended for older DFC)")
    p.add_argument("--no-verify", action="store_true", help="Skip ONNX checker and ORT parity check")
    return p.parse_args()


def main():
    args = parse_args()
    if args.height % 32 != 0 or args.width % 32 != 0:
        raise ValueError(f"Input size ({args.height}, {args.width}) must be multiples of 32.")

    exp = get_exp(args.exp, None)
    model = exp.get_model()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    model.head.decode_in_inference = True

    if args.replace_silu:
        model = replace_module(model, nn.SiLU, SiLU)

    wrapper = HailoYOLOXWrapper(model).eval()
    dummy = torch.rand(1, 3, args.height, args.width) * 255.0

    # Verify wrapper decode matches PyTorch model before exporting
    with torch.no_grad():
        ref_out = model(dummy).numpy()
        raw_pt = [t.numpy() for t in wrapper(dummy)]
    wrapped_out = decode_raw_heads_np(raw_pt, strides=tuple(model.head.strides))
    max_diff = float(np.max(np.abs(ref_out - wrapped_out)))
    print(f"PyTorch wrapper vs original max abs diff: {max_diff:.6f}")
    if max_diff > 1e-2:
        raise RuntimeError(f"Wrapper mismatch too large: {max_diff}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    # Try legacy opset export first (best compatibility with Hailo DFC); fall back to dynamo exporter.
    try:
        torch.onnx.export(
            wrapper,
            (dummy,),
            args.output,
            input_names=["images"],
            output_names=OUTPUT_NAMES,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
        export_mode = f"legacy (opset {args.opset})"
    except Exception as e:
        print(f"Legacy ONNX export unavailable ({e}); trying dynamo exporter...")
        torch.onnx.export(
            wrapper,
            (dummy,),
            args.output,
            input_names=["images"],
            output_names=OUTPUT_NAMES,
            external_data=False,
            dynamo=True,
        )
        export_mode = "dynamo"

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Exported {args.output} ({size_mb:.2f} MB) via {export_mode}")
    print(f"Input:  images  [1, 3, {args.height}, {args.width}] (BGR float32, range 0..255, pad 114)")
    print("Outputs:")
    for name, arr in zip(OUTPUT_NAMES, raw_pt):
        print(f"  {name:8s} {list(arr.shape)}")

    if args.no_verify:
        return

    import onnx
    onnx_model = onnx.load(args.output)
    onnx.checker.check_model(onnx_model)
    print(f"ONNX check passed (opset={onnx_model.opset_import[0].version}, ir={onnx_model.ir_version}).")

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        ort_raw = sess.run(None, {"images": dummy.numpy()})
        ort_max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(raw_pt, ort_raw))
        print(f"ONNXRuntime vs PyTorch raw head max abs diff: {ort_max_diff:.6f}")
    except ImportError:
        print("onnxruntime not installed; skipped numerical ORT verification.")


if __name__ == "__main__":
    main()
