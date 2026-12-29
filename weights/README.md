# Model Weights

`.pth` files are gitignored due to size; copy them into this folder manually.

## kepala_version3.pth (in use: overhead head detector)

- **Architecture**: YOLOX-S (depth 0.33, width 0.50), about 8.9M params
- **Classes**: 1 (head)
- **Experiment file**: `model/yolox_voc_s.py` with `num_classes = 1`
- **Input size**: 640×640 (YOLOX-S default; set `detector.input_size` to `[416, 416]` only if trained at 416)
- **Checkpoint**: training checkpoint (`model`, `optimizer`, `start_epoch`, `best_ap`); loaded with
  `torch.load(..., weights_only=False)`
- **Configured in**: `etc/config.json`, section `detector`

Only use the weights with the matching experiment file. `model/people_counter_exp.py`
(YOLOX-Tiny) and `yolox_voc_nano.py` (YOLOX-Nano) do **not** fit these weights, and the
detector refuses to start if they are paired.

## yolox_tiny.pth (COCO pre-trained, not used at runtime)

- **Source**: https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
- **Architecture**: YOLOX-Tiny (depth 0.33, width 0.375), 80 COCO classes
- **Use**: starting point for fine-tuning a Tiny model with `model/people_counter_exp.py`

```
wget https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth -O weights/yolox_tiny.pth
```
