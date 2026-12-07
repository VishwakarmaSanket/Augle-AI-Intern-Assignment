# Phase 2 Deep Dive — Custom `GridDetector`, Loss, Training, Evaluation & Inference

Covers [`train.py`](../train.py), [`predict.py`](../predict.py), [`visualize_predictions.py`](../visualize_predictions.py), and [`tests/test_detector_and_inference.py`](../tests/test_detector_and_inference.py).

---

## 1. Custom From-Scratch `GridDetector` Architecture

### 1) What it does
Predicts single-class bounding boxes `[objectness_logit, dx_logit, dy_logit, w_logit, h_logit]` on a dense `32 × 32` spatial grid (`stride = 16` on `512 × 512` inputs) completely from scratch using PyTorch `nn.Module` primitives—with zero pretrained ImageNet backbones.

### 2) Why it exists
The assignment PDF explicitly forbids pre-built backbones (*"do NOT use a pre-built ResNet or similar off-the-shelf backbone"*). A compact residual backbone + 2-level FPN fusion onto a `32 × 32` grid balances receptive field, gradient flow from random initialization, multi-arm separation, and CPU runtime.

### 3) Exact layer topology (`width = 32`)
- **Backbone (5 stages, each = `ConvBlock(3×3 conv + BN + SiLU + MaxPool2d(2))` + `ResidualConvBlock`):**
  - `stage1` (`/2`, `256×256`): `3 -> 32` ch
  - `stage2` (`/4`, `128×128`): `32 -> 64` ch
  - `stage3` (`/8`, `64×64`): `64 -> 128` ch
  - `stage4` (`/16`, `32×32`, `c4`): `128 -> 192` ch
  - `stage5` (`/32`, `16×16`, `c5`): `192 -> 256` ch
- **Top-Down FPN Neck (`fpn_dim = 128`):**
  - `lat4`: `1×1` Conv + BN + SiLU (`192 -> 128`)
  - `lat5`: `1×1` Conv + BN + SiLU (`256 -> 128`)
  - Upsample `lat5(c5)` via nearest-neighbor to `c4` shape (`32×32`), add `lat4(c4) + p5_up`, then pass through `fpn_fuse` (`3×3` Conv + BN + SiLU + `Dropout2d(0.1)` + `ResidualConvBlock(128)`).
- **Prediction Head (`head`):**
  - `3×3` Conv + BN + SiLU (`128 -> 64`) -> `1×1` Conv (`64 -> 5`).
  - Output tensor shape: `[B, 5, 32, 32]`.
- **Prior Bias Initialization:**
  - `bias[0] = -1.5` ($\sigma(-1.5) \approx 18\%$ initial objectness prior, preventing massive initial false-positive BCE spike across 1,024 grid cells).
  - `bias[3] = -1.0`, `bias[4] = -1.0` ($\sigma(-1.0) \approx 27\%$ initial normalized box width/height prior).

---

## 2. Target Assignment, Loss Function & Decoding

### 1) Grid Target Encoding (`encode_targets`)
- Each ground-truth box center `(cx, cy)` is mapped to cell `(grid_x, grid_y)` in `[0, 31] × [0, 31]`.
- Encoded 4D regression target for positive cells:
  - `dx = cx / cell_width - grid_x` $\in [0, 1)$ (sub-cell center offset)
  - `dy = cy / cell_height - grid_y` $\in [0, 1)$
  - `w_norm = box_width / image_width` $\in (0, 1]$
  - `h_norm = box_height / image_height` $\in (0, 1]$
- **Collision handling:** If two GT boxes fall into the same grid cell, `collisions` increments and the larger-area box wins. Moving from `16×16` (`/32`) to `32×32` (`/16`) reduced collisions to **`0`** on both train and val splits.

### 2) Balanced Focal BCE + SmoothL1 + GIoU Loss (`detector_loss`)
Why can't we use plain unweighted `BCEWithLogitsLoss` across a `32×32` (`1,024`-cell) grid?
- With ~2 boxes per image, `~1,022` cells are negative and only `~2` are positive. Plain mean BCE is dominated 500:1 by negatives and collapses objectness to 0.
- **Solution in `detector_loss`:**
  1. Computes per-cell focal factor $(1 - p_t)^{1.5}$ on BCE logits.
  2. Separately averages positive cells (`pos_obj`) and negative cells (`neg_obj`), combining them as **`objectness_loss = 2.0 * pos_obj + neg_obj`**.
  3. On positive cells (`positive_mask`), applies `sigmoid` to channels `1:5` and computes:
     `box_loss = SmoothL1(beta=0.08) + 0.5 * (1 - GIoU)`.
  4. Total loss: **`total = objectness_loss + 5.0 * box_loss`**.

### 3) Decoding & Greedy NMS (`decode_predictions`)
1. Applies `sigmoid(prediction[0])` and keeps cells `>= confidence_threshold` (`0.25` default for evaluation/inference; `0.05` for PR-curve AP sweep).
2. Decodes `cx, cy, w, h` into `[x1, y1, x2, y2]` clipped to `[0, W] × [0, H]`.
3. Sorts scores descending and runs class-agnostic greedy NMS (`nms_iou = 0.45`).

---

## 3. Manual Training Loop, Tracking & Evaluation

- **Optimizer & Schedule:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `ReduceLROnPlateau(factor=0.5, patience=3)` + gradient clipping (`max_norm=2.0`) + `EarlyStopping(patience=20)`.
- **Safe Checkpoints:** Saved with `torch.save(...)` and loaded strictly with `torch.load(..., weights_only=True)` in both `train.py` (`--resume`) and `predict.py`.
- **TensorBoard (`runs/fresh/detector_tensorboard/`):** Logs 11 scalar tags (`loss/*`, `metrics/*`, `learning_rate`) and epoch image grids (`validation/predictions_vs_gt`, green = GT, orange = predicted).
- **Evaluation (`evaluate_detector`):**
  - Thresholded operational metrics (`conf=0.25`, `IoU>=0.50`): `Precision`, `Recall`, `F1`, `TP/FP/FN`, `mean_matched_iou`, `mean_best_gt_iou`.
  - COCO-style ranking metrics (`conf=0.05` PR curve + 101-point interpolation): `AP@0.50` and `mAP@[0.50:0.95]` (mean across `0.50, 0.55, ..., 0.95`).

---

## 4. Inference & Coordinate Restoration (`predict.py`, `visualize_predictions.py`)

- `predict.py` preprocesses images with the exact same RGB conversion, resize (`512×512`), and ImageNet normalization (`MEAN`, `STD`) as `CocoDetectionDataset`, decodes predictions, and maps `[x1, y1, x2, y2]` back to original pixel dimensions (`scale_x = orig_w / 512`, `scale_y = orig_h / 512`), saving annotated images and `predictions.json`.
- `visualize_predictions.py` reads `runs/fresh/splits.json` so visual overlays on `val` and `test` strictly match the group-aware held-out splits.

---

## 5. Honest Interpretation of Observed Results & Likely Interview Q&A

- **Observed run (`25` epochs on `8` train / `2` val / `2` test verified images):**
  - `train_loss`: `5.90738 -> 1.31193`; `best_val_loss`: `3.81726` at `epoch 23`.
  - Val (`7` GT boxes): `AP@0.50 = 0.1588`, `mean_matched_iou = 0.6029`.
  - Test (`4` GT boxes): `AP@0.50 = 0.0515`, `mAP@[.50:.95] = 0.0103`, `mean_matched_iou = 0.5823`, `TP=1, FP=57, FN=3` at `conf=0.25`.
- **Why is test `AP@0.50` `0.0515`?**
  - Training a 5-stage residual FPN CNN **from scratch** on only **8 verified training images** cannot generalize well to unseen backgrounds, causing high false positives at `conf=0.25`. Verified `encode -> decode` roundtrip IoU is `1.0000` (tested in `tests/test_detector_and_inference.py`), confirming the pipeline math is sound while human verification of the remaining `138` images is the bottleneck.
- **Interview Q:** *Why include GIoU alongside SmoothL1 in `box_loss`?*
  - **A:** `SmoothL1` regresses normalized `(dx, dy, w, h)` independently, whereas `GIoU` directly optimizes 2D box overlap and still provides non-zero gradients even when predicted and GT boxes do not overlap yet.
- **Interview Q:** *Why does `evaluate_detector` use `conf=0.25` for Precision/Recall/F1 but `conf=0.05` for `AP@0.50`?*
  - **A:** Precision/Recall/F1 measure an operating point (`conf=0.25`), whereas Average Precision integrates the Precision–Recall curve across confidence thresholds, requiring low-confidence ranked detections (`conf=0.05`) so high-recall points on the PR curve are captured.
