"""Train a custom from-scratch multi-scale FPN grid detector on verified COCO ground truth.

Architecture & Design Notes:
- Built completely from scratch with PyTorch nn.Module layers (no ImageNet backbones).
- Five-stage residual CNN backbone with top-down FPN fusion onto a stride-16 grid
  (e.g. 32x32 grid on 512x512 inputs), reducing center collisions on multi-arm scenes.
- Combined weighted focal-style objectness BCE + SmoothL1 + GIoU bounding-box loss.
- Leakage-safe group_train_val_test_split (70/15/15 default) via source_group_id & SHA-256.
- Checkpoint save/resume (weights_only=True), TensorBoard scalar + epoch image logging,
  and COCO-style AP@0.50 / mAP@[0.50:0.95] / Precision / Recall / F1 evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    CocoDetectionDataset,
    detection_collate_fn,
    group_train_val_test_split,
    save_split_manifest,
)

DEFAULT_CLEAN_ANN = Path("annotations/fresh_instances_cleaned.json")
DEFAULT_FRESH_IMAGES = Path("data/fresh_images")
DEFAULT_FRESH_SOURCES = Path("data/fresh_sources.json")
DEFAULT_RUN_DIR = Path("runs/fresh")


class ConvBlock(nn.Module):
    """Convolutional feature block with optional 2x spatial downsampling."""

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        ]
        if downsample:
            layers.append(nn.MaxPool2d(kernel_size=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    """Two-layer residual conv block for stronger from-scratch representation."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(x + out)


class GridDetector(nn.Module):
    """From-scratch residual + FPN single-class detector outputting [B, 5, H/16, W/16]."""

    def __init__(self, in_channels: int = 3, width: int = 32):
        super().__init__()
        self.width = width
        self.stride = 16

        self.stage1 = nn.Sequential(ConvBlock(in_channels, width), ResidualConvBlock(width))          # /2
        self.stage2 = nn.Sequential(ConvBlock(width, width * 2), ResidualConvBlock(width * 2))      # /4
        self.stage3 = nn.Sequential(ConvBlock(width * 2, width * 4), ResidualConvBlock(width * 4))  # /8
        self.stage4 = nn.Sequential(ConvBlock(width * 4, width * 6), ResidualConvBlock(width * 6))  # /16
        self.stage5 = nn.Sequential(ConvBlock(width * 6, width * 8), ResidualConvBlock(width * 8))  # /32

        fpn_dim = width * 4
        self.lat4 = nn.Sequential(
            nn.Conv2d(width * 6, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.lat5 = nn.Sequential(
            nn.Conv2d(width * 8, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(p=0.1),
            ResidualConvBlock(fpn_dim),
        )
        self.head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_dim // 2, 5, kernel_size=1),
        )
        # Initialize objectness logit bias (~18% prior) and box size bias (~27% of image side).
        nn.init.constant_(self.head[-1].bias, 0.0)
        with torch.no_grad():
            self.head[-1].bias[0].fill_(-1.5)
            self.head[-1].bias[3].fill_(-1.0)
            self.head[-1].bias[4].fill_(-1.0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stage1(images)
        x = self.stage2(x)
        x = self.stage3(x)
        c4 = self.stage4(x)
        c5 = self.stage5(c4)

        p5_up = nn.functional.interpolate(self.lat5(c5), size=c4.shape[-2:], mode="nearest")
        fused = self.fpn_fuse(self.lat4(c4) + p5_up)
        return self.head(fused)


def encode_targets(
    targets: list[dict[str, Any]],
    grid_size: int,
    image_height: int,
    image_width: int,
    device: torch.device,
):
    """Assign each GT box to the grid cell containing its center."""
    batch_size = len(targets)
    encoded = torch.zeros(
        (batch_size, 4, grid_size, grid_size), dtype=torch.float32, device=device
    )
    positive = torch.zeros(
        (batch_size, grid_size, grid_size), dtype=torch.bool, device=device
    )
    collisions = 0
    cell_width = image_width / grid_size
    cell_height = image_height / grid_size

    for batch_index, target in enumerate(targets):
        boxes = target["boxes"].to(device)
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)
            if box_width <= 1 or box_height <= 1:
                continue

            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            grid_x = min(grid_size - 1, max(0, int(center_x / cell_width)))
            grid_y = min(grid_size - 1, max(0, int(center_y / cell_height)))

            if positive[batch_index, grid_y, grid_x]:
                collisions += 1
                old_area = (
                    encoded[batch_index, 2, grid_y, grid_x]
                    * encoded[batch_index, 3, grid_y, grid_x]
                )
                new_area = (box_width / image_width) * (box_height / image_height)
                if new_area <= old_area:
                    continue

            positive[batch_index, grid_y, grid_x] = True
            encoded[batch_index, 0, grid_y, grid_x] = center_x / cell_width - grid_x
            encoded[batch_index, 1, grid_y, grid_x] = center_y / cell_height - grid_y
            encoded[batch_index, 2, grid_y, grid_x] = box_width / image_width
            encoded[batch_index, 3, grid_y, grid_x] = box_height / image_height

    return encoded, positive, collisions


def _giou_loss_from_norm_boxes(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    grid_y: torch.Tensor,
    grid_x: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Compute mean (1 - GIoU) in normalized image coordinates [0, 1]."""
    px = (grid_x.float() + pred_boxes[:, 0]) / grid_w
    py = (grid_y.float() + pred_boxes[:, 1]) / grid_h
    pw = pred_boxes[:, 2].clamp(min=1e-4)
    ph = pred_boxes[:, 3].clamp(min=1e-4)

    tx = (grid_x.float() + target_boxes[:, 0]) / grid_w
    ty = (grid_y.float() + target_boxes[:, 1]) / grid_h
    tw = target_boxes[:, 2].clamp(min=1e-4)
    th = target_boxes[:, 3].clamp(min=1e-4)

    px1, py1, px2, py2 = px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2
    tx1, ty1, tx2, ty2 = tx - tw / 2, ty - th / 2, tx + tw / 2, ty + th / 2

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)

    area_p = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
    area_t = (tx2 - tx1).clamp(min=0) * (ty2 - ty1).clamp(min=0)
    union = (area_p + area_t - inter).clamp(min=1e-7)
    iou = inter / union

    cx1 = torch.minimum(px1, tx1)
    cy1 = torch.minimum(py1, ty1)
    cx2 = torch.maximum(px2, tx2)
    cy2 = torch.maximum(py2, ty2)
    c_area = ((cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0)).clamp(min=1e-7)

    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).mean()


def detector_loss(
    predictions: torch.Tensor,
    encoded_targets: torch.Tensor,
    positive_mask: torch.Tensor,
    positive_weight: float = 25.0,
):
    """Balanced positive/negative focal objectness BCE + SmoothL1 + GIoU box loss."""
    del positive_weight  # Kept in signature for caller compatibility; balanced pos/neg means avoid grid dilution.
    objectness_logits = predictions[:, 0]
    objectness_target = positive_mask.float()
    bce_raw = nn.functional.binary_cross_entropy_with_logits(
        objectness_logits, objectness_target, reduction="none"
    )
    probs = torch.sigmoid(objectness_logits)
    pt = torch.where(positive_mask, probs, 1.0 - probs)
    focal_factor = (1.0 - pt).pow(1.5)

    neg_mask = ~positive_mask
    pos_obj = (bce_raw[positive_mask] * focal_factor[positive_mask]).mean() if positive_mask.any() else objectness_logits.sum() * 0.0
    neg_obj = (bce_raw[neg_mask] * focal_factor[neg_mask]).mean() if neg_mask.any() else objectness_logits.sum() * 0.0
    objectness_loss = 2.0 * pos_obj + neg_obj

    if positive_mask.any():
        grid_h, grid_w = predictions.shape[-2:]
        _, ys, xs = torch.where(positive_mask)
        pred_pos = torch.sigmoid(predictions[:, 1:5]).permute(0, 2, 3, 1)[positive_mask]
        tgt_pos = encoded_targets.permute(0, 2, 3, 1)[positive_mask]
        smooth_l1 = nn.functional.smooth_l1_loss(pred_pos, tgt_pos, beta=0.08)
        giou = _giou_loss_from_norm_boxes(pred_pos, tgt_pos, ys, xs, grid_h, grid_w)
        box_loss = smooth_l1 + 0.5 * giou
    else:
        box_loss = predictions.sum() * 0.0

    total = objectness_loss + 5.0 * box_loss
    return total, objectness_loss.detach(), box_loss.detach()


def box_iou_xyxy(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """IoU between one xyxy box and a collection of xyxy boxes."""
    if boxes.numel() == 0:
        return torch.zeros((0,), device=box.device)
    top_left = torch.maximum(box[:2], boxes[:, :2])
    bottom_right = torch.minimum(box[2:], boxes[:, 2:])
    intersection_wh = (bottom_right - top_left).clamp(min=0)
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
    area_a = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_b = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    return intersection / (area_a + area_b - intersection).clamp(min=1e-8)


def decode_predictions(
    prediction: torch.Tensor,
    image_height: int,
    image_width: int,
    confidence_threshold: float = 0.25,
    nms_iou: float = 0.45,
):
    """Decode grid outputs [5, Gh, Gw] and apply class-agnostic greedy NMS."""
    grid_height, grid_width = prediction.shape[1:]
    objectness = torch.sigmoid(prediction[0])
    ys, xs = torch.where(objectness >= confidence_threshold)
    if len(xs) == 0:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
        )

    scores = objectness[ys, xs]
    offsets = torch.sigmoid(prediction[1:3, ys, xs]).T
    sizes = torch.sigmoid(prediction[3:5, ys, xs]).T

    center_x = (xs.float() + offsets[:, 0]) * (image_width / grid_width)
    center_y = (ys.float() + offsets[:, 1]) * (image_height / grid_height)
    box_width = sizes[:, 0] * image_width
    box_height = sizes[:, 1] * image_height

    boxes = torch.stack(
        [
            center_x - box_width / 2,
            center_y - box_height / 2,
            center_x + box_width / 2,
            center_y + box_height / 2,
        ],
        dim=1,
    )
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, image_width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, image_height)

    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[valid], scores[valid]
    if not len(boxes):
        return boxes, scores

    order = scores.argsort(descending=True)
    kept = []
    while len(order):
        current = order[0]
        kept.append(current)
        if len(order) == 1:
            break
        remaining = order[1:]
        ious = box_iou_xyxy(boxes[current], boxes[remaining])
        order = remaining[ious <= nms_iou]

    kept_tensor = torch.stack(kept)
    return boxes[kept_tensor].cpu(), scores[kept_tensor].cpu()


def _compute_ap_for_iou(
    image_predictions: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    iou_threshold: float,
) -> tuple[float, list[dict[str, float]]]:
    """Compute 101-point interpolated AP across confidence-sorted predictions."""
    total_gt = sum(len(gt) for _, _, gt in image_predictions)
    if total_gt == 0:
        return 0.0, []

    records: list[tuple[float, int, torch.Tensor, torch.Tensor]] = []
    for img_idx, (pboxes, pscores, gt_boxes) in enumerate(image_predictions):
        for pbox, pscore in zip(pboxes, pscores):
            records.append((float(pscore.item()), img_idx, pbox, gt_boxes))

    records.sort(key=lambda item: item[0], reverse=True)
    if not records:
        return 0.0, []

    matched_by_img: dict[int, set[int]] = {i: set() for i in range(len(image_predictions))}
    tp = np.zeros(len(records), dtype=np.float32)
    fp = np.zeros(len(records), dtype=np.float32)

    for r_idx, (_, img_idx, pbox, gt_boxes) in enumerate(records):
        if len(gt_boxes) == 0:
            fp[r_idx] = 1.0
            continue
        ious = box_iou_xyxy(pbox, gt_boxes)
        for used_gt in matched_by_img[img_idx]:
            ious[used_gt] = -1.0
        best_iou, best_gt = ious.max(dim=0)
        if float(best_iou.item()) >= iou_threshold:
            tp[r_idx] = 1.0
            matched_by_img[img_idx].add(int(best_gt.item()))
        else:
            fp[r_idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / max(total_gt, 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)

    # 101-point COCO interpolation
    recall_levels = np.linspace(0.0, 1.0, 101)
    interp_precisions = [
        float(precisions[recalls >= r].max()) if np.any(recalls >= r) else 0.0
        for r in recall_levels
    ]
    ap = float(np.mean(interp_precisions))

    # Sample PR curve points for compact JSON reporting
    step = max(1, len(records) // 25)
    pr_points = [
        {
            "confidence": round(records[i][0], 4),
            "precision": round(float(precisions[i]), 4),
            "recall": round(float(recalls[i]), 4),
        }
        for i in range(0, len(records), step)
    ]
    return ap, pr_points


def evaluate_detector(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    nms_iou: float = 0.45,
) -> dict[str, Any]:
    """Compute IoU, Precision, Recall, F1 at IoU>=0.50, AP@0.50, and mAP@[0.50:0.95]."""
    model.eval()
    true_positive = false_positive = false_negative = 0
    matched_ious: list[float] = []
    best_gt_ious: list[float] = []
    low_conf_predictions: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            height, width = images.shape[-2:]
            for index, target in enumerate(targets):
                pred_raw = outputs[index].cpu()
                gt_boxes = target["boxes"].cpu()

                # Thresholded boxes for operational IoU / P / R / F1
                predicted_boxes, scores = decode_predictions(
                    pred_raw,
                    height,
                    width,
                    confidence_threshold=confidence_threshold,
                    nms_iou=nms_iou,
                )
                if len(gt_boxes) > 0:
                    if len(predicted_boxes) > 0:
                        for gt_box in gt_boxes:
                            best_gt_ious.append(float(box_iou_xyxy(gt_box, predicted_boxes).max().item()))
                    else:
                        best_gt_ious.extend([0.0] * len(gt_boxes))

                matched: set[int] = set()
                order = scores.argsort(descending=True)
                for pred_index in order.tolist():
                    if len(gt_boxes) == 0:
                        false_positive += 1
                        continue
                    ious = box_iou_xyxy(predicted_boxes[pred_index], gt_boxes)
                    for gt_index in matched:
                        ious[gt_index] = -1.0
                    best_iou, best_gt = ious.max(dim=0)
                    iou_val = float(best_iou.item())
                    if iou_val >= iou_threshold:
                        true_positive += 1
                        matched.add(int(best_gt.item()))
                        matched_ious.append(iou_val)
                    else:
                        false_positive += 1
                false_negative += len(gt_boxes) - len(matched)

                # Low-threshold predictions for PR curve / AP calculation
                ap_boxes, ap_scores = decode_predictions(
                    pred_raw,
                    height,
                    width,
                    confidence_threshold=0.05,
                    nms_iou=nms_iou,
                )
                low_conf_predictions.append((ap_boxes, ap_scores, gt_boxes))

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_matched_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    mean_best_gt_iou = float(np.mean(best_gt_ious)) if best_gt_ious else 0.0

    ap_50, pr_curve = _compute_ap_for_iou(low_conf_predictions, 0.50)
    iou_levels = [0.50 + 0.05 * i for i in range(10)]
    aps = [_compute_ap_for_iou(low_conf_predictions, thr)[0] for thr in iou_levels]
    map_50_95 = float(np.mean(aps)) if aps else 0.0

    return {
        "mean_matched_iou": round(mean_matched_iou, 4),
        "mean_best_gt_iou": round(mean_best_gt_iou, 4),
        "precision_iou50": round(precision, 4),
        "recall_iou50": round(recall, 4),
        "f1_iou50": round(f1, 4),
        "ap_50": round(ap_50, 4),
        "map_50_95": round(map_50_95, 4),
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "pr_curve_iou50": pr_curve,
    }


def detection_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Backwards-compatible wrapper returning evaluation metrics."""
    return evaluate_detector(
        model,
        loader,
        device,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
    )


def _render_tensorboard_preview_grid(
    model: nn.Module,
    dataset: Subset | CocoDetectionDataset,
    device: torch.device,
    max_images: int = 4,
    confidence_threshold: float = 0.25,
) -> torch.Tensor | None:
    """Render up to max_images validation samples with GT (green) & pred (orange) boxes."""
    if len(dataset) == 0:
        return None

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    panels: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for idx in range(min(max_images, len(dataset))):
            img_tensor, target = dataset[idx]
            output = model(img_tensor.unsqueeze(0).to(device))[0].cpu()
            h, w = img_tensor.shape[-2:]
            pred_boxes, pred_scores = decode_predictions(
                output, h, w, confidence_threshold=confidence_threshold
            )

            rgb = img_tensor.permute(1, 2, 0).numpy()
            rgb = np.clip((rgb * std + mean) * 255.0, 0, 255).astype(np.uint8).copy()

            for box in target["boxes"].tolist():
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 210, 0), 2)

            for box, score in zip(pred_boxes.tolist(), pred_scores.tolist()):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(rgb, (x1, y1), (x2, y2), (255, 130, 0), 2)
                cv2.putText(
                    rgb,
                    f"{score:.2f}",
                    (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 130, 0),
                    1,
                    cv2.LINE_AA,
                )
            panels.append(rgb)

    canvas = np.concatenate(panels, axis=1)
    return torch.from_numpy(canvas.transpose(2, 0, 1)).to(torch.uint8)


class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def run(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.image_size % 16 != 0:
        raise ValueError("--image-size must be divisible by 16.")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    image_size = (args.image_size, args.image_size)
    sources_path = Path(args.sources) if getattr(args, "sources", None) else None

    base_dataset = CocoDetectionDataset(
        args.annotations, args.images, image_size=image_size, augment=False
    )
    if len(base_dataset) < 3:
        raise RuntimeError("At least three images are required for a group-aware split.")

    split_result = group_train_val_test_split(
        base_dataset.images,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        image_root=args.images,
        sources_path=sources_path,
    )
    train_indices = split_result["train"]
    val_indices = split_result["val"]
    test_indices = split_result["test"]

    split_manifest_path = Path(args.split_manifest)
    save_split_manifest(
        base_dataset.images,
        split_result,
        split_manifest_path,
        image_root=args.images,
        sources_path=sources_path,
    )

    train_base = CocoDetectionDataset(
        args.annotations, args.images, image_size=image_size, augment=True
    )
    val_base = CocoDetectionDataset(
        args.annotations, args.images, image_size=image_size, augment=False
    )
    train_dataset = Subset(train_base, train_indices)
    val_dataset = Subset(val_base, val_indices)
    test_dataset = Subset(val_base, test_indices) if test_indices else None

    eff_batch = max(1, min(args.batch_size, len(train_dataset)))
    train_loader = DataLoader(
        train_dataset,
        batch_size=eff_batch,
        shuffle=True,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, min(args.batch_size, len(val_dataset))),
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    test_loader = (
        DataLoader(
            test_dataset,
            batch_size=max(1, min(args.batch_size, len(test_dataset))),
            shuffle=False,
            num_workers=0,
            collate_fn=detection_collate_fn,
        )
        if test_dataset is not None
        else None
    )

    width = getattr(args, "width", 32)
    model = GridDetector(width=width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    stopper = EarlyStopping(args.patience)
    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    # TensorBoard event files have a long generated name.  Use the Windows
    # extended-length prefix so valid nested run directories do not fail at 260 chars.
    writer_path = str(log_dir)
    if os.name == "nt" and not writer_path.startswith("\\\\?\\"):
        writer_path = "\\\\?\\" + writer_path
    writer = SummaryWriter(writer_path)

    output_path = Path(args.output)
    metrics_path = Path(args.metrics)
    eval_path = Path(getattr(args, "eval_output", metrics_path.with_name("evaluation.json")))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    start_epoch = 0
    best_val_loss = float("inf")

    resume_path = getattr(args, "resume", None)
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf"))))
        history = list(ckpt.get("history", []))
        print(f"Resumed checkpoint {resume_path} from epoch {start_epoch}")

    # Infer actual grid size from forward pass shape.
    with torch.no_grad():
        dummy = torch.zeros((1, 3, args.image_size, args.image_size), device=device)
        grid_size = int(model(dummy).shape[-1])

    print(
        f"Device: {device}; train={len(train_dataset)}, val={len(val_dataset)}, "
        f"test={len(test_indices)}; groups={split_result['unique_groups']}; "
        f"grid={grid_size}x{grid_size}; batch_size={eff_batch}"
    )

    for epoch in range(start_epoch, start_epoch + args.epochs):
        model.train()
        train_loss_sum = objectness_sum = box_sum = 0.0
        train_batches = collision_count = 0

        for images, targets in train_loader:
            images = images.to(device)
            encoded, positive, collisions = encode_targets(
                targets, grid_size, args.image_size, args.image_size, device
            )
            collision_count += collisions

            optimizer.zero_grad(set_to_none=True)
            predictions = model(images)
            loss, objectness_loss, box_loss = detector_loss(
                predictions, encoded, positive
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            train_loss_sum += float(loss.item())
            objectness_sum += float(objectness_loss.item())
            box_sum += float(box_loss.item())
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)
        train_obj_loss = objectness_sum / max(train_batches, 1)
        train_box_loss = box_sum / max(train_batches, 1)

        model.eval()
        val_loss_sum = val_obj_sum = val_box_sum = 0.0
        val_batches = val_collisions = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                encoded, positive, collisions = encode_targets(
                    targets, grid_size, args.image_size, args.image_size, device
                )
                predictions = model(images)
                loss, objectness_loss, box_loss = detector_loss(
                    predictions, encoded, positive
                )
                val_loss_sum += float(loss.item())
                val_obj_sum += float(objectness_loss.item())
                val_box_sum += float(box_loss.item())
                val_batches += 1
                val_collisions += collisions

        val_loss = val_loss_sum / max(val_batches, 1)
        val_obj_loss = val_obj_sum / max(val_batches, 1)
        val_box_loss = val_box_sum / max(val_batches, 1)
        scheduler.step(val_loss)

        val_eval = evaluate_detector(
            model,
            val_loader,
            device,
            confidence_threshold=args.conf_threshold,
            nms_iou=args.nms_iou,
        )

        writer.add_scalar("loss/train_total", train_loss, epoch + 1)
        writer.add_scalar("loss/validation_total", val_loss, epoch + 1)
        writer.add_scalar("loss/train_objectness", train_obj_loss, epoch + 1)
        writer.add_scalar("loss/train_box", train_box_loss, epoch + 1)
        writer.add_scalar("loss/validation_objectness", val_obj_loss, epoch + 1)
        writer.add_scalar("loss/validation_box", val_box_loss, epoch + 1)
        writer.add_scalar("metrics/val_precision_iou50", val_eval["precision_iou50"], epoch + 1)
        writer.add_scalar("metrics/val_recall_iou50", val_eval["recall_iou50"], epoch + 1)
        writer.add_scalar("metrics/val_f1_iou50", val_eval["f1_iou50"], epoch + 1)
        writer.add_scalar("metrics/val_ap_50", val_eval["ap_50"], epoch + 1)
        writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch + 1)

        preview_grid = _render_tensorboard_preview_grid(
            model, val_dataset, device, max_images=4, confidence_threshold=args.conf_threshold
        )
        if preview_grid is not None:
            writer.add_image("validation/predictions_vs_gt", preview_grid, global_step=epoch + 1)

        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_objectness_loss": round(train_obj_loss, 5),
            "train_box_loss": round(train_box_loss, 5),
            "val_objectness_loss": round(val_obj_loss, 5),
            "val_box_loss": round(val_box_loss, 5),
            "val_precision_iou50": val_eval["precision_iou50"],
            "val_recall_iou50": val_eval["recall_iou50"],
            "val_f1_iou50": val_eval["f1_iou50"],
            "val_ap_50": val_eval["ap_50"],
            "lr": optimizer.param_groups[0]["lr"],
            "train_grid_collisions": collision_count,
            "val_grid_collisions": val_collisions,
        }
        history.append(row)
        print(row)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "model_name": "GridDetector",
                    "model_config": {"width": width, "stride": model.stride},
                    "num_classes": 1,
                    "image_size": args.image_size,
                    "grid_size": grid_size,
                    "classes": ["background", "industrial_robotic_arm"],
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                output_path,
            )

        if stopper.step(val_loss):
            print("Early stopping triggered.")
            break

    writer.close()
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Evaluate the best saved checkpoint safely (weights_only=True).
    checkpoint = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_metrics = evaluate_detector(
        model,
        val_loader,
        device,
        confidence_threshold=args.conf_threshold,
        nms_iou=args.nms_iou,
    )
    test_metrics = (
        evaluate_detector(
            model,
            test_loader,
            device,
            confidence_threshold=args.conf_threshold,
            nms_iou=args.nms_iou,
        )
        if test_loader is not None
        else None
    )

    primary = test_metrics if test_metrics is not None else val_metrics
    summary = {
        **primary,
        "evaluated_split": "test" if test_metrics is not None else "val",
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_val_loss": round(best_val_loss, 5),
        "best_epoch": int(checkpoint.get("epoch", len(history))),
        "train_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "test_images": len(test_indices),
        "dataset_images": len(base_dataset),
        "unique_groups": split_result["unique_groups"],
        "split_manifest": str(split_manifest_path),
        "checkpoint_path": str(output_path),
    }
    eval_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Best checkpoint: {output_path} (epoch {summary['best_epoch']})")
    print(f"Epoch metrics: {metrics_path}")
    print(f"Evaluation summary: {eval_path}")
    print(f"TensorBoard logs: {args.log_dir}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train custom FPN GridDetector on verified COCO dataset.")
    parser.add_argument("--annotations", default=str(DEFAULT_CLEAN_ANN))
    parser.add_argument("--images", default=str(DEFAULT_FRESH_IMAGES))
    parser.add_argument("--sources", default=str(DEFAULT_FRESH_SOURCES))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume training from.")
    parser.add_argument("--output", default=str(DEFAULT_RUN_DIR / "best_detector.pt"))
    parser.add_argument("--metrics", default=str(DEFAULT_RUN_DIR / "detector_metrics.json"))
    parser.add_argument("--eval-output", default=str(DEFAULT_RUN_DIR / "evaluation.json"))
    parser.add_argument("--split-manifest", default=str(DEFAULT_RUN_DIR / "splits.json"))
    parser.add_argument("--log-dir", default=str(DEFAULT_RUN_DIR / "detector_tensorboard"))
    return parser


if __name__ == "__main__":
    run(build_arg_parser().parse_args())
