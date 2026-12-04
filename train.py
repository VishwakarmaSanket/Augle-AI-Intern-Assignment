"""Train a from-scratch single-class grid detector on COCO annotations.

This is a compact baseline detector, not a production YOLO implementation.
It predicts one object per grid cell, so center collisions are counted and
reported during target assignment.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import CocoDetectionDataset, detection_collate_fn


class ConvBlock(nn.Module):
    """Convolutional feature block with 2x spatial downsampling."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3,
                stride=1, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class GridDetector(nn.Module):
    """Five-stage custom CNN; output channels are objectness + xywh."""
    def __init__(self, in_channels=3, width=24):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(in_channels, width),
            ConvBlock(width, width * 2),
            ConvBlock(width * 2, width * 4),
            ConvBlock(width * 4, width * 6),
            ConvBlock(width * 6, width * 8),
        )
        self.head = nn.Sequential(
            nn.Conv2d(width * 8, width * 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 4, 5, kernel_size=1),
        )

    def forward(self, images):
        return self.head(self.backbone(images))


def encode_targets(targets, grid_size, image_height, image_width, device):
    """Assign each GT box to the grid cell containing its center."""
    batch_size = len(targets)
    encoded = torch.zeros(
        (batch_size, 4, grid_size, grid_size), dtype=torch.float32,
        device=device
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
                # Keep the larger box when two centers map to the same cell.
                old_area = (
                    encoded[batch_index, 2, grid_y, grid_x]
                    * encoded[batch_index, 3, grid_y, grid_x]
                )
                new_area = (box_width / image_width) * (
                    box_height / image_height
                )
                if new_area <= old_area:
                    continue

            positive[batch_index, grid_y, grid_x] = True
            encoded[batch_index, 0, grid_y, grid_x] = (
                center_x / cell_width - grid_x
            )
            encoded[batch_index, 1, grid_y, grid_x] = (
                center_y / cell_height - grid_y
            )
            encoded[batch_index, 2, grid_y, grid_x] = box_width / image_width
            encoded[batch_index, 3, grid_y, grid_x] = box_height / image_height

    return encoded, positive, collisions


def detector_loss(predictions, encoded_targets, positive_mask,
                  positive_weight=12.0):
    """Combined weighted objectness BCE and positive-cell SmoothL1 box loss."""
    objectness_logits = predictions[:, 0]
    objectness_target = positive_mask.float()
    objectness_raw = nn.functional.binary_cross_entropy_with_logits(
        objectness_logits, objectness_target, reduction="none"
    )
    weights = torch.ones_like(objectness_raw)
    weights[positive_mask] = positive_weight
    objectness_loss = (objectness_raw * weights).mean()

    if positive_mask.any():
        predicted_boxes = torch.sigmoid(predictions[:, 1:5]).permute(
            0, 2, 3, 1
        )
        target_boxes = encoded_targets.permute(0, 2, 3, 1)
        box_loss = nn.functional.smooth_l1_loss(
            predicted_boxes[positive_mask],
            target_boxes[positive_mask],
            beta=0.1,
        )
    else:
        box_loss = predictions.sum() * 0.0

    total = objectness_loss + 5.0 * box_loss
    return total, objectness_loss.detach(), box_loss.detach()


def box_iou_xyxy(box, boxes):
    """IoU between one xyxy box and a collection of xyxy boxes."""
    if boxes.numel() == 0:
        return torch.zeros((0,), device=box.device)
    top_left = torch.maximum(box[:2], boxes[:, :2])
    bottom_right = torch.minimum(box[2:], boxes[:, 2:])
    intersection_wh = (bottom_right - top_left).clamp(min=0)
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
    area_a = (box[2] - box[0]).clamp(min=0) * (
        box[3] - box[1]
    ).clamp(min=0)
    area_b = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)
    return intersection / (area_a + area_b - intersection).clamp(min=1e-8)


def decode_predictions(prediction, image_height, image_width,
                       confidence_threshold=0.25, nms_iou=0.45):
    """Decode grid outputs and apply class-agnostic greedy NMS."""
    # prediction shape: [5, grid, grid]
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

    center_x = (xs.float() + offsets[:, 0]) * (
        image_width / grid_width
    )
    center_y = (ys.float() + offsets[:, 1]) * (
        image_height / grid_height
    )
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

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )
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

    kept = torch.stack(kept)
    return boxes[kept].cpu(), scores[kept].cpu()


def detection_metrics(model, loader, device, confidence_threshold=0.25,
                      iou_threshold=0.5):
    """Compute image-level greedy precision/recall at the chosen IoU."""
    model.eval()
    true_positive = false_positive = false_negative = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            height, width = images.shape[-2:]
            for index, target in enumerate(targets):
                predicted_boxes, scores = decode_predictions(
                    outputs[index].cpu(), height, width,
                    confidence_threshold=confidence_threshold
                )
                gt_boxes = target["boxes"].cpu()
                matched = set()
                order = scores.argsort(descending=True)

                for pred_index in order.tolist():
                    if len(gt_boxes) == 0:
                        false_positive += 1
                        continue
                    ious = box_iou_xyxy(
                        predicted_boxes[pred_index],
                        gt_boxes
                    )
                    if len(matched):
                        for gt_index in matched:
                            ious[gt_index] = -1
                    best_iou, best_gt = ious.max(dim=0)
                    if best_iou.item() >= iou_threshold:
                        true_positive += 1
                        matched.add(int(best_gt.item()))
                    else:
                        false_positive += 1

                false_negative += len(gt_boxes) - len(matched)

    precision = true_positive / max(
        true_positive + false_positive, 1
    )
    recall = true_positive / max(
        true_positive + false_negative, 1
    )
    return {
        "precision_iou50": precision,
        "recall_iou50": recall,
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
    }


class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value):
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    image_size = (args.image_size, args.image_size)
    base_dataset = CocoDetectionDataset(
        args.annotations, args.images,
        image_size=image_size, augment=False
    )
    if len(base_dataset) < 5:
        raise RuntimeError("At least five images are required for a train/val split.")

    indices = list(range(len(base_dataset)))
    random.Random(args.seed).shuffle(indices)
    val_count = max(1, int(round(len(indices) * args.val_fraction)))
    val_indices = indices[:val_count]
    train_indices = indices[val_count:]

    train_base = CocoDetectionDataset(
        args.annotations, args.images,
        image_size=image_size, augment=True
    )
    val_base = CocoDetectionDataset(
        args.annotations, args.images,
        image_size=image_size, augment=False
    )
    train_dataset = Subset(train_base, train_indices)
    val_dataset = Subset(val_base, val_indices)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=detection_collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=detection_collate_fn
    )

    model = GridDetector().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    stopper = EarlyStopping(args.patience)
    writer = SummaryWriter(args.log_dir)

    output_path = Path(args.output)
    metrics_path = Path(args.metrics)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    history = []
    best_val_loss = float("inf")
    grid_size = args.image_size // 32
    if args.image_size % 32 != 0:
        raise ValueError("--image-size must be divisible by 32.")

    print(
        f"Device: {device}; train images: {len(train_dataset)}; "
        f"validation images: {len(val_dataset)}; grid: {grid_size}x{grid_size}"
    )

    for epoch in range(args.epochs):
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
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            objectness_sum += objectness_loss.item()
            box_sum += box_loss.item()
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
                    targets, grid_size, args.image_size,
                    args.image_size, device
                )
                predictions = model(images)
                loss, objectness_loss, box_loss = detector_loss(
                    predictions, encoded, positive
                )
                val_loss_sum += loss.item()
                val_obj_sum += objectness_loss.item()
                val_box_sum += box_loss.item()
                val_batches += 1
                val_collisions += collisions

        val_loss = val_loss_sum / max(val_batches, 1)
        val_obj_loss = val_obj_sum / max(val_batches, 1)
        val_box_loss = val_box_sum / max(val_batches, 1)
        scheduler.step(val_loss)

        writer.add_scalar("loss/train_total", train_loss, epoch)
        writer.add_scalar("loss/validation_total", val_loss, epoch)
        writer.add_scalar("loss/train_objectness", train_obj_loss, epoch)
        writer.add_scalar("loss/train_box", train_box_loss, epoch)
        writer.add_scalar("loss/validation_objectness", val_obj_loss, epoch)
        writer.add_scalar("loss/validation_box", val_box_loss, epoch)
        writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_objectness_loss": train_obj_loss,
            "train_box_loss": train_box_loss,
            "val_objectness_loss": val_obj_loss,
            "val_box_loss": val_box_loss,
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
                    "model_name": "GridDetector",
                    "num_classes": 1,
                    "image_size": args.image_size,
                    "grid_size": grid_size,
                    "classes": ["background", "industrial_robotic_arm"],
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                },
                output_path,
            )

        if stopper.step(val_loss):
            print("Early stopping triggered.")
            break

    writer.close()
    metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Evaluate the best checkpoint, not merely the last epoch.
    checkpoint = torch.load(output_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = detection_metrics(model, val_loader, device)
    metrics["best_val_loss"] = best_val_loss
    metrics["train_images"] = len(train_dataset)
    metrics["validation_images"] = len(val_dataset)
    metrics["dataset_images"] = len(base_dataset)
    metrics_path.with_name("evaluation.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(f"Best checkpoint: {output_path}")
    print(f"Epoch metrics: {metrics_path}")
    print(f"Validation detection metrics: {metrics}")
    print(f"TensorBoard logs: {args.log_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="annotations/instances.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", default="runs/best_detector.pt")
    parser.add_argument("--metrics", default="runs/detector_metrics.json")
    parser.add_argument("--log-dir", default="runs/detector_tensorboard")
    run(parser.parse_args())
