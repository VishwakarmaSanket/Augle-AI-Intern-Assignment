"""Unit and end-to-end smoke tests for train.py, predict.py, and visualize_predictions.py."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import predict as pr
import train as tr
import visualize_predictions as vp


def _create_synthetic_coco_dataset(tmp_path: Path, count: int = 8) -> tuple[Path, Path, Path]:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    images = []
    annotations = []
    sources = []

    for i in range(count):
        fname = f"arm_{i + 1:04d}.jpg"
        arr = np.full((256, 320, 3), 25 + i * 10, dtype=np.uint8)
        # Draw a bright rectangular synthetic target matching GT box.
        x, y, w, h = 40 + i * 12, 40 + i * 8, 90, 90
        arr[y : y + h, x : x + w] = [220, 120, 40]
        p = img_dir / fname
        Image.fromarray(arr).save(p, format="JPEG", quality=92)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()

        img_id = i + 1
        images.append({"id": img_id, "file_name": fname, "width": 320, "height": 256})
        annotations.append({
            "id": img_id,
            "image_id": img_id,
            "category_id": 1,
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(w * h),
            "iscrowd": 0,
        })
        sources.append({
            "file_name": fname,
            "sha256": sha,
            "source_group_id": f"synthetic_group_{i + 1}",
        })

    ann_path = tmp_path / "cleaned.json"
    ann_path.write_text(
        json.dumps({
            "info": {"annotation_stage": "human_verified_ground_truth"},
            "categories": [{"id": 1, "name": "industrial_robotic_arm"}],
            "images": images,
            "annotations": annotations,
        }),
        encoding="utf-8",
    )
    sources_path = tmp_path / "sources.json"
    sources_path.write_text(json.dumps(sources), encoding="utf-8")
    return ann_path, img_dir, sources_path


def test_grid_detector_forward_loss_and_decode():
    model = tr.GridDetector(width=16)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    assert out.shape == (2, 5, 16, 16)

    targets = [
        {"boxes": torch.tensor([[32.0, 48.0, 128.0, 160.0]], dtype=torch.float32)},
        {"boxes": torch.zeros((0, 4), dtype=torch.float32)},
    ]
    enc, pos, collisions = tr.encode_targets(targets, 16, 256, 256, torch.device("cpu"))
    assert collisions == 0
    assert int(pos.sum().item()) == 1

    loss, obj_loss, box_loss = tr.detector_loss(out, enc, pos)
    assert torch.isfinite(loss) and loss.item() > 0
    assert torch.isfinite(obj_loss) and torch.isfinite(box_loss)

    boxes, scores = tr.decode_predictions(out[0].detach(), 256, 256, confidence_threshold=0.0)
    assert boxes.ndim == 2 and boxes.shape[1] == 4
    assert len(boxes) == len(scores)


def test_train_resume_visualize_and_predict_end_to_end(tmp_path: Path):
    ann_path, img_dir, sources_path = _create_synthetic_coco_dataset(tmp_path, count=8)
    run_dir = tmp_path / "runs"

    train_args = argparse.Namespace(
        annotations=str(ann_path),
        images=str(img_dir),
        sources=str(sources_path),
        epochs=2,
        batch_size=4,
        image_size=128,
        width=16,
        val_fraction=0.2,
        test_fraction=0.2,
        lr=1e-3,
        patience=5,
        conf_threshold=0.1,
        nms_iou=0.45,
        seed=42,
        cpu=True,
        resume=None,
        output=str(run_dir / "best_detector.pt"),
        metrics=str(run_dir / "detector_metrics.json"),
        eval_output=str(run_dir / "evaluation.json"),
        split_manifest=str(run_dir / "splits.json"),
        log_dir=str(run_dir / "tb"),
    )
    summary = tr.run(train_args)

    assert (run_dir / "best_detector.pt").is_file()
    assert (run_dir / "detector_metrics.json").is_file()
    assert (run_dir / "evaluation.json").is_file()
    assert (run_dir / "splits.json").is_file()
    assert "ap_50" in summary and "map_50_95" in summary and "f1_iou50" in summary
    assert "mean_matched_iou" in summary and "mean_best_gt_iou" in summary
    assert summary["train_images"] + summary["validation_images"] + summary["test_images"] == 8

    # Resume for 1 additional epoch
    train_args.resume = str(run_dir / "best_detector.pt")
    train_args.epochs = 1
    tr.run(train_args)
    history = json.loads((run_dir / "detector_metrics.json").read_text(encoding="utf-8"))
    assert len(history) <= 3 and len(history) >= 2

    # Standalone inference on original-resolution directory
    pred_dir = run_dir / "predictions"
    inf_summary = pr.run_inference(
        checkpoint_path=run_dir / "best_detector.pt",
        input_path=img_dir,
        output_dir=pred_dir,
        confidence_threshold=0.05,
        cpu=True,
    )
    assert inf_summary["images_processed"] == 8
    assert (pred_dir / "predictions.json").is_file()
    assert (pred_dir / "pred_arm_0001.jpg").is_file()
    for pred_rec in inf_summary["predictions"]:
        assert pred_rec["width"] == 320 and pred_rec["height"] == 256

    # Group-split validation/test visualizer
    diag_dir = run_dir / "diagnostics"
    vp.main(
        argparse.Namespace(
            annotations=str(ann_path),
            images=str(img_dir),
            sources=str(sources_path),
            split_manifest=str(run_dir / "splits.json"),
            split="test",
            checkpoint=str(run_dir / "best_detector.pt"),
            output_dir=str(diag_dir),
            image_size=128,
            val_fraction=0.2,
            test_fraction=0.2,
            seed=42,
            confidence=0.1,
            nms_iou=0.45,
            count=5,
            cpu=True,
        )
    )
    assert any(diag_dir.glob("test_*.jpg"))


def test_compute_ap_for_iou_perfect_and_miss():
    gt = torch.tensor([[10.0, 10.0, 100.0, 100.0]], dtype=torch.float32)
    perfect_boxes = torch.tensor([[10.0, 10.0, 100.0, 100.0]], dtype=torch.float32)
    perfect_scores = torch.tensor([0.95], dtype=torch.float32)
    ap_perfect, pr_pts = tr._compute_ap_for_iou([(perfect_boxes, perfect_scores, gt)], 0.50)
    assert ap_perfect == 1.0
    assert pr_pts[0]["precision"] == 1.0 and pr_pts[0]["recall"] == 1.0

    miss_boxes = torch.tensor([[200.0, 200.0, 250.0, 250.0]], dtype=torch.float32)
    miss_scores = torch.tensor([0.90], dtype=torch.float32)
    ap_miss, _ = tr._compute_ap_for_iou([(miss_boxes, miss_scores, gt)], 0.50)
    assert ap_miss == 0.0


def test_balanced_detector_loss_raises_positive_confidence():
    torch.manual_seed(0)
    model = tr.GridDetector(width=16)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    x = torch.zeros((2, 3, 128, 128), dtype=torch.float32)
    x[0, :, 24:88, 24:88] = 2.0
    x[1, :, 48:112, 48:112] = 2.5
    targets = [
        {"boxes": torch.tensor([[24.0, 24.0, 88.0, 88.0]], dtype=torch.float32)},
        {"boxes": torch.tensor([[48.0, 48.0, 112.0, 112.0]], dtype=torch.float32)},
    ]
    enc, pos, _ = tr.encode_targets(targets, 8, 128, 128, torch.device("cpu"))

    model.train()
    for _ in range(30):
        opt.zero_grad()
        pred = model(x)
        loss, _, _ = tr.detector_loss(pred, enc, pos)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        obj_probs = torch.sigmoid(model(x)[:, 0])
        assert float(obj_probs[pos].mean().item()) > 0.50
        assert float(obj_probs[~pos].mean().item()) < 0.25
