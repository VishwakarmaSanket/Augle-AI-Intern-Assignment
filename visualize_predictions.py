"""Visualize group-aware validation/test predictions vs ground truth."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Subset

from dataset import CocoDetectionDataset, group_train_val_test_split
from predict import load_detector
from train import decode_predictions


def main(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint, device = load_detector(args.checkpoint, device=device)
    image_size = int(checkpoint.get("image_size", args.image_size))

    dataset = CocoDetectionDataset(
        args.annotations,
        args.images,
        image_size=(image_size, image_size),
        augment=False,
    )

    split_manifest_path = Path(args.split_manifest) if args.split_manifest else None
    if split_manifest_path and split_manifest_path.is_file():
        manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        id_to_idx = {int(im["id"]): idx for idx, im in enumerate(dataset.images)}
        target_ids = manifest.get("splits", {}).get(args.split, [])
        eval_indices = [id_to_idx[i] for i in target_ids if i in id_to_idx]
        if not eval_indices:
            eval_indices = [id_to_idx[i] for i in manifest.get("splits", {}).get("val", []) if i in id_to_idx]
    else:
        split = group_train_val_test_split(
            dataset.images,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
            image_root=args.images,
            sources_path=args.sources,
        )
        eval_indices = split.get(args.split) or split["val"]

    eval_dataset = Subset(dataset, eval_indices)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    saved = 0
    with torch.no_grad():
        for local_index in range(min(args.count, len(eval_dataset))):
            image_tensor, target = eval_dataset[local_index]
            prediction = model(image_tensor.unsqueeze(0).to(device))[0].cpu()

            boxes, scores = decode_predictions(
                prediction,
                image_size,
                image_size,
                confidence_threshold=args.confidence,
                nms_iou=args.nms_iou,
            )

            rgb = (image_tensor * std + mean).clamp(0, 1)
            rgb = (rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            gt_boxes = target["boxes"].cpu().numpy()
            for box in gt_boxes:
                x1, y1, x2, y2 = np.round(box).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(
                    canvas,
                    "GT",
                    (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 200, 0),
                    2,
                )

            for box, score in zip(boxes.numpy(), scores.numpy()):
                x1, y1, x2, y2 = np.round(box).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    canvas,
                    f"Pred {score:.2f}",
                    (x1, min(image_size - 5, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )

            image_id = int(target["image_id"].item())
            output_path = output_dir / f"{args.split}_{local_index + 1:02d}_id_{image_id}.jpg"
            cv2.imwrite(str(output_path), canvas)
            saved += 1
            print(
                f"Saved {output_path} | GT boxes: {len(gt_boxes)} | "
                f"Predictions: {len(boxes)}"
            )

    print(f"\nSaved {saved} {args.split} visualizations to: {output_dir}")
    print("Legend: green = ground truth; red = model prediction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize group-split GT vs predictions.")
    parser.add_argument("--annotations", default="annotations/fresh_instances_cleaned.json")
    parser.add_argument("--images", default="data/fresh_images")
    parser.add_argument("--sources", default="data/fresh_sources.json")
    parser.add_argument("--split-manifest", default="runs/fresh/splits.json")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--checkpoint", default="runs/fresh/best_detector.pt")
    parser.add_argument("--output-dir", default="runs/fresh/diagnostics")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
