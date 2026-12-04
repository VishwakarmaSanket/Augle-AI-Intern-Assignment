"""Visualize validation predictions from the custom grid detector."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Subset

from dataset import CocoDetectionDataset
from train import GridDetector, decode_predictions


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = CocoDetectionDataset(
        args.annotations,
        args.images,
        image_size=(args.image_size, args.image_size),
        augment=False,
    )

    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    val_count = max(1, int(round(len(indices) * args.val_fraction)))
    val_indices = indices[:val_count]
    val_dataset = Subset(dataset, val_indices)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = GridDetector().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    saved = 0
    with torch.no_grad():
        for local_index in range(min(args.count, len(val_dataset))):
            image_tensor, target = val_dataset[local_index]
            prediction = model(image_tensor.unsqueeze(0).to(device))[0].cpu()

            boxes, scores = decode_predictions(
                prediction,
                args.image_size,
                args.image_size,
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
                    canvas, "GT", (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2
                )

            for box, score in zip(boxes.numpy(), scores.numpy()):
                x1, y1, x2, y2 = np.round(box).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    canvas, f"Pred {score:.2f}", (x1, min(args.image_size - 5, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2
                )

            image_id = int(target["image_id"].item())
            output_path = output_dir / f"validation_{local_index + 1:02d}_id_{image_id}.jpg"
            cv2.imwrite(str(output_path), canvas)
            saved += 1
            print(
                f"Saved {output_path} | GT boxes: {len(gt_boxes)} | "
                f"Predictions: {len(boxes)}"
            )

    print(f"\nSaved {saved} visualizations to: {output_dir}")
    print("Legend: green = ground truth; red = model prediction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="annotations/instances.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--checkpoint", default="runs/best_detector.pt")
    parser.add_argument("--output-dir", default="runs/diagnostics")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
