"""Standalone inference CLI for the from-scratch FPN GridDetector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from train import GridDetector, decode_predictions

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_detector(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[GridDetector, dict[str, Any], torch.device]:
    """Load a trained GridDetector checkpoint safely using weights_only=True."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    model_cfg = ckpt.get("model_config", {})
    width = int(model_cfg.get("width", 32))
    model = GridDetector(width=width).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt, device


def preprocess_bgr_image(image_bgr: np.ndarray, image_size: int) -> torch.Tensor:
    """Convert BGR OpenCV image to normalized [1, 3, H, W] float tensor."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size))
    normalized = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(normalized.transpose(2, 0, 1).copy()).unsqueeze(0).float()


def predict_image(
    model: GridDetector,
    image_path: str | Path,
    device: torch.device,
    image_size: int = 512,
    confidence_threshold: float = 0.25,
    nms_iou: float = 0.45,
    class_name: str = "industrial_robotic_arm",
    output_image_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run inference on one image and map boxes back to original pixel coordinates."""
    path = Path(image_path)
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read input image: {path}")

    orig_h, orig_w = image_bgr.shape[:2]
    tensor = preprocess_bgr_image(image_bgr, image_size=image_size).to(device)

    with torch.no_grad():
        raw_pred = model(tensor)[0].cpu()

    boxes_resized, scores = decode_predictions(
        raw_pred,
        image_height=image_size,
        image_width=image_size,
        confidence_threshold=confidence_threshold,
        nms_iou=nms_iou,
    )

    scale_x = orig_w / float(image_size)
    scale_y = orig_h / float(image_size)
    detections: list[dict[str, Any]] = []
    annotated = image_bgr.copy()
    thickness = max(2, min(6, round(max(orig_w, orig_h) / 600)))
    font_scale = max(0.5, min(1.0, max(orig_w, orig_h) / 1800.0))

    for box, score in zip(boxes_resized.tolist(), scores.tolist()):
        x1 = round(max(0.0, min(float(orig_w), box[0] * scale_x)), 2)
        y1 = round(max(0.0, min(float(orig_h), box[1] * scale_y)), 2)
        x2 = round(max(0.0, min(float(orig_w), box[2] * scale_x)), 2)
        y2 = round(max(0.0, min(float(orig_h), box[3] * scale_y)), 2)
        w = round(max(0.0, x2 - x1), 2)
        h = round(max(0.0, y2 - y1), 2)
        if w <= 0 or h <= 0:
            continue

        detections.append({
            "class_name": class_name,
            "score": round(float(score), 4),
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_xywh": [x1, y1, w, h],
        })

        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (0, 140, 255), thickness)
        label = f"{class_name} {score:.2f}"
        cv2.putText(
            annotated,
            label,
            (ix1, max(22, iy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 140, 255),
            max(1, thickness // 2),
            cv2.LINE_AA,
        )

    if output_image_path is not None:
        out_img = Path(output_image_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94])

    return {
        "file_name": path.name,
        "input_path": str(path),
        "width": orig_w,
        "height": orig_h,
        "num_detections": len(detections),
        "detections": detections,
        "annotated_image": str(output_image_path) if output_image_path else None,
    }


def run_inference(
    checkpoint_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
    json_out: str | Path | None = None,
    confidence_threshold: float = 0.25,
    nms_iou: float = 0.45,
    cpu: bool = False,
) -> dict[str, Any]:
    """Run inference on a single image file or directory of images."""
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model, ckpt, device = load_detector(checkpoint_path, device=device)
    image_size = int(ckpt.get("image_size", 512))
    classes = ckpt.get("classes", ["background", "industrial_robotic_arm"])
    class_name = classes[1] if len(classes) > 1 else "industrial_robotic_arm"

    src = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if src.is_file():
        image_files = [src]
    elif src.is_dir():
        image_files = sorted(
            p for p in src.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path does not exist: {src}")

    if not image_files:
        raise ValueError(f"No supported image files found under: {src}")

    results = []
    for img_path in image_files:
        out_img = out_dir / f"pred_{img_path.stem}.jpg"
        res = predict_image(
            model,
            img_path,
            device=device,
            image_size=image_size,
            confidence_threshold=confidence_threshold,
            nms_iou=nms_iou,
            class_name=class_name,
            output_image_path=out_img,
        )
        results.append(res)

    summary = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "image_size": image_size,
        "confidence_threshold": confidence_threshold,
        "nms_iou": nms_iou,
        "images_processed": len(results),
        "total_detections": sum(r["num_detections"] for r in results),
        "predictions": results,
    }
    json_path = Path(json_out) if json_out else (out_dir / "predictions.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference with trained GridDetector.")
    parser.add_argument("--checkpoint", default="runs/fresh/best_detector.pt")
    parser.add_argument("--input", required=True, help="Image file or directory path.")
    parser.add_argument("--output-dir", default="runs/fresh/predictions")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    out = run_inference(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        output_dir=args.output_dir,
        json_out=args.json_out,
        confidence_threshold=args.confidence,
        nms_iou=args.nms_iou,
        cpu=args.cpu,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "predictions"}, indent=2))
