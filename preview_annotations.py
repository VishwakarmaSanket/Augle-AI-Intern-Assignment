"""Quick visual preview of bounding boxes overlaid on dataset images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent


def main(
    annotations_path: Path,
    image_dir: Path,
    output_dir: Path,
    limit: int = 12,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    with annotations_path.open(encoding="utf-8") as f:
        coco = json.load(f)

    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    saved = 0
    for item in coco.get("images", [])[:limit]:
        path = image_dir / item["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            continue

        for ann in annotations_by_image.get(int(item["id"]), []):
            x, y, w, h = ann["bbox"]
            x1, y1 = int(round(x)), int(round(y))
            x2, y2 = int(round(x + w)), int(round(y + h))
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = (
                f"Score: {ann['score']:.2f}"
                if ann.get("score") is not None
                else f"ID #{ann.get('id', '?')}"
            )
            cv2.putText(
                image,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        output = output_dir / item["file_name"]
        cv2.imwrite(str(output), image)
        saved += 1
        print(f"Saved: {output}")

    print(f"\nPreview images saved to: {output_dir}")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render annotation bounding box previews.")
    parser.add_argument("--annotations", default=str(ROOT / "annotations" / "fresh_instances_cleaned.json"))
    parser.add_argument("--images", default=str(ROOT / "data" / "fresh_images"))
    parser.add_argument("--output-dir", default=str(ROOT / "runs" / "fresh" / "annotation_preview"))
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    main(Path(args.annotations), Path(args.images), Path(args.output_dir), limit=args.limit)
