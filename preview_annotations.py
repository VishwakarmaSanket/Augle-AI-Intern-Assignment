import json
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images"
COCO_PATH = ROOT / "annotations" / "instances.json"
OUTPUT_DIR = ROOT / "runs" / "annotation_preview"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(COCO_PATH, encoding="utf-8") as f:
    coco = json.load(f)

annotations_by_image = {}

for ann in coco["annotations"]:
    annotations_by_image.setdefault(ann["image_id"], []).append(ann)

for item in coco["images"][:12]:
    path = IMAGE_DIR / item["file_name"]
    image = cv2.imread(str(path))

    if image is None:
        continue

    for ann in annotations_by_image.get(item["id"], []):
        x, y, w, h = ann["bbox"]

        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"Score: {ann.get('score', 0):.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    output = OUTPUT_DIR / item["file_name"]
    cv2.imwrite(str(output), image)
    print(f"Saved: {output}")

print(f"\nPreview images saved to: {OUTPUT_DIR}")
