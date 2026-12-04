"""Create a human-review package for a COCO object-detection dataset.

Outputs:
  audit_output/contact_sheets/contact_sheet_001.jpg, ...
  audit_output/review.csv

Review each image and fill:
  decision: KEEP, CORRECT_BOX, REMOVE, NEGATIVE, UNCERTAIN
  object_present: YES, NO, UNCERTAIN
  box_review: OK, FIX, MISSING, NOT_APPLICABLE
  notes: free text

The script does not modify the source images or COCO JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


VALID_DECISIONS = {"KEEP", "CORRECT_BOX", "REMOVE", "NEGATIVE", "UNCERTAIN"}


def load_coco(annotation_path: Path):
    with annotation_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    image_rows = sorted(coco.get("images", []), key=lambda row: row["id"])
    annotations_by_image = {int(row["id"]): [] for row in image_rows}

    for ann in coco.get("annotations", []):
        image_id = int(ann["image_id"])
        if image_id in annotations_by_image:
            annotations_by_image[image_id].append(ann)

    categories = {
        int(row["id"]): row.get("name", f"category_{row['id']}")
        for row in coco.get("categories", [])
    }
    return coco, image_rows, annotations_by_image, categories


def fit_image(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    x_offset = (width - new_w) // 2
    y_offset = (height - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas, scale, x_offset, y_offset


def draw_tile(image_path, image_info, annotations, categories,
              tile_width=340, image_height=230):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        tile = np.full((image_height + 54, tile_width, 3), 235, np.uint8)
        cv2.putText(tile, "IMAGE MISSING", (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
        return tile

    # Keep the image area the same width as the footer so the tile can stack.
    fitted, scale, xoff, yoff = fit_image(image, tile_width, image_height)

    for ann in annotations:
        x, y, w, h = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
        x1 = int(round(x * scale)) + xoff
        y1 = int(round(y * scale)) + yoff
        x2 = int(round((x + w) * scale)) + xoff
        y2 = int(round((y + h) * scale)) + yoff
        cv2.rectangle(fitted, (x1, y1), (x2, y2), (0, 180, 0), 2)
        category = categories.get(int(ann.get("category_id", -1)), "unknown")
        cv2.putText(
            fitted, category[:22], (max(2, x1), max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 130, 0), 1, cv2.LINE_AA
        )

    footer = np.full((54, tile_width, 3), 250, dtype=np.uint8)
    filename = str(image_info.get("file_name", "unknown"))
    image_id = image_info.get("id", "?")
    label = f"ID {image_id} | boxes: {len(annotations)}"
    cv2.putText(footer, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(footer, filename[:48], (8, 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([fitted, footer])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="annotations/instances.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--output", default="audit_output")
    parser.add_argument("--per-sheet", type=int, default=12)
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()

    annotation_path = Path(args.annotations)
    image_root = Path(args.images)
    output_root = Path(args.output)
    sheets_dir = output_root / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    coco, images, annotations_by_image, categories = load_coco(annotation_path)
    if not images:
        raise SystemExit("No images found in COCO JSON.")
    if args.per_sheet < 1 or args.columns < 1:
        raise SystemExit("--per-sheet and --columns must be positive.")

    tile_width = 340
    tile_height = 284
    rows_per_sheet = math.ceil(args.per_sheet / args.columns)
    sheet_rows = []

    csv_path = output_root / "review.csv"
    fields = [
        "image_id", "file_name", "image_path", "width", "height",
        "annotation_count", "category_names", "decision",
        "object_present", "box_review", "notes"
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for index, image_info in enumerate(images):
            image_id = int(image_info["id"])
            anns = annotations_by_image.get(image_id, [])
            names = sorted({
                categories.get(int(ann.get("category_id", -1)), "unknown")
                for ann in anns
            })
            filename = str(image_info.get("file_name", ""))
            image_path = image_root / filename

            writer.writerow({
                "image_id": image_id,
                "file_name": filename,
                "image_path": str(image_path),
                "width": image_info.get("width", ""),
                "height": image_info.get("height", ""),
                "annotation_count": len(anns),
                "category_names": ";".join(names),
                "decision": "UNCERTAIN",
                "object_present": "UNCERTAIN",
                "box_review": "NOT_APPLICABLE" if not anns else "FIX",
                "notes": "",
            })

            tile = draw_tile(image_path, image_info, anns, categories,
                             tile_width=tile_width,
                             image_height=tile_height - 54)
            sheet_rows.append(tile)

            if len(sheet_rows) == args.per_sheet or index == len(images) - 1:
                current_sheet = (index // args.per_sheet) + 1
                actual_rows = math.ceil(len(sheet_rows) / args.columns)
                canvas = np.full(
                    (actual_rows * tile_height,
                     args.columns * tile_width, 3),
                    238, dtype=np.uint8
                )
                for tile_index, tile_image in enumerate(sheet_rows):
                    row = tile_index // args.columns
                    col = tile_index % args.columns
                    y = row * tile_height
                    x = col * tile_width
                    canvas[y:y + tile_height, x:x + tile_width] = tile_image
                output_path = sheets_dir / f"contact_sheet_{current_sheet:03d}.jpg"
                cv2.imwrite(str(output_path), canvas,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                print(f"Created {output_path} ({len(sheet_rows)} images)")
                sheet_rows = []

    summary = {
        "images": len(images),
        "annotations": len(coco.get("annotations", [])),
        "categories": categories,
        "contact_sheets": math.ceil(len(images) / args.per_sheet),
        "review_csv": str(csv_path),
        "source_annotation_file": str(annotation_path),
        "note": "Source COCO JSON and images were not modified."
    }
    (output_root / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nAudit package created.")
    print(f"Images: {len(images)}")
    print(f"Annotations: {len(coco.get('annotations', []))}")
    print(f"Review sheet: {csv_path}")
    print(f"Contact sheets: {sheets_dir}")
    print("Edit review.csv decisions after inspecting each contact sheet.")


if __name__ == "__main__":
    main()
