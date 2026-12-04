"""Build a cleaned COCO dataset from a human-reviewed audit CSV.

Broad target scope:
- Industrial robotic arms
- Collaborative robotic arms (cobots)
- Laboratory robotic arms

The script refuses to use proposed decisions until human_verified is YES.
It never modifies the source COCO JSON or source images.

CSV columns expected:
  image_id, proposed_status, human_verified, reason

Allowed proposed_status values after review:
  KEEP, CORRECT_BOX, REMOVE, NEGATIVE, UNCERTAIN

For CORRECT_BOX, provide --corrected-boxes JSON:
{
  "12": [
    {"category_id": 1, "bbox": [x, y, width, height]}
  ]
}
Coordinates must be in original image pixels (COCO xywh).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


ALLOWED = {"KEEP", "CORRECT_BOX", "REMOVE", "NEGATIVE", "UNCERTAIN"}


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_review(path: Path):
    decisions = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image_id", "proposed_status", "human_verified"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Review CSV missing columns: {sorted(missing)}")

        for row in reader:
            image_id = int(row["image_id"])
            status = (row.get("proposed_status") or "").strip().upper()
            verified = (row.get("human_verified") or "").strip().upper()
            if verified not in {"YES", "Y", "TRUE", "1"}:
                raise ValueError(
                    f"Image {image_id} is not human-verified. "
                    "Review every row and set human_verified=YES."
                )
            if status not in ALLOWED:
                raise ValueError(
                    f"Image {image_id} has invalid proposed_status={status!r}. "
                    f"Allowed: {sorted(ALLOWED)}"
                )
            if image_id in decisions:
                raise ValueError(f"Duplicate image_id in review CSV: {image_id}")
            decisions[image_id] = {
                "status": status,
                "reason": (row.get("reason") or row.get("notes") or "").strip()
            }
    return decisions


def validate_bbox(bbox, width, height, image_id):
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"Image {image_id}: bbox must be [x,y,w,h]")
    x, y, w, h = [float(v) for v in bbox]
    if not all(map(lambda v: v == v and abs(v) != float("inf"), [x, y, w, h])):
        raise ValueError(f"Image {image_id}: bbox contains non-finite values")
    if w <= 0 or h <= 0:
        raise ValueError(f"Image {image_id}: bbox has non-positive dimensions")
    if x < 0 or y < 0 or x + w > width + 1e-3 or y + h > height + 1e-3:
        raise ValueError(
            f"Image {image_id}: bbox {bbox} outside image bounds {width}x{height}"
        )
    return [x, y, w, h]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="annotations/instances.json")
    parser.add_argument("--review-csv", default="audit_triage_proposal.csv")
    parser.add_argument("--corrected-boxes", default=None)
    parser.add_argument("--output", default="annotations/instances_cleaned.json")
    parser.add_argument("--report", default="audit_output/cleaning_report.json")
    args = parser.parse_args()

    source = read_json(Path(args.annotations))
    decisions = load_review(Path(args.review_csv))
    corrected = read_json(Path(args.corrected_boxes)) if args.corrected_boxes else {}

    source_images = source.get("images", [])
    source_anns = source.get("annotations", [])
    image_by_id = {int(im["id"]): im for im in source_images}
    if len(image_by_id) != len(source_images):
        raise ValueError("Source COCO has duplicate image IDs.")

    missing_ids = set(image_by_id) - set(decisions)
    extra_ids = set(decisions) - set(image_by_id)
    if missing_ids or extra_ids:
        raise ValueError(
            f"Review CSV must cover every image exactly. "
            f"Missing IDs: {sorted(missing_ids)[:20]}; "
            f"unknown IDs: {sorted(extra_ids)[:20]}"
        )

    anns_by_image = {image_id: [] for image_id in image_by_id}
    for ann in source_anns:
        image_id = int(ann["image_id"])
        if image_id in anns_by_image:
            anns_by_image[image_id].append(ann)

    kept_images = []
    kept_annotations = []
    counts = Counter()
    next_ann_id = 1

    for image_id in sorted(image_by_id):
        info = image_by_id[image_id]
        decision = decisions[image_id]["status"]
        counts[decision] += 1

        if decision in {"REMOVE", "UNCERTAIN"}:
            continue

        if decision == "NEGATIVE":
            kept_images.append(dict(info))
            continue

        if decision == "KEEP":
            anns = anns_by_image[image_id]
            if not anns:
                raise ValueError(
                    f"Image {image_id} marked KEEP but has no annotation. "
                    "Use CORRECT_BOX with corrected boxes or NEGATIVE."
                )
            selected = [dict(a) for a in anns]

        elif decision == "CORRECT_BOX":
            if str(image_id) not in corrected:
                raise ValueError(
                    f"Image {image_id} marked CORRECT_BOX but no entry exists "
                    "in --corrected-boxes JSON."
                )
            selected = []
            for item in corrected[str(image_id)]:
                category_id = int(item["category_id"])
                if category_id not in {int(c["id"]) for c in source.get("categories", [])}:
                    raise ValueError(
                        f"Image {image_id}: unknown category_id {category_id}"
                    )
                bbox = validate_bbox(
                    item["bbox"], int(info["width"]), int(info["height"]), image_id
                )
                x, y, w, h = bbox
                selected.append({
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "area": float(w * h),
                    "iscrowd": 0,
                })
            if not selected:
                raise ValueError(f"Image {image_id}: CORRECT_BOX has no boxes.")

        else:
            raise AssertionError(decision)

        kept_images.append(dict(info))
        for ann in selected:
            bbox = validate_bbox(
                [float(v) for v in ann["bbox"]],
                int(info["width"]), int(info["height"]), image_id
            )
            ann["bbox"] = bbox
            ann["image_id"] = image_id
            ann["area"] = float(bbox[2] * bbox[3])
            ann["id"] = next_ann_id
            next_ann_id += 1
            kept_annotations.append(ann)

    kept_image_ids = {int(im["id"]) for im in kept_images}
    if any(int(a["image_id"]) not in kept_image_ids for a in kept_annotations):
        raise RuntimeError("Internal error: orphan annotations remain.")

    cleaned = dict(source)
    cleaned["images"] = kept_images
    cleaned["annotations"] = kept_annotations

    # Keep only categories referenced by annotations (the target category is retained
    # even for an all-negative reviewed subset).
    used_categories = {int(a["category_id"]) for a in kept_annotations}
    cleaned["categories"] = [
        c for c in source.get("categories", [])
        if int(c["id"]) in used_categories or len(used_categories) == 0
    ]

    output_path = Path(args.output)
    report_path = Path(args.report)
    write_json(output_path, cleaned)

    report = {
        "target_scope": [
            "industrial robotic arms",
            "collaborative robotic arms (cobots)",
            "laboratory robotic arms"
        ],
        "source_images": len(source_images),
        "source_annotations": len(source_anns),
        "cleaned_images": len(kept_images),
        "cleaned_annotations": len(kept_annotations),
        "decision_counts": dict(counts),
        "negative_images_retained": counts["NEGATIVE"],
        "corrected_images": counts["CORRECT_BOX"],
        "removed_or_uncertain_images": counts["REMOVE"] + counts["UNCERTAIN"],
        "output_annotations": str(output_path),
        "note": "Only human-verified CSV decisions were applied."
    }
    write_json(report_path, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
