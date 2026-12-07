"""Build a verified COCO ground-truth dataset from human-reviewed decisions.

Defaults strictly to isolated fresh paths (D-004):
  --annotations : annotations/fresh_instances.json
  --images      : data/fresh_images
  --sources     : data/fresh_sources.json
  --review-csv  : audit_output/fresh/review.csv
  --output      : annotations/fresh_instances_cleaned.json
  --report      : audit_output/fresh/cleaning_report.json

Refuses unverified rows (human_verified != YES), rejects malformed or orphan
annotations, strips proposal-only 'score' fields, verifies 1:1 provenance,
disk SHA-256 hashes, and D-019 license eligibility, and never modifies legacy
or source artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from collect_and_annotate import (
    DEFAULT_ANN_PATH,
    DEFAULT_IMAGE_DIR,
    DEFAULT_SOURCES_PATH,
    ROOT,
    assert_not_legacy_path,
    normalize_license,
    validate_coco,
)

ALLOWED_STATUSES = {"KEEP", "CORRECT_BOX", "REMOVE", "NEGATIVE", "UNCERTAIN"}
DEFAULT_CLEAN_OUTPUT = ROOT / "annotations" / "fresh_instances_cleaned.json"
DEFAULT_REVIEW_CSV = ROOT / "audit_output" / "fresh" / "review.csv"
DEFAULT_CORRECTED_BOXES = ROOT / "audit_output" / "fresh" / "corrected_boxes.json"
DEFAULT_CLEAN_REPORT = ROOT / "audit_output" / "fresh" / "cleaning_report.json"

PROTECTED_TRIAGE_CSVS = {
    (ROOT / "audit_triage_proposal.csv").resolve(),
}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def load_review(path: Path) -> dict[int, dict[str, str]]:
    """Load and validate human-verified review decisions from CSV."""
    if path.resolve() in PROTECTED_TRIAGE_CSVS:
        raise ValueError(
            f"Refusing to use unverified triage proposal CSV: {path}"
        )

    decisions: dict[int, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "proposed_status", "human_verified"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Review CSV missing columns: {sorted(missing)}")

        for row in reader:
            raw_id = (row.get("image_id") or "").strip()
            if not raw_id:
                raise ValueError("Review CSV contains a row with empty image_id.")
            image_id = int(raw_id)
            status = (row.get("proposed_status") or "").strip().upper()
            verified = (row.get("human_verified") or "").strip().upper()
            obj_present = (row.get("object_present") or "").strip().upper()

            if verified != "YES":
                raise ValueError(
                    f"Image {image_id} is not human-verified (human_verified={verified!r}). "
                    "Review every row and set human_verified=YES."
                )
            if status not in ALLOWED_STATUSES:
                raise ValueError(
                    f"Image {image_id} has invalid proposed_status={status!r}. "
                    f"Allowed: {sorted(ALLOWED_STATUSES)}"
                )
            if status in {"KEEP", "CORRECT_BOX"} and obj_present == "NO":
                raise ValueError(
                    f"Inconsistent review for image {image_id}: status={status} with object_present=NO."
                )
            if status == "NEGATIVE" and obj_present == "YES":
                raise ValueError(
                    f"Inconsistent review for image {image_id}: status=NEGATIVE with object_present=YES."
                )
            if image_id in decisions:
                raise ValueError(f"Duplicate image_id in review CSV: {image_id}")

            decisions[image_id] = {
                "status": status,
                "object_present": obj_present,
                "reason": (row.get("reason") or row.get("notes") or "").strip(),
            }
    return decisions


def validate_bbox(bbox: Any, width: int, height: int, image_id: int) -> list[float]:
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"Image {image_id}: bbox must be [x,y,w,h]")
    x, y, w, h = [float(v) for v in bbox]
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError(f"Image {image_id}: bbox contains non-finite values")
    if w <= 0 or h <= 0:
        raise ValueError(f"Image {image_id}: bbox has non-positive dimensions")
    if x < 0 or y < 0 or x + w > width + 1e-3 or y + h > height + 1e-3:
        raise ValueError(
            f"Image {image_id}: bbox {bbox} outside image bounds {width}x{height}"
        )
    return [x, y, w, h]


def clean_dataset(
    annotations_path: Path,
    images_dir: Path,
    sources_path: Path,
    review_csv_path: Path,
    output_path: Path,
    report_path: Path,
    corrected_boxes_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate review, provenance, hashes, and export verified COCO ground truth."""
    assert_not_legacy_path(annotations_path)
    assert_not_legacy_path(images_dir)
    assert_not_legacy_path(sources_path)
    assert_not_legacy_path(output_path)

    source = read_json(annotations_path)
    decisions = load_review(review_csv_path)
    corrected = read_json(corrected_boxes_path) if corrected_boxes_path else {}
    sources_list = read_json(sources_path)
    if not isinstance(sources_list, list):
        raise ValueError(f"Provenance file must be a JSON list: {sources_path}")

    source_by_filename: dict[str, dict[str, Any]] = {}
    for rec in sources_list:
        fname = str(rec.get("file_name", ""))
        if fname in source_by_filename:
            raise ValueError(f"Duplicate file_name in provenance file: {fname}")
        source_by_filename[fname] = rec

    source_images = source.get("images", [])
    source_anns = source.get("annotations", [])
    source_categories = source.get("categories", [])
    valid_category_ids = {int(c["id"]) for c in source_categories}
    if not valid_category_ids:
        raise ValueError("Source COCO has no categories.")

    image_by_id: dict[int, dict[str, Any]] = {}
    for im in source_images:
        img_id = int(im["id"])
        if img_id in image_by_id:
            raise ValueError("Source COCO has duplicate image IDs.")
        image_by_id[img_id] = im

    missing_ids = set(image_by_id) - set(decisions)
    extra_ids = set(decisions) - set(image_by_id)
    if missing_ids or extra_ids:
        raise ValueError(
            f"Review CSV must cover every image exactly. "
            f"Missing IDs: {sorted(missing_ids)[:20]}; "
            f"unknown IDs: {sorted(extra_ids)[:20]}"
        )

    anns_by_image: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in image_by_id}
    for ann in source_anns:
        img_id = int(ann["image_id"])
        if img_id not in anns_by_image:
            raise ValueError(
                f"Orphan annotation {ann.get('id')} references missing image_id {img_id}."
            )
        anns_by_image[img_id].append(ann)

    kept_images: list[dict[str, Any]] = []
    kept_annotations: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    rejected_annotations = 0
    dropped_fp_proposals = 0

    provenance_failures: list[dict[str, Any]] = []
    license_failures: list[dict[str, Any]] = []
    sha256_mismatches: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    seen_kept_hashes: dict[str, str] = {}

    used_ann_ids: set[int] = set()
    deferred_corrected_anns: list[dict[str, Any]] = []

    for image_id in sorted(image_by_id):
        info = dict(image_by_id[image_id])
        decision = decisions[image_id]["status"]
        counts[decision] += 1
        src_anns = anns_by_image[image_id]

        if decision in {"REMOVE", "UNCERTAIN"}:
            rejected_annotations += len(src_anns)
            continue

        # Verify provenance, disk file, SHA-256, duplicate hash, and license for any kept image.
        file_name = str(info.get("file_name", ""))
        prov = source_by_filename.get(file_name)
        img_file = images_dir / file_name

        if prov is None:
            provenance_failures.append({"image_id": image_id, "file_name": file_name, "error": "missing_provenance_record"})
            continue

        lic_ok, _, _ = normalize_license(prov.get("license_name"), prov.get("license_url"))
        if not lic_ok:
            license_failures.append({
                "image_id": image_id,
                "file_name": file_name,
                "license_name": prov.get("license_name"),
            })
            continue

        if not img_file.is_file():
            provenance_failures.append({"image_id": image_id, "file_name": file_name, "error": "missing_image_file"})
            continue

        actual_sha256 = hashlib.sha256(img_file.read_bytes()).hexdigest()
        recorded_sha256 = str(prov.get("sha256", ""))
        if actual_sha256 != recorded_sha256:
            sha256_mismatches.append({
                "image_id": image_id,
                "file_name": file_name,
                "recorded": recorded_sha256,
                "actual": actual_sha256,
            })
            continue

        if actual_sha256 in seen_kept_hashes:
            validation_errors.append(
                f"Duplicate SHA-256 among kept images: {file_name} matches {seen_kept_hashes[actual_sha256]}"
            )
            continue
        seen_kept_hashes[actual_sha256] = file_name

        if decision == "NEGATIVE":
            dropped_fp_proposals += len(src_anns)
            kept_images.append(info)
            continue

        if decision == "KEEP":
            if not src_anns:
                validation_errors.append(
                    f"Image {image_id} marked KEEP but has no annotation. Use CORRECT_BOX or NEGATIVE."
                )
                continue
            for orig_ann in src_anns:
                try:
                    cat_id = int(orig_ann.get("category_id", -1))
                    if cat_id not in valid_category_ids:
                        raise ValueError(f"Image {image_id}: unknown category_id {cat_id}")
                    if "iscrowd" not in orig_ann:
                        raise ValueError(f"Image {image_id}: KEEP annotation missing iscrowd")
                    iscrowd = orig_ann["iscrowd"]
                    if isinstance(iscrowd, bool) or iscrowd not in (0, 1):
                        raise ValueError(f"Image {image_id}: invalid iscrowd={iscrowd!r}")
                    bbox = validate_bbox(orig_ann["bbox"], int(info["width"]), int(info["height"]), image_id)
                except ValueError as exc:
                    validation_errors.append(str(exc))
                    continue

                clean_ann = {
                    k: v for k, v in orig_ann.items() if k != "score"
                }
                clean_ann["image_id"] = image_id
                clean_ann["category_id"] = cat_id
                clean_ann["bbox"] = bbox
                clean_ann["area"] = round(float(bbox[2] * bbox[3]), 2)
                clean_ann["iscrowd"] = int(iscrowd)
                if "id" in clean_ann and not isinstance(clean_ann["id"], bool):
                    ann_id = int(clean_ann["id"])
                    if ann_id > 0 and ann_id not in used_ann_ids:
                        clean_ann["id"] = ann_id
                        used_ann_ids.add(ann_id)
                    else:
                        clean_ann.pop("id", None)
                        deferred_corrected_anns.append(clean_ann)
                        continue
                else:
                    clean_ann.pop("id", None)
                    deferred_corrected_anns.append(clean_ann)
                    continue
                kept_annotations.append(clean_ann)
            kept_images.append(info)

        elif decision == "CORRECT_BOX":
            if str(image_id) not in corrected:
                validation_errors.append(
                    f"Image {image_id} marked CORRECT_BOX but no entry exists in --corrected-boxes JSON."
                )
                continue
            items = corrected[str(image_id)]
            if not items:
                validation_errors.append(f"Image {image_id}: CORRECT_BOX has no boxes.")
                continue
            rejected_annotations += len(src_anns)
            for item in items:
                try:
                    cat_id = int(item["category_id"])
                    if cat_id not in valid_category_ids:
                        raise ValueError(f"Image {image_id}: unknown category_id {cat_id}")
                    bbox = validate_bbox(item["bbox"], int(info["width"]), int(info["height"]), image_id)
                except ValueError as exc:
                    validation_errors.append(str(exc))
                    continue
                deferred_corrected_anns.append({
                    "image_id": image_id,
                    "category_id": cat_id,
                    "bbox": bbox,
                    "area": round(float(bbox[2] * bbox[3]), 2),
                    "iscrowd": 0,
                })
            kept_images.append(info)

    next_ann_id = max(used_ann_ids, default=0) + 1
    for ann in deferred_corrected_anns:
        ann["id"] = next_ann_id
        used_ann_ids.add(next_ann_id)
        next_ann_id += 1
        kept_annotations.append(ann)

    cleaned = dict(source)
    cleaned["info"] = dict(source.get("info", {}))
    cleaned["info"]["annotation_stage"] = "human_verified_ground_truth"
    cleaned["images"] = kept_images
    cleaned["annotations"] = kept_annotations

    used_categories = {int(a["category_id"]) for a in kept_annotations}
    cleaned["categories"] = [
        c for c in source_categories
        if int(c["id"]) in used_categories or len(used_categories) == 0
    ]

    has_failures = bool(
        provenance_failures or license_failures or sha256_mismatches or validation_errors
    )

    if not has_failures:
        try:
            validate_coco(cleaned, check_area=True, require_verified_gt=True)
        except ValueError as exc:
            validation_errors.append(str(exc))
            has_failures = True

    report = {
        "source_images": len(source_images),
        "source_annotations": len(source_anns),
        "accepted_positive_images": counts["KEEP"] + counts["CORRECT_BOX"],
        "accepted_negative_images": counts["NEGATIVE"],
        "removed_images": counts["REMOVE"],
        "uncertain_images": counts["UNCERTAIN"],
        "corrected_images": counts["CORRECT_BOX"],
        "accepted_annotations": len(kept_annotations),
        "rejected_annotations": rejected_annotations,
        "dropped_false_positive_proposals": dropped_fp_proposals,
        "provenance_failures": len(provenance_failures),
        "license_failures": len(license_failures),
        "sha256_mismatches": len(sha256_mismatches),
        "validation_errors": len(validation_errors),
        "failure_details": {
            "provenance_failures": provenance_failures,
            "license_failures": license_failures,
            "sha256_mismatches": sha256_mismatches,
            "validation_errors": validation_errors,
        },
        "decision_counts": dict(counts),
        "output_annotations": str(output_path),
        "note": "Only human_verified=YES decisions were applied; score fields stripped.",
    }
    write_json(report_path, report)

    if has_failures:
        raise ValueError(
            "Dataset cleaning failed verification "
            f"(provenance_failures={len(provenance_failures)}, "
            f"license_failures={len(license_failures)}, "
            f"sha256_mismatches={len(sha256_mismatches)}, "
            f"validation_errors={len(validation_errors)}). "
            f"See report: {report_path}"
        )

    write_json(output_path, cleaned)
    return cleaned, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and verify human-reviewed COCO ground truth."
    )
    parser.add_argument("--annotations", default=str(DEFAULT_ANN_PATH))
    parser.add_argument("--images", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES_PATH))
    parser.add_argument("--review-csv", default=str(DEFAULT_REVIEW_CSV))
    parser.add_argument("--corrected-boxes", default=None)
    parser.add_argument("--output", default=str(DEFAULT_CLEAN_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_CLEAN_REPORT))
    args = parser.parse_args()

    corrected_path = (
        Path(args.corrected_boxes)
        if args.corrected_boxes
        else (
            DEFAULT_CORRECTED_BOXES
            if Path(args.review_csv).resolve() == DEFAULT_REVIEW_CSV.resolve() and DEFAULT_CORRECTED_BOXES.is_file()
            else None
        )
    )

    _, report = clean_dataset(
        annotations_path=Path(args.annotations),
        images_dir=Path(args.images),
        sources_path=Path(args.sources),
        review_csv_path=Path(args.review_csv),
        output_path=Path(args.output),
        report_path=Path(args.report),
        corrected_boxes_path=corrected_path,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
