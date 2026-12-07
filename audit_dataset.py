"""Human-review package generator and bounding-box correction utility.

Generates isolated fresh review artifacts under audit_output/fresh/:
  - contact_sheets/contact_sheet_001.jpg, ...
  - full_res_previews/<file_name>
  - review.csv (schema-compatible with clean_coco_dataset.py)
  - audit_summary.json

Review status definitions (D-002, D-005, D-006):
  KEEP        : Valid robotic-arm image; all existing boxes accurately enclose every visible arm.
  CORRECT_BOX : Valid robotic-arm image, but boxes must be corrected/added/removed via corrected_boxes.json.
  NEGATIVE    : Verified industrial/lab scene containing ZERO robotic arms (0 boxes retained).
  UNCERTAIN   : Target presence or box boundaries not yet verified at full resolution (excluded from training).
  REMOVE      : Off-domain, blank/corrupt, duplicate, diagram, or excluded subject (excluded from training).

Safe defaults in generated review.csv:
  proposed_status = UNCERTAIN
  human_verified  = NO
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from collect_and_annotate import DEFAULT_ANN_PATH, DEFAULT_IMAGE_DIR, ROOT

VALID_DECISIONS = {"KEEP", "CORRECT_BOX", "NEGATIVE", "UNCERTAIN", "REMOVE"}
DEFAULT_AUDIT_OUTPUT = ROOT / "audit_output" / "fresh"

BOX_COLORS = [
    (0, 200, 0),     # green
    (255, 165, 0),   # blue-ish/orange in BGR -> distinct
    (0, 200, 255),   # yellow-gold
    (220, 60, 220),  # magenta
    (255, 120, 60),  # sky blue
]


def load_coco(annotation_path: Path):
    with annotation_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    image_rows = sorted(coco.get("images", []), key=lambda row: int(row["id"]))
    annotations_by_image: dict[int, list[dict[str, Any]]] = {
        int(row["id"]): [] for row in image_rows
    }

    for ann in coco.get("annotations", []):
        image_id = int(ann["image_id"])
        if image_id in annotations_by_image:
            annotations_by_image[image_id].append(ann)

    categories = {
        int(row["id"]): row.get("name", f"category_{row['id']}")
        for row in coco.get("categories", [])
    }
    return coco, image_rows, annotations_by_image, categories


def format_box_label(ann: dict[str, Any], categories: dict[int, str]) -> str:
    ann_id = ann.get("id", "?")
    cat = categories.get(int(ann.get("category_id", -1)), "unknown")
    if "score" in ann and ann["score"] is not None:
        return f"#{ann_id} {cat} ({float(ann['score']):.2f})"
    return f"#{ann_id} {cat}"


def summarize_annotations(annotations: list[dict[str, Any]]) -> str:
    if not annotations:
        return "none"
    parts: list[str] = []
    for ann in annotations:
        x, y, w, h = [round(float(v), 1) for v in ann.get("bbox", [0, 0, 0, 0])]
        ann_id = ann.get("id", "?")
        if "score" in ann and ann["score"] is not None:
            parts.append(f"#{ann_id}:[{x},{y},{w},{h}]@{float(ann['score']):.2f}")
        else:
            parts.append(f"#{ann_id}:[{x},{y},{w},{h}]")
    return "; ".join(parts)


def draw_boxes_on_image(
    image: np.ndarray,
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    scale: float = 1.0,
    x_offset: int = 0,
    y_offset: int = 0,
    font_scale: float | None = None,
    thickness: int | None = None,
) -> np.ndarray:
    """Render distinct box boundaries, annotation ID, category, and score."""
    canvas = image.copy()
    h_img, w_img = canvas.shape[:2]
    if thickness is None:
        thickness = max(2, min(6, round(max(w_img, h_img) / 600)))
    if font_scale is None:
        font_scale = max(0.45, min(1.1, max(w_img, h_img) / 2200.0))

    for idx, ann in enumerate(annotations):
        color = BOX_COLORS[idx % len(BOX_COLORS)]
        x, y, w, h = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
        x1 = max(0, min(w_img - 1, int(round(x * scale)) + x_offset))
        y1 = max(0, min(h_img - 1, int(round(y * scale)) + y_offset))
        x2 = max(0, min(w_img - 1, int(round((x + w) * scale)) + x_offset))
        y2 = max(0, min(h_img - 1, int(round((y + h) * scale)) + y_offset))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = format_box_label(ann, categories)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness // 2)
        )
        pad = 4
        text_y = y1 - pad - baseline if y1 - th - 2 * pad >= 0 else min(h_img - baseline - 2, y1 + th + pad)
        bg_top = max(0, text_y - th - pad)
        bg_bottom = min(h_img, text_y + baseline + pad)
        bg_left = max(0, x1)
        bg_right = min(w_img, x1 + tw + 2 * pad)
        cv2.rectangle(canvas, (bg_left, bg_top), (bg_right, bg_bottom), color, -1)
        cv2.putText(
            canvas,
            label,
            (bg_left + pad, min(h_img - 2, text_y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 15, 15),
            max(1, thickness // 2),
            cv2.LINE_AA,
        )
    return canvas


def fit_image(image: np.ndarray, width: int, height: int):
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


def draw_tile(
    image_path: Path,
    image_info: dict[str, Any],
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    tile_width: int = 340,
    image_height: int = 230,
) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        tile = np.full((image_height + 54, tile_width, 3), 235, np.uint8)
        cv2.putText(
            tile,
            "IMAGE MISSING",
            (12, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 220),
            2,
        )
        return tile

    fitted, scale, xoff, yoff = fit_image(image, tile_width, image_height)
    fitted = draw_boxes_on_image(
        fitted,
        annotations,
        categories,
        scale=scale,
        x_offset=xoff,
        y_offset=yoff,
        font_scale=0.38,
        thickness=2,
    )

    footer = np.full((54, tile_width, 3), 250, dtype=np.uint8)
    filename = str(image_info.get("file_name", "unknown"))
    image_id = image_info.get("id", "?")
    label = f"ID {image_id} | boxes: {len(annotations)}"
    cv2.putText(
        footer,
        label,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        footer,
        filename[:48],
        (8, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([fitted, footer])


def render_full_res_preview(
    image_path: Path,
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    output_path: Path,
) -> bool:
    """Save a full-resolution image with overlaid boxes, IDs, categories, and scores."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    annotated = draw_boxes_on_image(image, annotations, categories)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(output_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94]))


def _validate_box_against_image(
    bbox: list[float],
    img_width: int,
    img_height: int,
) -> list[float]:
    if len(bbox) != 4:
        raise ValueError(f"Expected [x, y, w, h], got {bbox}")
    x, y, w, h = [round(float(v), 2) for v in bbox]
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError(f"Box contains non-finite values: {bbox}")
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise ValueError(f"Box must have positive dimensions and non-negative origin: {bbox}")
    if x + w > img_width + 1e-3 or y + h > img_height + 1e-3:
        raise ValueError(f"Box {bbox} exceeds image bounds {img_width}x{img_height}")
    return [x, y, w, h]


def apply_box_edits(
    coco: dict[str, Any],
    image_id: int,
    remove_ann_ids: list[int] | None = None,
    add_boxes: list[list[float]] | None = None,
    replace_boxes: list[list[float]] | None = None,
    category_id: int = 1,
) -> list[dict[str, Any]]:
    """Build cleaner-compatible replacement boxes for one image_id.

    Supports removing incorrect proposals, adding missing boxes, or full replacement.
    """
    image_by_id = {int(im["id"]): im for im in coco.get("images", [])}
    if image_id not in image_by_id:
        raise ValueError(f"Unknown image_id {image_id}")
    img_info = image_by_id[image_id]
    img_w, img_h = int(img_info["width"]), int(img_info["height"])

    valid_cat_ids = {int(c["id"]) for c in coco.get("categories", [])}
    if category_id not in valid_cat_ids:
        raise ValueError(f"Unknown category_id {category_id}")

    remove_set = set(remove_ann_ids or [])
    result: list[dict[str, Any]] = []

    if replace_boxes is not None:
        for box in replace_boxes:
            validated = _validate_box_against_image(box, img_w, img_h)
            result.append({"category_id": category_id, "bbox": validated})
    else:
        for ann in coco.get("annotations", []):
            if int(ann["image_id"]) != image_id:
                continue
            if int(ann["id"]) in remove_set:
                continue
            validated = _validate_box_against_image(ann["bbox"], img_w, img_h)
            result.append({"category_id": int(ann["category_id"]), "bbox": validated})

    for box in add_boxes or []:
        validated = _validate_box_against_image(box, img_w, img_h)
        result.append({"category_id": category_id, "bbox": validated})

    if not result:
        raise ValueError(
            f"Image {image_id} has zero boxes after edits; use NEGATIVE or REMOVE instead of CORRECT_BOX."
        )
    return result


def save_corrected_boxes(
    corrected_path: Path,
    image_id: int,
    entries: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Merge corrected boxes for image_id into corrected_boxes.json."""
    existing: dict[str, list[dict[str, Any]]] = {}
    if corrected_path.exists():
        existing = json.loads(corrected_path.read_text(encoding="utf-8"))
    existing[str(image_id)] = entries
    corrected_path.parent.mkdir(parents=True, exist_ok=True)
    corrected_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


def export_corrected_boxes_from_coco(
    edited_coco_path: Path,
    image_ids: list[int],
    output_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Convert selected images from an edited COCO file into cleaner --corrected-boxes JSON."""
    coco = json.loads(edited_coco_path.read_text(encoding="utf-8"))
    image_by_id = {int(im["id"]): im for im in coco.get("images", [])}
    mapping: dict[str, list[dict[str, Any]]] = {}
    for img_id in image_ids:
        if img_id not in image_by_id:
            raise ValueError(f"Image {img_id} not found in {edited_coco_path}")
        im = image_by_id[img_id]
        entries = []
        for ann in coco.get("annotations", []):
            if int(ann["image_id"]) != img_id:
                continue
            bbox = _validate_box_against_image(ann["bbox"], int(im["width"]), int(im["height"]))
            entries.append({"category_id": int(ann["category_id"]), "bbox": bbox})
        if not entries:
            raise ValueError(f"Image {img_id} has no annotations in {edited_coco_path}")
        mapping[str(img_id)] = entries

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def compute_display_scale(
    orig_width: int,
    orig_height: int,
    max_display_dim: int = 1200,
) -> tuple[float, int, int]:
    """Compute aspect-preserving display scale and window dimensions without upscaling."""
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError(f"Image dimensions must be positive: {orig_width}x{orig_height}")
    if max_display_dim <= 0:
        raise ValueError(f"max_display_dim must be positive: {max_display_dim}")

    longest = max(orig_width, orig_height)
    if longest <= max_display_dim:
        return 1.0, orig_width, orig_height

    scale = max_display_dim / float(longest)
    disp_w = max(1, int(round(orig_width * scale)))
    disp_h = max(1, int(round(orig_height * scale)))
    return scale, disp_w, disp_h


def display_box_to_original(
    display_bbox: list[float] | tuple[float, ...],
    orig_width: int,
    orig_height: int,
    disp_width: int,
    disp_height: int,
) -> list[float]:
    """Map a displayed [x, y, w, h] box back to exact original-image pixel coordinates."""
    if len(display_bbox) != 4:
        raise ValueError(f"Expected [x, y, w, h], got {display_bbox}")
    if disp_width <= 0 or disp_height <= 0:
        raise ValueError(f"Display dimensions must be positive: {disp_width}x{disp_height}")

    dx, dy, dw, dh = [float(v) for v in display_bbox]
    scale_x = disp_width / float(orig_width)
    scale_y = disp_height / float(orig_height)

    x1 = max(0.0, min(float(orig_width), dx / scale_x))
    y1 = max(0.0, min(float(orig_height), dy / scale_y))
    x2 = max(0.0, min(float(orig_width), (dx + dw) / scale_x))
    y2 = max(0.0, min(float(orig_height), (dy + dh) / scale_y))

    ox = round(x1, 2)
    oy = round(y1, 2)
    ow = round(x2 - x1, 2)
    oh = round(y2 - y1, 2)
    return _validate_box_against_image([ox, oy, ow, oh], orig_width, orig_height)


def interactive_edit_boxes(
    coco: dict[str, Any],
    image_root: Path,
    output_root: Path,
    image_id: int,
    corrected_path: Path,
    category_id: int = 1,
    max_display_dim: int = 1200,
) -> list[dict[str, Any]]:
    """Open a scaled OpenCV window to remove/add boxes while saving original-resolution coords."""
    image_by_id = {int(im["id"]): im for im in coco.get("images", [])}
    if image_id not in image_by_id:
        raise ValueError(f"Unknown image_id {image_id}")
    info = image_by_id[image_id]
    image_path = image_root / info["file_name"]
    raw_img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if raw_img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    orig_h, orig_w = raw_img.shape[:2]
    _, disp_w, disp_h = compute_display_scale(orig_w, orig_h, max_display_dim=max_display_dim)
    scale_x = disp_w / float(orig_w)
    if (disp_w, disp_h) != (orig_w, orig_h):
        display_base = cv2.resize(raw_img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        display_base = raw_img.copy()

    categories = {int(c["id"]): c["name"] for c in coco.get("categories", [])}
    initial_boxes = [
        {
            "id": ann["id"],
            "original_annotation_id": int(ann["id"]),
            "category_id": int(ann["category_id"]),
            "bbox": list(ann["bbox"]),
        }
        for ann in coco.get("annotations", [])
        if int(ann["image_id"]) == image_id
    ]
    current = [dict(item) for item in initial_boxes]
    window = f"Edit Boxes - ID {image_id} ({info['file_name']} | {orig_w}x{orig_h} -> {disp_w}x{disp_h})"
    print(
        f"Editing ID {image_id} ({orig_w}x{orig_h} displayed at {disp_w}x{disp_h}, scale={scale_x:.4f}).\n"
        "Keys: [a] add box (ROI), [0-9] delete box by index, [d] pop last box, "
        "[r] reset to proposals, [s] save & next, [q] quit without saving"
    )

    while True:
        labeled = [
            {**item, "id": f"{idx}:#{item['id']}"}
            for idx, item in enumerate(current)
        ]
        preview = draw_boxes_on_image(
            display_base,
            labeled,
            categories,
            scale=scale_x,
            font_scale=0.5,
            thickness=2,
        )
        cv2.imshow(window, preview)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("a"):
            roi = cv2.selectROI(window, preview, fromCenter=False, showCrosshair=True)
            dx, dy, dw, dh = [float(v) for v in roi]
            if dw > 1 and dh > 1:
                orig_bbox = display_box_to_original(
                    [dx, dy, dw, dh], orig_w, orig_h, disp_w, disp_h
                )
                current.append({
                    "id": f"new_{len(current)+1}",
                    "original_annotation_id": None,
                    "category_id": category_id,
                    "bbox": orig_bbox,
                })
        elif ord("0") <= key <= ord("9"):
            idx_to_remove = key - ord("0")
            if 0 <= idx_to_remove < len(current):
                current.pop(idx_to_remove)
        elif key == ord("d") and current:
            current.pop()
        elif key == ord("r"):
            current = [dict(item) for item in initial_boxes]
        elif key == ord("s"):
            entries = []
            for item in current:
                entry: dict[str, Any] = {
                    "category_id": int(item["category_id"]),
                    "bbox": _validate_box_against_image(item["bbox"], orig_w, orig_h),
                }
                if item.get("original_annotation_id") is not None:
                    entry["annotation_id"] = int(item["original_annotation_id"])
                entries.append(entry)
            if not entries:
                raise ValueError("Cannot save empty box list for CORRECT_BOX.")
            save_corrected_boxes(corrected_path, image_id, entries)
            render_full_res_preview(
                image_path,
                [
                    {"id": entry.get("annotation_id", f"new_{idx + 1}"), **entry}
                    for idx, entry in enumerate(entries)
                ],
                categories,
                output_root / "corrected_previews" / info["file_name"],
            )
            cv2.destroyAllWindows()
            return entries
        elif key == ord("q"):
            cv2.destroyAllWindows()
            return []


def generate_review_package(
    annotation_path: Path,
    image_root: Path,
    output_root: Path,
    per_sheet: int = 12,
    columns: int = 3,
    reset_review: bool = False,
) -> dict[str, Any]:
    """Generate contact sheets, full-res previews, cleaner-compatible review.csv, and summary."""
    if per_sheet < 1 or columns < 1:
        raise ValueError("--per-sheet and --columns must be positive.")

    coco, images, annotations_by_image, categories = load_coco(annotation_path)
    if not images:
        raise ValueError("No images found in COCO JSON.")

    sheets_dir = output_root / "contact_sheets"
    full_res_dir = output_root / "full_res_previews"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    full_res_dir.mkdir(parents=True, exist_ok=True)

    tile_width = 340
    tile_height = 284
    sheet_rows: list[np.ndarray] = []

    csv_path = output_root / "review.csv"
    prior_verified: dict[int, dict[str, str]] = {}
    if csv_path.is_file() and not reset_review:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as prev_handle:
            for prev_row in csv.DictReader(prev_handle):
                raw_id = (prev_row.get("image_id") or "").strip()
                if not raw_id:
                    continue
                if (prev_row.get("human_verified") or "").strip().upper() == "YES":
                    prior_verified[int(raw_id)] = prev_row

    fields = [
        "image_id",
        "file_name",
        "image_path",
        "width",
        "height",
        "annotation_count",
        "annotation_boxes_summary",
        "proposed_status",
        "object_present",
        "box_review",
        "reason",
        "human_verified",
    ]

    full_res_rendered = 0
    preserved_verified_count = 0
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for index, image_info in enumerate(images):
            image_id = int(image_info["id"])
            anns = annotations_by_image.get(image_id, [])
            filename = str(image_info.get("file_name", ""))
            image_path = image_root / filename
            prev = prior_verified.get(image_id)
            keep_prev = bool(prev and (prev.get("file_name") or "").strip() == filename)
            if keep_prev:
                preserved_verified_count += 1

            writer.writerow({
                "image_id": image_id,
                "file_name": filename,
                "image_path": str(image_path),
                "width": image_info.get("width", ""),
                "height": image_info.get("height", ""),
                "annotation_count": len(anns),
                "annotation_boxes_summary": summarize_annotations(anns),
                "proposed_status": prev["proposed_status"] if keep_prev else "UNCERTAIN",
                "object_present": prev["object_present"] if keep_prev else "UNCERTAIN",
                "box_review": prev["box_review"] if keep_prev else ("NOT_APPLICABLE" if not anns else "REVIEW"),
                "reason": prev.get("reason", "") if keep_prev else "",
                "human_verified": "YES" if keep_prev else "NO",
            })

            if render_full_res_preview(image_path, anns, categories, full_res_dir / filename):
                full_res_rendered += 1

            tile = draw_tile(
                image_path,
                image_info,
                anns,
                categories,
                tile_width=tile_width,
                image_height=tile_height - 54,
            )
            sheet_rows.append(tile)

            if len(sheet_rows) == per_sheet or index == len(images) - 1:
                current_sheet = (index // per_sheet) + 1
                actual_rows = math.ceil(len(sheet_rows) / columns)
                canvas = np.full(
                    (actual_rows * tile_height, columns * tile_width, 3),
                    238,
                    dtype=np.uint8,
                )
                for tile_index, tile_image in enumerate(sheet_rows):
                    row = tile_index // columns
                    col = tile_index % columns
                    y = row * tile_height
                    x = col * tile_width
                    canvas[y:y + tile_height, x:x + tile_width] = tile_image
                output_path = sheets_dir / f"contact_sheet_{current_sheet:03d}.jpg"
                cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
                sheet_rows = []

    summary = {
        "images": len(images),
        "annotations": len(coco.get("annotations", [])),
        "categories": categories,
        "contact_sheets": math.ceil(len(images) / per_sheet),
        "full_res_previews_rendered": full_res_rendered,
        "full_res_previews_dir": str(full_res_dir),
        "review_csv": str(csv_path),
        "source_annotation_file": str(annotation_path),
        "status_definitions": {
            "KEEP": "Valid robotic arm(s); all proposed boxes accurate.",
            "CORRECT_BOX": "Valid robotic arm(s); boxes corrected via corrected_boxes.json.",
            "NEGATIVE": "Verified industrial/lab scene with zero robotic arms (0 boxes).",
            "UNCERTAIN": "Unresolved; strictly excluded from training/validation.",
            "REMOVE": "Off-domain, duplicate, blank, diagram, or excluded target.",
        },
        "note": "Source COCO JSON and images were not modified. Initial human_verified=NO.",
    }
    (output_root / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate human-review package or apply bounding-box corrections."
    )
    parser.add_argument("--annotations", default=str(DEFAULT_ANN_PATH))
    parser.add_argument("--images", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--output", default=str(DEFAULT_AUDIT_OUTPUT))
    parser.add_argument("--per-sheet", type=int, default=12)
    parser.add_argument("--columns", type=int, default=3)

    # Non-interactive & interactive box-correction options
    parser.add_argument("--corrected-boxes", default=None, help="Output corrected_boxes.json path.")
    parser.add_argument("--correct-image-id", type=int, default=None, help="Apply CLI box edits for image_id.")
    parser.add_argument("--remove-ann-ids", type=int, nargs="*", default=None)
    parser.add_argument("--add-box", type=float, nargs=4, action="append", default=None, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--edit-image-id", type=int, default=None, help="Launch interactive OpenCV box editor for one image.")
    parser.add_argument("--edit-image-ids", type=int, nargs="+", default=None, help="Launch interactive OpenCV box editor sequentially for multiple images.")
    parser.add_argument("--max-display-dim", type=int, default=1200, help="Max display dimension for interactive box editor.")
    parser.add_argument("--from-edited-coco", default=None, help="Convert edited COCO JSON into corrected_boxes.json.")
    parser.add_argument("--edited-image-ids", type=int, nargs="+", default=None)
    parser.add_argument("--reset-review", action="store_true", help="Reset existing human_verified=YES rows in review.csv.")

    args = parser.parse_args()
    annotation_path = Path(args.annotations)
    image_root = Path(args.images)
    output_root = Path(args.output)
    corrected_path = Path(args.corrected_boxes) if args.corrected_boxes else (output_root / "corrected_boxes.json")

    if args.from_edited_coco:
        if not args.edited_image_ids:
            parser.error("--from-edited-coco requires --edited-image-ids.")
        mapping = export_corrected_boxes_from_coco(
            Path(args.from_edited_coco), args.edited_image_ids, corrected_path
        )
        print(f"Exported corrected boxes for {len(mapping)} images to {corrected_path}")
        return

    coco, _, _, categories = load_coco(annotation_path)

    edit_ids = args.edit_image_ids if args.edit_image_ids else ([args.edit_image_id] if args.edit_image_id is not None else [])
    if edit_ids:
        for img_id in edit_ids:
            interactive_edit_boxes(
                coco,
                image_root,
                output_root,
                img_id,
                corrected_path,
                max_display_dim=args.max_display_dim,
            )
        return

    if args.correct_image_id is not None:
        entries = apply_box_edits(
            coco,
            image_id=args.correct_image_id,
            remove_ann_ids=args.remove_ann_ids,
            add_boxes=args.add_box,
        )
        save_corrected_boxes(corrected_path, args.correct_image_id, entries)
        img_info = next(im for im in coco["images"] if int(im["id"]) == args.correct_image_id)
        render_full_res_preview(
            image_root / img_info["file_name"],
            [{"id": idx + 1, **entry} for idx, entry in enumerate(entries)],
            categories,
            output_root / "corrected_previews" / img_info["file_name"],
        )
        print(f"Saved {len(entries)} corrected box(es) for image {args.correct_image_id} to {corrected_path}")
        return

    summary = generate_review_package(
        annotation_path=annotation_path,
        image_root=image_root,
        output_root=output_root,
        per_sheet=args.per_sheet,
        columns=args.columns,
        reset_review=args.reset_review,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
