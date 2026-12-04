"""
Collect industrial robotic-arm images from Wikimedia Commons and annotate them
with Grounding DINO.

Examples:
    # Collect images only; preserve and extend an existing dataset.
    python collect_and_annotate.py --limit 150 --query "industrial robotic arm" --skip-model

    # Annotate the images already listed in annotations/instances.json.
    python collect_and_annotate.py --annotate-existing

    # Collect images and then annotate the combined dataset.
    python collect_and_annotate.py --limit 150 --query "industrial robotic arm"

Keep the Wikimedia attribution in data/sources.json and respect source rate
limits and licenses. Replace the contact email in HEADERS with your own email.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import torch
from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images"
DATA_DIR = ROOT / "data"
ANN_DIR = ROOT / "annotations"
API = "https://commons.wikimedia.org/w/api.php"

HEADERS = {
    "User-Agent": (
        "AugleAIInternAssignment/1.0 "
        "(educational project; contact: YOUR_REAL_EMAIL@example.com)"
    )
}

CATEGORY = {
    "id": 1,
    "name": "industrial_robotic_arm",
    "supercategory": "industrial_equipment",
}


def discover_file_pages(query: str, limit: int) -> list[str]:
    """Discover Commons file pages using the MediaWiki API continuation token."""
    params: dict[str, Any] = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srnamespace": 6,
        "srlimit": 50,
        "format": "json",
    }

    session = requests.Session()
    session.headers.update(HEADERS)

    pages: list[str] = []
    seen_titles: set[str] = set()

    print(f"Searching Commons API for up to {limit} file pages...")

    while len(pages) < limit:
        try:
            response = session.get(API, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"Commons search failed: {exc}")
            break

        results = payload.get("query", {}).get("search", [])
        if not results:
            break

        for result in results:
            title = result.get("title", "")
            if not title.startswith("File:") or title in seen_titles:
                continue

            seen_titles.add(title)
            encoded_title = requests.utils.quote(
                title.replace(" ", "_"), safe=":"
            )
            pages.append(f"https://commons.wikimedia.org/wiki/{encoded_title}")

            if len(pages) >= limit:
                break

        print(f"Discovered {len(pages)}/{limit} file pages")

        continuation = payload.get("continue")
        if not continuation:
            break

        params.update(continuation)
        time.sleep(1)

    print(f"Total unique file pages discovered: {len(pages)}")
    return pages


def load_existing_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load existing COCO image records and source metadata, if present."""
    coco_path = ANN_DIR / "instances.json"
    sources_path = DATA_DIR / "sources.json"

    existing_images: list[dict[str, Any]] = []
    existing_sources: list[dict[str, Any]] = []

    if coco_path.exists():
        try:
            existing_coco = json.loads(coco_path.read_text(encoding="utf-8"))
            existing_images = existing_coco.get("images", [])
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Warning: couldn't read existing COCO file: {exc}")

    if sources_path.exists():
        try:
            existing_sources = json.loads(
                sources_path.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Warning: couldn't read existing source file: {exc}")

    return existing_images, existing_sources


def download_images(
    file_pages: list[str],
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Download images while preserving existing files and appending new records.

    `limit` is the desired total image count, not the number of additional
    images. Existing files are not downloaded again.
    """
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    images, sources = load_existing_dataset()
    images = [
        item for item in images
        if (IMAGE_DIR / item.get("file_name", "")).is_file()
    ]

    known_source_pages = {
        source.get("source_page")
        for source in sources
        if source.get("source_page")
    }

    # Also track already-used file names to avoid overwriting.
    used_file_names = {item["file_name"] for item in images}
    next_image_id = max((item["id"] for item in images), default=0) + 1

    session = requests.Session()
    session.headers.update(HEADERS)

    titles: list[str] = []
    for page_url in file_pages:
        marker = "/wiki/File:"
        if marker not in page_url:
            continue
        title_part = page_url.split(marker, 1)[1]
        title = "File:" + requests.utils.unquote(title_part).replace("_", " ")
        if title not in titles:
            titles.append(title)

    print(
        f"Existing images: {len(images)}; "
        f"target total: {limit}; new images needed: {max(0, limit - len(images))}"
    )

    for start in range(0, len(titles), 50):
        if len(images) >= limit:
            break

        batch = titles[start:start + 50]
        params = {
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata",
            "iiurlwidth": 1600,
            "titles": "|".join(batch),
        }

        payload = None
        for attempt in range(4):
            try:
                response = session.get(API, params=params, timeout=30)

                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        wait_seconds = (
                            int(retry_after)
                            if retry_after
                            else 15 * (2 ** attempt)
                        )
                    except ValueError:
                        wait_seconds = 15 * (2 ** attempt)

                    print(f"Commons rate limit reached; waiting {wait_seconds}s.")
                    time.sleep(wait_seconds)
                    continue

                response.raise_for_status()
                payload = response.json()
                break

            except (requests.RequestException, ValueError) as exc:
                print(f"Metadata batch failed (attempt {attempt + 1}/4): {exc}")
                if attempt < 3:
                    time.sleep(5 * (2 ** attempt))

        if payload is None:
            print("Could not retrieve this metadata batch; continuing.")
            continue

        result_pages = payload.get("query", {}).get("pages", {})

        for page in result_pages.values():
            if len(images) >= limit:
                break

            info_list = page.get("imageinfo", [])
            if not info_list:
                continue

            info = info_list[0]
            source_page = info.get("descriptionurl", "")

            if source_page and source_page in known_source_pages:
                continue

            image_url = info.get("thumburl") or info.get("url")
            if not image_url:
                continue

            extension = Path(urlparse(image_url).path).suffix.lower()
            if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue

            try:
                raw = session.get(image_url, timeout=40)
                raw.raise_for_status()

                image = Image.open(BytesIO(raw.content)).convert("RGB")
                if image.width < 500 or image.height < 300:
                    print(f"Skipping small image: {page.get('title', 'unknown')}")
                    continue

                filename = f"robot_arm_{next_image_id:04d}.jpg"
                while filename in used_file_names:
                    next_image_id += 1
                    filename = f"robot_arm_{next_image_id:04d}.jpg"

                image.save(
                    IMAGE_DIR / filename,
                    format="JPEG",
                    quality=92,
                    optimize=True,
                )

                images.append({
                    "id": next_image_id,
                    "file_name": filename,
                    "width": image.width,
                    "height": image.height,
                })

                metadata = info.get("extmetadata", {})
                sources.append({
                    "file_name": filename,
                    "source_page": source_page,
                    "image_url": image_url,
                    "license": metadata.get(
                        "LicenseShortName", {}
                    ).get("value", "Unknown"),
                    "artist": metadata.get(
                        "Artist", {}
                    ).get("value", "Unknown"),
                })

                if source_page:
                    known_source_pages.add(source_page)

                used_file_names.add(filename)
                print(f"Downloaded {len(images)}/{limit}: {filename}")
                next_image_id += 1

                # Be polite to Wikimedia's upload servers.
                time.sleep(2.5)

            except Exception as exc:
                print(f"Skipping {page.get('title', 'image')}: {exc}")

    sources_path = DATA_DIR / "sources.json"
    sources_path.write_text(
        json.dumps(sources, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== COLLECTION SUMMARY ==========")
    print(f"Images available: {len(images)}")
    print(f"Source records: {len(sources)}")
    print(f"Image directory: {IMAGE_DIR}")
    print("========================================")

    return images, sources


def annotate_grounding_dino(
    images: list[dict[str, Any]],
    threshold: float = 0.35,
    nms_iou: float = 0.65,
) -> list[dict[str, Any]]:
    """Run Grounding DINO and return bounding boxes in COCO xywh pixel format."""
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
    )

    model_id = "IDEA-Research/grounding-dino-tiny"
    print(f"Loading Grounding DINO model: {model_id}")

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.eval()

    annotations: list[dict[str, Any]] = []
    annotation_id = 1

    def box_iou(a: list[float], b: list[float]) -> float:
        """Intersection-over-Union for two xyxy boxes."""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = iw * ih
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def nms(boxes: list[list[float]], scores: list[float]) -> list[int]:
        """Greedy NMS; suppress lower-score boxes with IoU above threshold."""
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        kept: list[int] = []
        while order:
            current = order.pop(0)
            kept.append(current)
            order = [
                candidate for candidate in order
                if box_iou(boxes[current], boxes[candidate]) < nms_iou
            ]
        return kept

    for index, item in enumerate(images, start=1):
        image_path = IMAGE_DIR / item["file_name"]
        if not image_path.is_file():
            print(f"Missing image, skipping: {image_path}")
            continue

        try:
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")

            # Keep COCO dimensions synchronized with the actual image file.
            item["width"] = image.width
            item["height"] = image.height

            inputs = processor(
                images=image,
                text="industrial robotic arm.",
                return_tensors="pt",
            )

            with torch.no_grad():
                outputs = model(**inputs)

            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=threshold,
                text_threshold=threshold,
                target_sizes=[(image.height, image.width)],
            )[0]

            candidate_boxes: list[list[float]] = []
            candidate_scores: list[float] = []

            for box, score in zip(results["boxes"], results["scores"]):
                x1, y1, x2, y2 = [float(value) for value in box.tolist()]
                x1 = max(0.0, min(x1, float(image.width)))
                x2 = max(0.0, min(x2, float(image.width)))
                y1 = max(0.0, min(y1, float(image.height)))
                y2 = max(0.0, min(y2, float(image.height)))

                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                candidate_boxes.append([x1, y1, x2, y2])
                candidate_scores.append(float(score))

            kept_indices = nms(candidate_boxes, candidate_scores)
            image_annotation_count = 0

            for candidate_index in kept_indices:
                x1, y1, x2, y2 = candidate_boxes[candidate_index]
                width, height = x2 - x1, y2 - y1
                score = candidate_scores[candidate_index]

                annotations.append({
                    "id": annotation_id,
                    "image_id": item["id"],
                    "category_id": CATEGORY["id"],
                    "bbox": [round(x1, 2), round(y1, 2), round(width, 2), round(height, 2)],
                    "area": round(width * height, 2),
                    "iscrowd": 0,
                    "score": round(score, 6),
                })
                annotation_id += 1
                image_annotation_count += 1

            print(
                f"[{index}/{len(images)}] "
                f"{item['file_name']}: {image_annotation_count} boxes"
            )

        except Exception as exc:
            print(f"Annotation failed for {item['file_name']}: {exc}")

    return annotations


def validate_coco(coco: dict[str, Any]) -> None:
    """Validate image IDs and bounding-box geometry in a COCO-style dataset."""
    image_ids = {image["id"] for image in coco["images"]}
    if len(image_ids) != len(coco["images"]):
        raise ValueError("Duplicate image IDs found.")

    image_by_id = {image["id"]: image for image in coco["images"]}
    annotation_ids = [ann["id"] for ann in coco["annotations"]]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("Duplicate annotation IDs found.")

    for annotation in coco["annotations"]:
        if annotation["image_id"] not in image_ids:
            raise ValueError(
                f"Annotation {annotation['id']} references a missing image."
            )

        x, y, width, height = annotation["bbox"]
        image = image_by_id[annotation["image_id"]]

        if width <= 0 or height <= 0 or x < 0 or y < 0:
            raise ValueError(
                f"Invalid bounding box in annotation {annotation['id']}: "
                f"{annotation['bbox']}"
            )

        if x + width > image["width"] + 1 or y + height > image["height"] + 1:
            raise ValueError(
                f"Bounding box exceeds image dimensions in annotation "
                f"{annotation['id']}: {annotation['bbox']}"
            )



def print_annotation_quality_report(coco: dict[str, Any]) -> None:
    """Print useful review flags; this does not claim labels are ground truth."""
    image_by_id = {image["id"]: image for image in coco["images"]}
    counts = {image["id"]: 0 for image in coco["images"]}
    low_scores = 0
    large_boxes = 0

    for ann in coco["annotations"]:
        counts[ann["image_id"]] += 1
        if float(ann.get("score", 1.0)) < 0.40:
            low_scores += 1
        image = image_by_id[ann["image_id"]]
        fraction = float(ann["area"]) / max(1, image["width"] * image["height"])
        if fraction > 0.85:
            large_boxes += 1

    no_detection = sum(1 for count in counts.values() if count == 0)
    print("\n========== ANNOTATION QUALITY FLAGS ==========")
    print(f"Images with no detections: {no_detection}")
    print(f"Low-confidence detections (<0.40): {low_scores}")
    print(f"Very large boxes (>85% image area): {large_boxes}")
    print("Review flagged samples visually; these are not automatic proof of errors.")
    print("==============================================")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect industrial robotic-arm images and create COCO annotations."
    )
    parser.add_argument("--query", default="industrial robotic arm")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--nms-iou", type=float, default=0.65, help="IoU threshold for duplicate-box suppression.")
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Collect images only; do not run Grounding DINO.",
    )
    parser.add_argument(
        "--annotate-existing",
        action="store_true",
        help="Annotate images already listed in annotations/instances.json.",
    )

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be greater than 0 and at most 1.")
    if not 0 < args.nms_iou <= 1:
        parser.error("--nms-iou must be greater than 0 and at most 1.")
    if args.annotate_existing and args.skip_model:
        parser.error("--annotate-existing cannot be combined with --skip-model.")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    output_path = ANN_DIR / "instances.json"

    if args.annotate_existing:
        if not output_path.exists():
            raise FileNotFoundError(
                f"Cannot annotate existing images: {output_path} does not exist."
            )

        existing_coco = json.loads(output_path.read_text(encoding="utf-8"))
        images = existing_coco.get("images", [])
        print(f"Loaded {len(images)} existing images from {output_path}")

        if not images:
            raise RuntimeError("The existing COCO file contains no images.")

        # Keep existing dataset metadata and category definitions.
        coco = existing_coco
        coco.setdefault("categories", [CATEGORY])
        coco.setdefault("info", {
            "description": "Industrial robotic arm dataset",
            "version": "1.0",
            "year": 2026,
        })
        coco.setdefault("licenses", [])

    else:
        print(f"Searching Wikimedia Commons for: {args.query}")
        file_pages = discover_file_pages(args.query, args.limit)
        print(f"Discovered {len(file_pages)} file pages")

        images, _ = download_images(file_pages, args.limit)
        print(f"Total usable images: {len(images)}")

        if not images:
            raise RuntimeError("No usable images found.")

        coco = {
            "info": {
                "description": "Industrial robotic arm dataset",
                "version": "1.0",
                "year": 2026,
            },
            "licenses": [],
            "images": images,
            "annotations": [],
            "categories": [CATEGORY],
        }

    if args.skip_model:
        annotations = coco.get("annotations", [])
        print("Model inference skipped; preserving existing annotations.")
    else:
        annotations = annotate_grounding_dino(images, args.threshold, args.nms_iou)
        coco["annotations"] = annotations

    validate_coco(coco)
    print_annotation_quality_report(coco)

    # Write only after annotation and validation complete.
    output_path.write_text(
        json.dumps(coco, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== DATASET SUMMARY ==========")
    print(f"Images: {len(coco['images'])}")
    print(f"Annotations: {len(coco['annotations'])}")
    print(f"COCO file: {output_path}")
    print("=====================================")


if __name__ == "__main__":
    main()
