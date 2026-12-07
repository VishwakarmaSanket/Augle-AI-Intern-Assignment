"""Fresh Playwright-based Wikimedia Commons collector and Grounding DINO annotator.

Implements D-001, D-003, D-004, D-017, D-018, and D-019:
- Browser discovery via Playwright headless Chromium (category traversal + Special:MediaSearch).
- Metadata and URL resolution via Wikimedia Commons MediaWiki imageinfo API.
- Configurable User-Agent contact via --contact or AUGLE_CONTACT (fail-fast if missing).
- Original image URL preference up to configurable 25 MB limit with verified high-res fallback.
- EXIF-corrected uint8 RGB pixel_std validation, resolution checks, and SHA-256 deduplication.
- Strict fresh dataset isolation (never defaults to or modifies legacy data/images or instances.json).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, unquote, urlparse

import numpy as np
import requests
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE_DIR = ROOT / "data" / "fresh_images"
DEFAULT_SOURCES_PATH = ROOT / "data" / "fresh_sources.json"
DEFAULT_ANN_PATH = ROOT / "annotations" / "fresh_instances.json"
DEFAULT_REPORT_PATH = ROOT / "audit_output" / "fresh" / "collection_report.json"

LEGACY_PROTECTED_PATHS = {
    (ROOT / "data" / "images").resolve(),
    (ROOT / "data" / "sources.json").resolve(),
    (ROOT / "annotations" / "instances.json").resolve(),
}

API = "https://commons.wikimedia.org/w/api.php"
COMMONS_BASE = "https://commons.wikimedia.org"

SUPPORTED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIME_TO_EXTENSION = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

DEFAULT_CATEGORIES = [
    "Category:Industrial_robots",
    "Category:Welding_robots",
    "Category:ABB_robots",
    "Category:Fanuc_robots",
    "Category:Yaskawa_robots",
    "Category:Baxter_(robot)",
    "Category:Sawyer_(robot)",
    "Category:Selective_Compliant_Assembly_Robot_Arm",
    "Category:Palletizers",
    "Category:Dobot",
    "Category:Programmable_Universal_Machine_for_Assembly",
]

DEFAULT_QUERIES = [
    "industrial robot",
    "robotic arm",
    "welding robot",
    "ABB industrial robot",
    "FANUC robot",
    "Yaskawa robot",
    "collaborative robot arm",
    "laboratory robotic arm",
]

DEFAULT_EXCLUDED_CATEGORIES = {
    "Category:Automated_guided_vehicles",
    "Category:Teach_pendants",
    "Category:SMT_placement_machines",
    "Category:People_with_industrial_robots",
    "Category:Robot_configurations",
    "Category:Industrial_robots_by_country",
    "Category:Hilare_robot_-_CnAM_44687",
    "Category:Squirel_robot_-_CnAM_45281",
}

CATEGORY = {
    "id": 1,
    "name": "industrial_robotic_arm",
    "supercategory": "industrial_equipment",
}

REQUIRED_PROVENANCE_FIELDS = {
    "file_name",
    "sha256",
    "source_platform",
    "source_url",
    "downloaded_url",
    "original_url",
    "mime_type",
    "file_size_bytes",
    "fallback_status",
    "width",
    "height",
    "creator",
    "license_name",
    "license_url",
    "attribution_required",
    "attribution_text",
    "retrieval_date",
    "source_group_id",
    "download_status",
}


def resolve_contact(cli_contact: str | None = None) -> str:
    """Resolve configurable User-Agent contact info or fail fast if missing."""
    contact = (cli_contact if cli_contact is not None else os.getenv("AUGLE_CONTACT", "")).strip()
    if not contact or "YOUR_REAL_EMAIL" in contact or "example.com" in contact.lower():
        raise ValueError(
            "A valid User-Agent contact identifier is required for Wikimedia requests. "
            "Pass --contact '<email or public repo URL>' or set AUGLE_CONTACT."
        )
    return contact


def build_user_agent(contact: str) -> str:
    """Construct a policy-compliant Wikimedia User-Agent string."""
    return f"AugleAIMLAssignmentCollector/2.0 ({contact})"


def assert_not_legacy_path(path: Path) -> None:
    """Guard against modifying legacy dataset artifacts (D-004)."""
    resolved = path.resolve()
    if resolved in LEGACY_PROTECTED_PATHS:
        raise ValueError(
            f"Refusing to modify legacy baseline artifact: {path}. "
            "Use isolated fresh paths under data/fresh_images/, data/fresh_sources.json, "
            "and annotations/fresh_instances.json."
        )


def clean_html_text(raw: str | None) -> str:
    """Strip HTML tags and decode entities without fabricating missing metadata."""
    if not raw:
        return ""
    stripped = re.sub(r"<[^>]+>", " ", str(raw))
    unescaped = html.unescape(stripped)
    return re.sub(r"\s+", " ", unescaped).strip()


def normalize_license(raw_name: str | None, license_url: str | None = None) -> tuple[bool, str, str]:
    """Validate and normalize Wikimedia license names against D-019 policy.

    Allowed: CC0, Public Domain (PD/PDM), CC BY, CC BY-SA.
    Rejected: CC BY-NC*, Unknown/empty, All Rights Reserved, Fair use, other.
    """
    name = clean_html_text(raw_name)
    url = (license_url or "").strip()
    if not name:
        return False, "Unknown", url

    lowered = name.lower()
    if any(bad in lowered for bad in ("unknown", "all rights reserved", "fair use", "noncommercial", "-nc", " nc")):
        return False, name, url

    if re.search(r"\bcc0\b", lowered):
        return True, name, url or "https://creativecommons.org/publicdomain/zero/1.0/"

    if "public domain" in lowered or re.fullmatch(r"pd(m|-.*)?", lowered):
        return True, name, url

    if re.search(r"\bcc[\s-]*by[\s-]*sa\b", lowered):
        return True, name, url

    if re.search(r"\bcc[\s-]*by\b", lowered):
        return True, name, url

    return False, name, url


def is_relevant_category(category_title_or_url: str, excluded_categories: set[str] | None = None) -> bool:
    """Filter out known off-topic or noisy subcategories during traversal."""
    excluded = excluded_categories if excluded_categories is not None else DEFAULT_EXCLUDED_CATEGORIES
    excluded_norm = {item.replace(" ", "_").split("/wiki/")[-1].lower() for item in excluded}
    slug = unquote(category_title_or_url).split("#")[0].split("?")[0].split("/wiki/")[-1].replace(" ", "_")
    slug_lower = slug.lower()
    if slug_lower in excluded_norm:
        return False
    noisy_keywords = ("by_country", "agv", "automated_guided", "teach_pendant", "people_with", "smt_placement")
    return not any(token in slug_lower for token in noisy_keywords)


def _title_from_file_url(file_page_url: str) -> str | None:
    marker = "/wiki/File:"
    if marker not in file_page_url:
        return None
    part = file_page_url.split(marker, 1)[1].split("#", 1)[0].split("?", 1)[0]
    if not part:
        return None
    return "File:" + unquote(part).replace("_", " ")


def _extract_dom_file_links(page: Any, selector: str = 'a[href*="/wiki/File:"]') -> list[str]:
    hrefs = page.eval_on_selector_all(selector, "els => els.map(e => e.href)")
    seen: set[str] = set()
    urls: list[str] = []
    for href in hrefs:
        clean = str(href).split("#", 1)[0].split("?", 1)[0]
        if "/wiki/File:" in clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)
    return urls


def _extract_dom_subcategories(page: Any) -> list[str]:
    hrefs = page.eval_on_selector_all(
        '#mw-subcategories a[href*="/wiki/Category:"]',
        "els => els.map(e => e.href)",
    )
    seen: set[str] = set()
    urls: list[str] = []
    for href in hrefs:
        clean = str(href).split("#", 1)[0].split("?", 1)[0]
        if "/wiki/Category:" in clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)
    return urls


def discover_wikimedia_playwright(
    categories: list[str],
    queries: list[str],
    user_agent: str,
    max_cat_pages: int = 5,
    max_scrolls: int = 5,
    traverse_subcategories: bool = True,
    excluded_categories: set[str] | None = None,
    request_delay: float = 1.0,
    playwright_factory: Callable[[], Any] | None = None,
) -> list[dict[str, str]]:
    """Discover Wikimedia Commons File: pages using headless Chromium DOM navigation."""
    if playwright_factory is None:
        from playwright.sync_api import sync_playwright
        playwright_factory = sync_playwright

    discovered: dict[str, dict[str, str]] = {}
    chromium_log_path = str(Path(tempfile.gettempdir()) / "augle_chromium_debug.log")
    launch_env = {**os.environ, "CHROME_LOG_FILE": chromium_log_path}

    def record_links(urls: list[str], source_label: str) -> None:
        for url in urls:
            title = _title_from_file_url(url)
            if not title:
                continue
            ext = Path(unquote(url)).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            if url not in discovered:
                discovered[url] = {
                    "file_page_url": url,
                    "title": title,
                    "discovery_source": source_label,
                }

    with playwright_factory() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-logging", "--log-level=3", f"--log-file={chromium_log_path}"],
            env=launch_env,
        )
        try:
            context = browser.new_context(
                user_agent=user_agent,
                viewport={"width": 1440, "height": 900},
            )
            page = context.new_page()

            visited_categories: set[str] = set()
            category_queue: list[tuple[str, int]] = [(cat, 0) for cat in categories]

            while category_queue:
                cat_item, depth = category_queue.pop(0)
                slug = cat_item.split("/wiki/")[-1].replace(" ", "_")
                if not slug.startswith("Category:"):
                    slug = f"Category:{slug}"
                if slug in visited_categories or not is_relevant_category(slug, excluded_categories):
                    continue
                visited_categories.add(slug)

                cat_url = f"{COMMONS_BASE}/wiki/{quote(slug, safe=':()_-')}"
                try:
                    resp = page.goto(cat_url, wait_until="domcontentloaded", timeout=30000)
                except Exception as exc:
                    print(f"Category navigation failed ({slug}): {exc}")
                    continue

                if resp is not None and resp.status >= 400:
                    print(f"Skipping category {slug} (HTTP {resp.status})")
                    continue

                for page_num in range(max_cat_pages):
                    links = _extract_dom_file_links(page, '#mw-pages a[href*="/wiki/File:"]')
                    if not links:
                        links = _extract_dom_file_links(page)
                    record_links(links, f"wikimedia:{slug}")

                    if page_num == 0 and traverse_subcategories and depth == 0:
                        for sub_url in _extract_dom_subcategories(page):
                            sub_slug = unquote(sub_url).split("/wiki/")[-1].replace(" ", "_")
                            if sub_slug not in visited_categories and is_relevant_category(sub_slug, excluded_categories):
                                category_queue.append((sub_slug, depth + 1))

                    next_link = page.locator('#mw-pages a:has-text("next page")').first
                    if next_link.count() == 0:
                        break
                    try:
                        next_link.click()
                        page.wait_for_load_state("domcontentloaded")
                    except Exception:
                        break
                    if request_delay > 0:
                        time.sleep(request_delay)

                if request_delay > 0:
                    time.sleep(request_delay)

            for query in queries:
                encoded_q = quote(query.strip()).replace("%20", "+")
                search_url = f"{COMMONS_BASE}/wiki/Special:MediaSearch?search={encoded_q}&type=image"
                try:
                    resp = page.goto(search_url, wait_until="networkidle", timeout=30000)
                except Exception as exc:
                    print(f"MediaSearch navigation failed ({query}): {exc}")
                    continue

                if resp is not None and resp.status >= 400:
                    continue

                prev_count = -1
                for _ in range(max_scrolls):
                    links = _extract_dom_file_links(page)
                    record_links(links, f"wikimedia:search:{query}")
                    if len(links) == prev_count:
                        break
                    prev_count = len(links)

                    try:
                        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                        page.wait_for_timeout(1200)
                        load_more = page.locator('button:has-text("Load more")')
                        if load_more.count() > 0 and load_more.first.is_visible():
                            load_more.first.click()
                            page.wait_for_timeout(1800)
                    except Exception:
                        break

                links = _extract_dom_file_links(page)
                record_links(links, f"wikimedia:search:{query}")
                if request_delay > 0:
                    time.sleep(request_delay)
        finally:
            browser.close()

    return list(discovered.values())


def request_with_retries(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    max_attempts: int = 4,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Execute HTTP GET with HTTP 429 Retry-After and exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait_seconds = float(retry_after) if retry_after else float(15 * (2 ** attempt))
                except ValueError:
                    wait_seconds = float(15 * (2 ** attempt))
                if attempt < max_attempts - 1:
                    sleep_fn(wait_seconds)
                    continue
                response.raise_for_status()

            if 500 <= response.status_code < 600:
                if attempt < max_attempts - 1:
                    sleep_fn(float(5 * (2 ** attempt)))
                    continue
                response.raise_for_status()

            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                sleep_fn(float(5 * (2 ** attempt)))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def fetch_imageinfo_batch(
    session: requests.Session,
    titles: list[str],
    thumb_width: int = 1920,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, dict[str, Any]]:
    """Fetch MediaWiki imageinfo metadata for a batch of up to 50 File: titles."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": thumb_width,
        "titles": "|".join(titles),
    }
    resp = request_with_retries(session, API, params=params, timeout=30, sleep_fn=sleep_fn)
    payload = resp.json()
    pages = payload.get("query", {}).get("pages", {})
    by_title: dict[str, dict[str, Any]] = {}
    for page_data in pages.values():
        title = page_data.get("title")
        info_list = page_data.get("imageinfo", [])
        if title and info_list:
            by_title[title] = info_list[0]
    return by_title


def select_download_candidate(
    info: dict[str, Any],
    max_download_bytes: int = 25 * 1024 * 1024,
    min_long_side: int = 1024,
    min_short_side: int = 512,
) -> tuple[bool, dict[str, Any]]:
    """Select original URL (preferred <= max_download_bytes) or high-res fallback."""
    orig_url = info.get("url") or ""
    orig_w = int(info.get("width") or 0)
    orig_h = int(info.get("height") or 0)
    orig_size = int(info.get("size") or 0)
    orig_mime = (info.get("mime") or "").lower()

    thumb_url = info.get("thumburl") or ""
    thumb_w = int(info.get("thumbwidth") or orig_w)
    thumb_h = int(info.get("thumbheight") or orig_h)
    thumb_mime = (info.get("thumbmime") or orig_mime).lower()

    def meets_res(w: int, h: int) -> bool:
        return w > 0 and h > 0 and max(w, h) >= min_long_side and min(w, h) >= min_short_side

    if orig_url and orig_mime in SUPPORTED_MIME_TYPES and orig_size <= max_download_bytes:
        if not meets_res(orig_w, orig_h):
            return False, {"reason": "rejected_resolution", "width": orig_w, "height": orig_h}
        return True, {
            "downloaded_url": orig_url,
            "original_url": orig_url,
            "fallback_status": "original",
            "expected_mime": orig_mime,
            "expected_size_bytes": orig_size,
        }

    # Try high-resolution thumbnail fallback if original exceeded limit or used unsupported container (e.g., TIFF).
    if thumb_url and thumb_mime in SUPPORTED_MIME_TYPES:
        if not meets_res(thumb_w, thumb_h):
            return False, {"reason": "rejected_fallback_resolution", "width": thumb_w, "height": thumb_h}
        return True, {
            "downloaded_url": thumb_url,
            "original_url": orig_url,
            "fallback_status": "thumbnail_fallback",
            "expected_mime": thumb_mime,
            "expected_size_bytes": orig_size,
        }

    if orig_mime and orig_mime not in SUPPORTED_MIME_TYPES:
        return False, {"reason": "rejected_mime", "mime": orig_mime}
    if orig_size > max_download_bytes:
        return False, {"reason": "rejected_oversized_no_fallback", "size_bytes": orig_size}
    return False, {"reason": "rejected_missing_url"}


def validate_and_decode_image_bytes(
    raw_bytes: bytes,
    min_long_side: int = 1024,
    min_short_side: int = 512,
    min_pixel_std: float = 5.0,
) -> tuple[bool, dict[str, Any]]:
    """Decode bytes, apply EXIF transpose, verify resolution, and compute uint8 pixel_std.

    pixel_std is explicitly calculated on the EXIF-corrected RGB uint8 (0-255) image
    before any float normalization.
    """
    try:
        with Image.open(BytesIO(raw_bytes)) as opened:
            img_format = (opened.format or "").upper()
            transposed = ImageOps.exif_transpose(opened)
            rgb_image = transposed.convert("RGB")
    except Exception as exc:
        return False, {"reason": "rejected_corrupt", "error": str(exc)}

    width, height = rgb_image.size
    if max(width, height) < min_long_side or min(width, height) < min_short_side:
        return False, {
            "reason": "rejected_resolution",
            "width": width,
            "height": height,
        }

    arr_uint8 = np.asarray(rgb_image, dtype=np.uint8)
    pixel_std = float(arr_uint8.std())
    is_quality_ok = pixel_std >= min_pixel_std

    return True, {
        "image": rgb_image,
        "format": img_format or "JPEG",
        "width": width,
        "height": height,
        "pixel_std": round(pixel_std, 4),
        "quality_passed": is_quality_ok,
        "reason": None if is_quality_ok else "rejected_blank_pixel_std",
    }


def validate_sources_schema(sources: list[dict[str, Any]], image_dir: Path | None = None) -> None:
    """Validate 1:1 provenance schema completeness (D-019)."""
    seen_files: set[str] = set()
    seen_hashes: set[str] = set()
    for index, record in enumerate(sources):
        missing = sorted(REQUIRED_PROVENANCE_FIELDS - set(record.keys()))
        if missing:
            raise ValueError(f"Provenance record {index} missing required fields: {missing}")

        file_name = str(record["file_name"])
        sha = str(record["sha256"])
        if file_name in seen_files:
            raise ValueError(f"Duplicate file_name in provenance ledger: {file_name}")
        if len(sha) != 64:
            raise ValueError(f"Invalid SHA-256 hex digest for {file_name}: {sha!r}")
        if sha in seen_hashes:
            raise ValueError(f"Duplicate sha256 in provenance ledger: {sha}")
        seen_files.add(file_name)
        seen_hashes.add(sha)

        allowed, _, _ = normalize_license(record.get("license_name"), record.get("license_url"))
        if not allowed:
            raise ValueError(f"Disallowed or unverified license for {file_name}: {record.get('license_name')!r}")
        if not record.get("source_url") or not record.get("downloaded_url"):
            raise ValueError(f"Missing source_url or downloaded_url for {file_name}")
        if image_dir is not None:
            file_path = image_dir / file_name
            if not file_path.is_file():
                raise ValueError(f"Provenance record references missing image file: {file_path}")
            actual_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual_sha != sha:
                raise ValueError(
                    f"SHA-256 mismatch for {file_name}: provenance={sha}, disk={actual_sha}"
                )


def compute_source_group_id(
    source_url: str,
    title: str,
    creator: str,
) -> str:
    """Compute a deterministic, verifiable source_group_id for group-aware splitting.

    Uses Wikimedia title stem + verified creator rather than discovery route, so:
    - Numbered photo series (e.g. '... File1.JPG', '... File2.JPG', '... - 02.jpg')
      and derivative edits ('... resized.jpg') share one group ID.
    - Unrelated images discovered in the same category or missing creator metadata
      do not collapse into a single group.
    """
    raw_title = title or (_title_from_file_url(source_url) or source_url)
    stem = Path(unquote(raw_title)).stem
    if stem.lower().startswith("file:"):
        stem = stem[5:]
    normalized = re.sub(r"[_\s]+", " ", stem).strip().lower()
    # Strip common trailing derivative/sequence markers to group genuine series/variants.
    base = re.sub(
        r"(?:[\s,._-]*(?:\(\d+\)|#\d+|file\s*\d+|part\s*\d+|v\d+|ver\s*\d+|"
        r"resized|cropped|crop|edited|small|large|thumb|detail|\d{1,3}))+$",
        "",
        normalized,
        flags=re.IGNORECASE,
    ).strip(" ,._-")
    base_tokens = [tok for tok in re.split(r"[^a-z0-9]+", base) if tok]
    full_slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_") or "untitled"
    base_slug = "_".join(base_tokens)

    has_known_creator = bool(creator and creator != "Not specified in source metadata")
    if has_known_creator:
        creator_slug = re.sub(r"[^a-z0-9]+", "_", creator.lower()).strip("_") or "creator"
        if base_tokens:
            return f"wikimedia:series:{creator_slug}:{base_slug}"
        return f"wikimedia:file:{creator_slug}:{full_slug}"

    if len(base_tokens) >= 3:
        return f"wikimedia:series:unspecified:{base_slug}"
    return f"wikimedia:file:{full_slug}"


def load_existing_dataset(
    annotations_path: Path,
    sources_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load existing COCO dataset (preserving annotations) and provenance ledger."""
    coco: dict[str, Any] = {
        "info": {
            "description": "Fresh industrial robotic arm dataset",
            "version": "2.0",
            "year": 2026,
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [CATEGORY],
    }
    sources: list[dict[str, Any]] = []

    if annotations_path.exists():
        loaded = json.loads(annotations_path.read_text(encoding="utf-8"))
        coco["info"] = loaded.get("info", coco["info"])
        coco["licenses"] = loaded.get("licenses", [])
        coco["images"] = loaded.get("images", [])
        coco["annotations"] = loaded.get("annotations", [])
        coco["categories"] = loaded.get("categories") or [CATEGORY]

    if sources_path.exists():
        sources = json.loads(sources_path.read_text(encoding="utf-8"))

    return coco, sources


def collect_fresh_images(
    discovered_items: list[dict[str, str]],
    image_dir: Path,
    sources_path: Path,
    annotations_path: Path,
    user_agent: str,
    limit: int = 150,
    max_download_bytes: int = 25 * 1024 * 1024,
    thumb_width: int = 1920,
    min_long_side: int = 1024,
    min_short_side: int = 512,
    min_pixel_std: float = 5.0,
    request_delay: float = 1.5,
    session: requests.Session | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Retrieve metadata, download, validate, deduplicate, and save fresh images."""
    assert_not_legacy_path(image_dir)
    assert_not_legacy_path(sources_path)
    assert_not_legacy_path(annotations_path)

    image_dir.mkdir(parents=True, exist_ok=True)
    sources_path.parent.mkdir(parents=True, exist_ok=True)
    annotations_path.parent.mkdir(parents=True, exist_ok=True)

    coco, sources = load_existing_dataset(annotations_path, sources_path)
    existing_images = [
        item for item in coco.get("images", [])
        if (image_dir / item.get("file_name", "")).is_file()
    ]
    coco["images"] = existing_images

    known_source_urls = {s.get("source_url") for s in sources if s.get("source_url")}
    known_hashes = {s.get("sha256") for s in sources if s.get("sha256")}
    used_file_names = {item["file_name"] for item in existing_images}
    next_image_id = max((int(item["id"]) for item in existing_images), default=0) + 1

    if session is None:
        session = requests.Session()
    session.headers.update({"User-Agent": user_agent})

    counters = {
        "playwright_discovered_file_pages": len(discovered_items),
        "downloaded_highres_images": len(existing_images),
        "license_eligible_images": len(existing_images),
        "quality_passed_images": len(existing_images),
        "sha256_unique_images": len(existing_images),
        "annotated_human_verified_images": 0,
    }
    rejections: Counter[str] = Counter()

    discovery_by_title = {item["title"]: item for item in discovered_items}
    titles = list(discovery_by_title.keys())

    for start in range(0, len(titles), 50):
        if counters["downloaded_highres_images"] >= limit:
            break
        batch_titles = titles[start:start + 50]
        try:
            info_by_title = fetch_imageinfo_batch(
                session, batch_titles, thumb_width=thumb_width, sleep_fn=sleep_fn
            )
        except Exception as exc:
            print(f"Metadata batch failed: {exc}")
            rejections["failed_metadata_batch"] += len(batch_titles)
            continue

        for title in batch_titles:
            if counters["downloaded_highres_images"] >= limit:
                break
            info = info_by_title.get(title)
            if not info:
                rejections["missing_imageinfo"] += 1
                continue

            disc = discovery_by_title[title]
            source_url = info.get("descriptionurl") or disc["file_page_url"]
            if source_url in known_source_urls:
                rejections["skipped_known_source_url"] += 1
                continue

            extmeta = info.get("extmetadata", {})
            raw_license = extmeta.get("LicenseShortName", {}).get("value", "")
            raw_license_url = extmeta.get("LicenseUrl", {}).get("value", "")
            license_ok, license_name, license_url = normalize_license(raw_license, raw_license_url)
            if not license_ok:
                rejections["rejected_license"] += 1
                continue

            cand_ok, cand = select_download_candidate(
                info,
                max_download_bytes=max_download_bytes,
                min_long_side=min_long_side,
                min_short_side=min_short_side,
            )
            if not cand_ok:
                rejections[str(cand.get("reason", "rejected_candidate"))] += 1
                continue

            try:
                dl_resp = request_with_retries(
                    session, cand["downloaded_url"], timeout=40, sleep_fn=sleep_fn
                )
                raw_bytes = dl_resp.content
            except Exception as exc:
                print(f"Download failed for {title}: {exc}")
                rejections["failed_download"] += 1
                continue

            if len(raw_bytes) > max_download_bytes:
                rejections["rejected_oversized_bytes"] += 1
                continue

            decoded_ok, decoded = validate_and_decode_image_bytes(
                raw_bytes,
                min_long_side=min_long_side,
                min_short_side=min_short_side,
                min_pixel_std=min_pixel_std,
            )
            if not decoded_ok:
                rejections[str(decoded.get("reason", "rejected_decode"))] += 1
                continue

            # Downloaded bytes decoded cleanly and satisfy the high-resolution floor.
            counters["downloaded_highres_images"] += 1
            counters["license_eligible_images"] += 1

            if not decoded["quality_passed"]:
                rejections["rejected_blank_pixel_std"] += 1
                continue
            counters["quality_passed_images"] += 1

            raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if raw_sha256 in known_hashes:
                rejections["rejected_duplicate_sha256"] += 1
                continue

            out_buf = BytesIO()
            actual_mime = cand["expected_mime"]
            save_ext = MIME_TO_EXTENSION.get(actual_mime, ".jpg")
            rgb_image: Image.Image = decoded["image"]
            if save_ext == ".png":
                rgb_image.save(out_buf, format="PNG", optimize=True)
            elif save_ext == ".webp":
                rgb_image.save(out_buf, format="WEBP", quality=92)
            else:
                rgb_image.save(out_buf, format="JPEG", quality=92, optimize=True)
                actual_mime = "image/jpeg"
                save_ext = ".jpg"

            saved_bytes = out_buf.getvalue()
            saved_sha256 = hashlib.sha256(saved_bytes).hexdigest()
            if saved_sha256 in known_hashes:
                rejections["rejected_duplicate_sha256"] += 1
                continue

            filename = f"fresh_robot_arm_{next_image_id:04d}{save_ext}"
            while filename in used_file_names:
                next_image_id += 1
                filename = f"fresh_robot_arm_{next_image_id:04d}{save_ext}"

            (image_dir / filename).write_bytes(saved_bytes)
            counters["sha256_unique_images"] += 1

            raw_artist = extmeta.get("Artist", {}).get("value", "")
            creator = clean_html_text(raw_artist) or "Not specified in source metadata"
            attrib_req_raw = str(extmeta.get("AttributionRequired", {}).get("value", "")).strip().lower()
            attribution_required = (
                attrib_req_raw in {"true", "1", "yes"}
                if attrib_req_raw
                else ("cc0" not in license_name.lower() and "public domain" not in license_name.lower())
            )
            attribution_text = (
                f"{creator} / Wikimedia Commons / {license_name}"
                if attribution_required
                else f"Wikimedia Commons / {license_name}"
            )
            source_group_id = compute_source_group_id(
                source_url=source_url,
                title=title,
                creator=creator,
            )

            coco["images"].append({
                "id": next_image_id,
                "file_name": filename,
                "width": decoded["width"],
                "height": decoded["height"],
            })
            sources.append({
                "file_name": filename,
                "sha256": saved_sha256,
                "source_platform": "wikimedia_commons",
                "source_url": source_url,
                "downloaded_url": cand["downloaded_url"],
                "original_url": cand["original_url"],
                "mime_type": actual_mime,
                "file_size_bytes": len(saved_bytes),
                "fallback_status": cand["fallback_status"],
                "width": decoded["width"],
                "height": decoded["height"],
                "creator": creator,
                "license_name": license_name,
                "license_url": license_url,
                "attribution_required": attribution_required,
                "attribution_text": attribution_text,
                "retrieval_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_group_id": source_group_id,
                "download_status": "downloaded",
            })

            known_source_urls.add(source_url)
            known_hashes.add(raw_sha256)
            known_hashes.add(saved_sha256)
            used_file_names.add(filename)
            next_image_id += 1

            if request_delay > 0:
                sleep_fn(request_delay)

    validate_sources_schema(sources, image_dir=image_dir)
    sources_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "counters": counters,
        "rejections": dict(rejections),
        "image_dir": str(image_dir),
        "sources_path": str(sources_path),
        "annotations_path": str(annotations_path),
    }
    return coco, sources, report


def annotate_grounding_dino(
    images: list[dict[str, Any]],
    image_dir: Path,
    threshold: float = 0.35,
    nms_iou: float = 0.65,
    existing_annotations: list[dict[str, Any]] | None = None,
    overwrite: bool = False,
    annotated_image_ids: set[int] | None = None,
    detector_fn: Callable[[Image.Image], tuple[list[list[float]], list[float]]] | None = None,
    max_images: int | None = None,
    dino_shortest_edge: int | None = None,
    processed_ids_out: set[int] | None = None,
    progress_callback: Callable[[list[dict[str, Any]], set[int]], None] | None = None,
    checkpoint_interval: int = 15,
) -> list[dict[str, Any]]:
    """Run Grounding DINO incrementally and return proposal boxes in COCO xywh format."""
    preserved = [] if overwrite else [dict(ann) for ann in (existing_annotations or [])]
    skip_ids: set[int] = set()
    if not overwrite:
        skip_ids = {int(ann["image_id"]) for ann in preserved} | {
            int(img_id) for img_id in (annotated_image_ids or set())
        }

    pending_images = [item for item in images if int(item["id"]) not in skip_ids]
    if max_images is not None:
        pending_images = pending_images[: max(0, int(max_images))]
    if not pending_images:
        print("All images already have proposal records; skipping model inference.")
        return preserved

    annotations: list[dict[str, Any]] = preserved
    annotation_id = max((int(ann["id"]) for ann in annotations), default=0) + 1

    processor = None
    model = None
    if detector_fn is None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        model_id = "IDEA-Research/grounding-dino-tiny"
        print(f"Loading Grounding DINO model: {model_id}")
        proc_kwargs: dict[str, Any] = {}
        if dino_shortest_edge is not None:
            proc_kwargs["size"] = {
                "shortest_edge": int(dino_shortest_edge),
                "longest_edge": max(int(dino_shortest_edge), int(round(dino_shortest_edge * 1.56))),
            }
        processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        model.eval()

    def box_iou(a: list[float], b: list[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        intersection = iw * ih
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def nms(boxes: list[list[float]], scores: list[float]) -> list[int]:
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        kept: list[int] = []
        while order:
            current = order.pop(0)
            kept.append(current)
            order = [c for c in order if box_iou(boxes[current], boxes[c]) < nms_iou]
        return kept

    for index, item in enumerate(pending_images, start=1):
        image_path = image_dir / item["file_name"]
        if not image_path.is_file():
            print(f"Missing image, skipping: {image_path}")
            continue

        try:
            with Image.open(image_path) as source_image:
                image = ImageOps.exif_transpose(source_image).convert("RGB")
            item["width"] = image.width
            item["height"] = image.height

            if detector_fn is not None:
                raw_boxes, raw_scores = detector_fn(image)
            else:
                assert processor is not None and model is not None
                inputs = processor(images=image, text="industrial robotic arm.", return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)

                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    box_threshold=threshold,
                    text_threshold=threshold,
                    target_sizes=[(image.height, image.width)],
                )[0]
                raw_boxes = [box.tolist() for box in results["boxes"]]
                raw_scores = [float(s) for s in results["scores"]]

            candidate_boxes: list[list[float]] = []
            candidate_scores: list[float] = []
            for box, score in zip(raw_boxes, raw_scores):
                x1, y1, x2, y2 = [float(v) for v in box]
                x1 = max(0.0, min(x1, float(image.width)))
                x2 = max(0.0, min(x2, float(image.width)))
                y1 = max(0.0, min(y1, float(image.height)))
                y2 = max(0.0, min(y2, float(image.height)))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                candidate_boxes.append([x1, y1, x2, y2])
                candidate_scores.append(float(score))

            for candidate_index in nms(candidate_boxes, candidate_scores):
                x1, y1, x2, y2 = candidate_boxes[candidate_index]
                rx = round(x1, 2)
                ry = round(y1, 2)
                rw = round(x2 - x1, 2)
                rh = round(y2 - y1, 2)
                if rw <= 0 or rh <= 0:
                    continue
                score = candidate_scores[candidate_index]
                annotations.append({
                    "id": annotation_id,
                    "image_id": int(item["id"]),
                    "category_id": CATEGORY["id"],
                    "bbox": [rx, ry, rw, rh],
                    "area": round(rw * rh, 2),
                    "iscrowd": 0,
                    "score": round(score, 6),
                })
                annotation_id += 1

            if processed_ids_out is not None:
                processed_ids_out.add(int(item["id"]))
            print(f"[{index}/{len(pending_images)}] {item['file_name']}")
            if (
                progress_callback is not None
                and checkpoint_interval > 0
                and index % checkpoint_interval == 0
                and processed_ids_out is not None
            ):
                progress_callback(annotations, processed_ids_out)
        except Exception as exc:
            print(f"Annotation failed for {item['file_name']}: {exc}")

    return annotations


def validate_coco(
    coco: dict[str, Any],
    check_area: bool = True,
    require_verified_gt: bool = False,
) -> None:
    """Validate COCO structure, foreign keys, finite geometry, iscrowd, and bounds (D-001)."""
    for key in ("info", "licenses", "images", "annotations", "categories"):
        if key not in coco:
            raise ValueError(f"COCO dataset missing required top-level key: {key}")

    if require_verified_gt:
        stage = coco.get("info", {}).get("annotation_stage")
        if stage != "human_verified_ground_truth":
            raise ValueError(
                f"Verified ground truth requires info.annotation_stage='human_verified_ground_truth', got {stage!r}."
            )

    categories = coco["categories"]
    if not categories:
        raise ValueError("COCO dataset must define at least one category.")
    category_ids = {int(cat["id"]) for cat in categories}

    image_ids = {int(image["id"]) for image in coco["images"]}
    if len(image_ids) != len(coco["images"]):
        raise ValueError("Duplicate image IDs found.")

    image_by_id = {int(image["id"]): image for image in coco["images"]}
    for image in coco["images"]:
        if int(image.get("width", 0)) <= 0 or int(image.get("height", 0)) <= 0:
            raise ValueError(f"Image {image.get('id')} has non-positive dimensions.")

    annotation_ids = [int(ann["id"]) for ann in coco["annotations"]]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("Duplicate annotation IDs found.")

    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in image_ids:
            raise ValueError(f"Annotation {annotation['id']} references a missing image.")

        category_id = int(annotation.get("category_id", -1))
        if category_id not in category_ids:
            raise ValueError(
                f"Annotation {annotation['id']} references unknown category_id {category_id}."
            )

        if "iscrowd" not in annotation:
            raise ValueError(f"Annotation {annotation['id']} is missing required 'iscrowd' field.")
        iscrowd = annotation["iscrowd"]
        if isinstance(iscrowd, bool) or iscrowd not in (0, 1):
            raise ValueError(
                f"Annotation {annotation['id']} has invalid iscrowd={iscrowd!r}; expected 0 or 1."
            )

        if require_verified_gt and "score" in annotation:
            raise ValueError(
                f"Annotation {annotation['id']} contains proposal-only 'score' field in verified ground truth."
            )

        bbox = annotation.get("bbox", [])
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Annotation {annotation['id']} has invalid bbox format: {bbox}")

        coords = [float(v) for v in bbox]
        if not all(math.isfinite(v) for v in coords):
            raise ValueError(f"Annotation {annotation['id']} contains non-finite coordinates: {bbox}")

        x, y, width, height = coords
        image = image_by_id[image_id]
        if width <= 0 or height <= 0 or x < 0 or y < 0:
            raise ValueError(f"Invalid bounding box in annotation {annotation['id']}: {bbox}")

        if x + width > float(image["width"]) + 1e-3 or y + height > float(image["height"]) + 1e-3:
            raise ValueError(
                f"Bounding box exceeds image dimensions in annotation {annotation['id']}: {bbox}"
            )

        if check_area and "area" in annotation:
            area = float(annotation["area"])
            if not math.isfinite(area) or abs(area - round(width * height, 2)) > 0.05:
                raise ValueError(
                    f"Annotation {annotation['id']} area {area} inconsistent with bbox {bbox}"
                )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fresh Playwright collector and Grounding DINO annotator."
    )
    parser.add_argument("--contact", default=None, help="User-Agent contact (or set AUGLE_CONTACT).")
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--queries", nargs="+", default=list(DEFAULT_QUERIES))
    parser.add_argument("--limit", type=int, default=150, help="Target downloaded_highres_images count.")
    parser.add_argument("--max-cat-pages", type=int, default=5)
    parser.add_argument("--max-scrolls", type=int, default=5)
    parser.add_argument("--no-subcategories", action="store_true")
    parser.add_argument("--max-download-mb", type=float, default=25.0)
    parser.add_argument("--thumb-width", type=int, default=1920)
    parser.add_argument("--min-long-side", type=int, default=1024)
    parser.add_argument("--min-short-side", type=int, default=512)
    parser.add_argument("--min-pixel-std", type=float, default=5.0)
    parser.add_argument("--request-delay", type=float, default=1.5)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--nms-iou", type=float, default=0.65)
    parser.add_argument("--image-dir", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES_PATH))
    parser.add_argument("--annotations", default=str(DEFAULT_ANN_PATH))
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--skip-model", action="store_true", help="Collect images only; preserve existing annotations.")
    parser.add_argument("--annotate-existing", action="store_true", help="Annotate images already in --annotations.")
    parser.add_argument(
        "--overwrite-annotations",
        action="store_true",
        help="Explicitly replace existing annotations instead of annotating incrementally.",
    )
    parser.add_argument(
        "--proposal-limit",
        type=int,
        default=None,
        help="Maximum number of pending images to annotate in one batch.",
    )
    parser.add_argument(
        "--dino-shortest-edge",
        type=int,
        default=None,
        help="Optional resize shortest edge for faster CPU Grounding DINO proposals.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1.")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1].")
    if not 0 < args.nms_iou <= 1:
        parser.error("--nms-iou must be in (0, 1].")
    if args.annotate_existing and args.skip_model:
        parser.error("--annotate-existing cannot be combined with --skip-model.")

    image_dir = Path(args.image_dir)
    sources_path = Path(args.sources)
    annotations_path = Path(args.annotations)
    report_path = Path(args.report)

    assert_not_legacy_path(image_dir)
    assert_not_legacy_path(sources_path)
    assert_not_legacy_path(annotations_path)

    if args.annotate_existing:
        if not annotations_path.exists():
            raise FileNotFoundError(f"Cannot annotate existing images: {annotations_path} does not exist.")
        coco, _ = load_existing_dataset(annotations_path, sources_path)
        if not coco["images"]:
            raise RuntimeError("The existing COCO file contains no images.")
        report = None
    else:
        contact = resolve_contact(args.contact)
        user_agent = build_user_agent(contact)
        discovered = discover_wikimedia_playwright(
            categories=args.categories,
            queries=args.queries,
            user_agent=user_agent,
            max_cat_pages=args.max_cat_pages,
            max_scrolls=args.max_scrolls,
            traverse_subcategories=not args.no_subcategories,
            request_delay=args.request_delay,
        )
        coco, _, report = collect_fresh_images(
            discovered_items=discovered,
            image_dir=image_dir,
            sources_path=sources_path,
            annotations_path=annotations_path,
            user_agent=user_agent,
            limit=args.limit,
            max_download_bytes=int(args.max_download_mb * 1024 * 1024),
            thumb_width=args.thumb_width,
            min_long_side=args.min_long_side,
            min_short_side=args.min_short_side,
            min_pixel_std=args.min_pixel_std,
            request_delay=args.request_delay,
        )

    coco.setdefault("info", {})
    if args.skip_model:
        coco["info"].setdefault("annotation_stage", "unverified_proposals")
        print("Model inference skipped; preserving existing annotations.")
    else:
        if (
            coco["info"].get("annotation_stage") == "human_verified_ground_truth"
            and not args.overwrite_annotations
        ):
            raise ValueError(
                "Refusing to modify human_verified_ground_truth annotations without --overwrite-annotations."
            )
        prior_processed = (
            set()
            if args.overwrite_annotations
            else {int(i) for i in coco["info"].get("annotated_image_ids", [])}
        )
        newly_processed: set[int] = set()

        def _checkpoint(current_anns: list[dict[str, Any]], done_ids: set[int]) -> None:
            coco["annotations"] = current_anns
            coco["info"]["annotation_stage"] = "unverified_proposals"
            coco["info"]["annotated_image_ids"] = sorted(prior_processed | done_ids)
            validate_coco(coco)
            annotations_path.parent.mkdir(parents=True, exist_ok=True)
            annotations_path.write_text(
                json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        coco["annotations"] = annotate_grounding_dino(
            coco["images"],
            image_dir=image_dir,
            threshold=args.threshold,
            nms_iou=args.nms_iou,
            existing_annotations=coco.get("annotations", []),
            overwrite=args.overwrite_annotations,
            annotated_image_ids=prior_processed,
            max_images=args.proposal_limit,
            dino_shortest_edge=args.dino_shortest_edge,
            processed_ids_out=newly_processed,
            progress_callback=_checkpoint,
            checkpoint_interval=15,
        )
        coco["info"]["annotation_stage"] = "unverified_proposals"
        coco["info"]["annotated_image_ids"] = sorted(prior_processed | newly_processed)

    validate_coco(coco)
    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    annotations_path.write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")

    if report is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
