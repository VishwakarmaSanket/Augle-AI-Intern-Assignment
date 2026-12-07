"""Stage 2A unit tests for fresh Playwright collector, provenance, validation, and COCO contracts."""
from __future__ import annotations

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests
from PIL import Image

import collect_and_annotate as ca


def _valid_coco(width: int = 1280, height: int = 1024) -> dict[str, Any]:
    return {
        "info": {"description": "test", "version": "2.0", "year": 2026},
        "licenses": [],
        "categories": [{"id": 1, "name": "industrial_robotic_arm", "supercategory": "industrial_equipment"}],
        "images": [{"id": 1, "file_name": "fresh_robot_arm_0001.jpg", "width": width, "height": height}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100.0, 120.0, 300.0, 400.0],
                "area": 120000.0,
                "iscrowd": 0,
            }
        ],
    }


def _make_jpeg_bytes(width: int = 1200, height: int = 900, textured: bool = True, exif_orientation: int | None = None) -> bytes:
    if textured:
        rng = np.random.default_rng(42)
        arr = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    else:
        arr = np.zeros((height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, content: bytes = b"", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._json_data = json_data
        self.content = content
        self.headers = headers or {}

    def json(self) -> Any:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err


class _FakeSession:
    def __init__(self, routes: dict[str, list[_FakeResponse] | _FakeResponse]):
        self.routes = routes
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 30) -> _FakeResponse:
        self.calls.append((url, params))
        handler = self.routes[url]
        if isinstance(handler, list):
            return handler.pop(0)
        return handler


# --- 1. Contact & Legacy Protection Contracts ---

def test_resolve_contact_fail_fast_and_env_priority(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AUGLE_CONTACT", raising=False)
    with pytest.raises(ValueError, match="User-Agent contact"):
        ca.resolve_contact(None)
    with pytest.raises(ValueError, match="User-Agent contact"):
        ca.resolve_contact("YOUR_REAL_EMAIL@example.com")

    monkeypatch.setenv("AUGLE_CONTACT", "https://github.com/VishwakarmaSanket/augle-ai-ml-engineering-assignment")
    assert "augle-ai-ml-engineering-assignment" in ca.resolve_contact(None)
    assert ca.resolve_contact("custom@org.invalid") == "custom@org.invalid"

    source_text = Path(ca.__file__).read_text(encoding="utf-8")
    assert "playwright" in source_text


def test_legacy_paths_are_protected():
    with pytest.raises(ValueError, match="legacy baseline artifact"):
        ca.assert_not_legacy_path(ca.ROOT / "data" / "images")
    with pytest.raises(ValueError, match="legacy baseline artifact"):
        ca.assert_not_legacy_path(ca.ROOT / "data" / "sources.json")
    with pytest.raises(ValueError, match="legacy baseline artifact"):
        ca.assert_not_legacy_path(ca.ROOT / "annotations" / "instances.json")


# --- 2. COCO Schema Validation & --skip-model Preservation ---

def test_validate_coco_accepts_valid_and_rejects_invalid_fields():
    ca.validate_coco(_valid_coco())

    coco_dup_img = _valid_coco()
    coco_dup_img["images"].append({"id": 1, "file_name": "b.jpg", "width": 1280, "height": 1024})
    with pytest.raises(ValueError, match="Duplicate image IDs"):
        ca.validate_coco(coco_dup_img)

    coco_dup_ann = _valid_coco()
    coco_dup_ann["annotations"].append(dict(coco_dup_ann["annotations"][0]))
    with pytest.raises(ValueError, match="Duplicate annotation IDs"):
        ca.validate_coco(coco_dup_ann)

    coco_missing_img = _valid_coco()
    coco_missing_img["annotations"][0]["image_id"] = 999
    with pytest.raises(ValueError, match="missing image"):
        ca.validate_coco(coco_missing_img)

    coco_unknown_cat = _valid_coco()
    coco_unknown_cat["annotations"][0]["category_id"] = 99
    with pytest.raises(ValueError, match="unknown category_id"):
        ca.validate_coco(coco_unknown_cat)

    coco_nan = _valid_coco()
    coco_nan["annotations"][0]["bbox"] = [float("nan"), 10.0, 50.0, 50.0]
    with pytest.raises(ValueError, match="non-finite"):
        ca.validate_coco(coco_nan)

    coco_bad_area = _valid_coco()
    coco_bad_area["annotations"][0]["area"] = 1.0
    with pytest.raises(ValueError, match="inconsistent with bbox"):
        ca.validate_coco(coco_bad_area)

    coco_missing_iscrowd = _valid_coco()
    del coco_missing_iscrowd["annotations"][0]["iscrowd"]
    with pytest.raises(ValueError, match="missing required 'iscrowd'"):
        ca.validate_coco(coco_missing_iscrowd)

    coco_bool_iscrowd = _valid_coco()
    coco_bool_iscrowd["annotations"][0]["iscrowd"] = True
    with pytest.raises(ValueError, match="invalid iscrowd"):
        ca.validate_coco(coco_bool_iscrowd)


def test_validate_coco_verified_gt_rejects_score_and_unverified_stage():
    coco = _valid_coco()
    with pytest.raises(ValueError, match="annotation_stage"):
        ca.validate_coco(coco, require_verified_gt=True)

    coco["info"]["annotation_stage"] = "human_verified_ground_truth"
    ca.validate_coco(coco, require_verified_gt=True)

    coco["annotations"][0]["score"] = 0.91
    with pytest.raises(ValueError, match="proposal-only 'score'"):
        ca.validate_coco(coco, require_verified_gt=True)


def test_incremental_annotation_preserves_existing_and_explicit_overwrite_replaces(tmp_path: Path):
    img_dir = tmp_path / "fresh_images"
    img_dir.mkdir()
    (img_dir / "img1.jpg").write_bytes(_make_jpeg_bytes(1280, 1024))
    (img_dir / "img2.jpg").write_bytes(_make_jpeg_bytes(1280, 1024))

    images = [
        {"id": 1, "file_name": "img1.jpg", "width": 1280, "height": 1024},
        {"id": 2, "file_name": "img2.jpg", "width": 1280, "height": 1024},
    ]
    existing_anns = [
        {
            "id": 7,
            "image_id": 1,
            "category_id": 1,
            "bbox": [10.0, 20.0, 100.0, 120.0],
            "area": 12000.0,
            "iscrowd": 0,
            "score": 0.88,
        }
    ]
    called_for: list[tuple[int, int]] = []

    def fake_detector(img: Image.Image):
        called_for.append(img.size)
        return ([[50.0, 60.0, 250.0, 360.0]], [0.77])

    merged = ca.annotate_grounding_dino(
        images=images,
        image_dir=img_dir,
        existing_annotations=existing_anns,
        overwrite=False,
        detector_fn=fake_detector,
    )
    assert len(called_for) == 1  # only img2 annotated
    assert len(merged) == 2
    assert merged[0]["id"] == 7 and merged[0]["image_id"] == 1
    assert merged[1]["id"] == 8 and merged[1]["image_id"] == 2
    assert merged[1]["score"] == pytest.approx(0.77, rel=1e-5)

    # Explicit overwrite re-annotates all images starting from id=1.
    called_for.clear()
    overwritten = ca.annotate_grounding_dino(
        images=images,
        image_dir=img_dir,
        existing_annotations=existing_anns,
        overwrite=True,
        detector_fn=fake_detector,
    )
    assert len(called_for) == 2
    assert [a["id"] for a in overwritten] == [1, 2]
    assert [a["image_id"] for a in overwritten] == [1, 2]

    # Proposal batch limit processes only the requested number of pending images and tracks IDs accurately.
    called_for.clear()
    processed_ids: set[int] = set()
    partial = ca.annotate_grounding_dino(
        images=images,
        image_dir=img_dir,
        existing_annotations=[],
        overwrite=False,
        detector_fn=fake_detector,
        max_images=1,
        processed_ids_out=processed_ids,
    )
    assert len(called_for) == 1
    assert processed_ids == {1}
    assert len(partial) == 1


def test_main_refuses_to_overwrite_human_verified_gt_without_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    img_dir = tmp_path / "fresh_images"
    sources_path = tmp_path / "fresh_sources.json"
    ann_path = tmp_path / "fresh_instances.json"
    img_dir.mkdir()
    (img_dir / "img1.jpg").write_bytes(_make_jpeg_bytes(1280, 1024))
    coco = _valid_coco(1280, 1024)
    coco["images"][0]["file_name"] = "img1.jpg"
    coco["info"]["annotation_stage"] = "human_verified_ground_truth"
    coco["annotations"][0].pop("score", None)
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    sources_path.write_text("[]", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_and_annotate.py",
            "--annotate-existing",
            "--image-dir", str(img_dir),
            "--sources", str(sources_path),
            "--annotations", str(ann_path),
        ],
    )
    with pytest.raises(ValueError, match="human_verified_ground_truth"):
        ca.main()


def test_skip_model_preserves_existing_annotations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    img_dir = tmp_path / "fresh_images"
    sources_path = tmp_path / "fresh_sources.json"
    ann_path = tmp_path / "fresh_instances.json"
    report_path = tmp_path / "collection_report.json"
    img_dir.mkdir(parents=True)

    img_bytes = _make_jpeg_bytes(1280, 1024, textured=True)
    img_path = img_dir / "fresh_robot_arm_0001.jpg"
    img_path.write_bytes(img_bytes)

    existing_coco = _valid_coco(1280, 1024)
    ann_path.write_text(json.dumps(existing_coco), encoding="utf-8")
    sources_path.write_text(json.dumps([{
        "file_name": "fresh_robot_arm_0001.jpg",
        "sha256": hashlib.sha256(img_bytes).hexdigest(),
        "source_platform": "wikimedia_commons",
        "source_url": "https://commons.wikimedia.org/wiki/File:Arm1.jpg",
        "downloaded_url": "https://upload.wikimedia.org/Arm1.jpg",
        "original_url": "https://upload.wikimedia.org/Arm1.jpg",
        "mime_type": "image/jpeg",
        "file_size_bytes": len(img_bytes),
        "fallback_status": "original",
        "width": 1280,
        "height": 1024,
        "creator": "Test Creator",
        "license_name": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution_required": True,
        "attribution_text": "Test Creator / Wikimedia Commons / CC BY 4.0",
        "retrieval_date": "2026-12-07T00:00:00Z",
        "source_group_id": "wikimedia:Category:Industrial_robots|Test Creator",
        "download_status": "downloaded",
    }]), encoding="utf-8")

    monkeypatch.setattr(ca, "discover_wikimedia_playwright", lambda **kwargs: [])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_and_annotate.py",
            "--contact", "https://github.com/VishwakarmaSanket/augle-ai-ml-engineering-assignment",
            "--image-dir", str(img_dir),
            "--sources", str(sources_path),
            "--annotations", str(ann_path),
            "--report", str(report_path),
            "--limit", "1",
            "--skip-model",
        ],
    )

    ca.main()
    reloaded = json.loads(ann_path.read_text(encoding="utf-8"))
    assert len(reloaded["annotations"]) == 1
    assert reloaded["annotations"][0]["bbox"] == [100.0, 120.0, 300.0, 400.0]


# --- 3. Playwright Discovery, Pagination & Category Filtering ---

def test_category_filtering_rejects_irrelevant_subcategories():
    assert ca.is_relevant_category("Category:Fanuc_robots") is True
    assert ca.is_relevant_category("Category:ABB_robots") is True
    assert ca.is_relevant_category("Category:Automated_guided_vehicles") is False
    assert ca.is_relevant_category("Category:Teach_pendants") is False
    assert ca.is_relevant_category("Category:Industrial_robots_by_country") is False
    assert ca.is_relevant_category("Category:SMT_placement_machines") is False


def test_playwright_discovery_pagination_scroll_and_subcategories():
    class FakeLocator:
        def __init__(self, page: FakePage, kind: str):
            self.page = page
            self.kind = kind

        @property
        def first(self) -> FakeLocator:
            return self

        def count(self) -> int:
            if self.kind == "next" and self.page.current_url == "https://commons.wikimedia.org/wiki/Category:Industrial_robots" and self.page.cat_page == 1:
                return 1
            if self.kind == "load_more" and "Special:MediaSearch" in self.page.current_url and self.page.search_scrolls == 1:
                return 1
            return 0

        def is_visible(self) -> bool:
            return self.count() > 0

        def click(self) -> None:
            if self.kind == "next":
                self.page.cat_page = 2
            elif self.kind == "load_more":
                self.page.search_scrolls = 2

    class FakePage:
        def __init__(self):
            self.current_url = ""
            self.cat_page = 1
            self.search_scrolls = 0

        def goto(self, url: str, wait_until: str = "domcontentloaded", timeout: int = 30000):
            self.current_url = url
            self.cat_page = 1
            self.search_scrolls = 0
            return type("Resp", (), {"status": 200})()

        def eval_on_selector_all(self, selector: str, expr: str) -> list[str]:
            if "#mw-subcategories" in selector:
                return [
                    "https://commons.wikimedia.org/wiki/Category:Fanuc_robots",
                    "https://commons.wikimedia.org/wiki/Category:Automated_guided_vehicles",
                ]
            if "Category:Industrial_robots" in self.current_url:
                if self.cat_page == 1:
                    return ["https://commons.wikimedia.org/wiki/File:Robot_A.jpg"]
                return ["https://commons.wikimedia.org/wiki/File:Robot_B.jpg"]
            if "Category:Fanuc_robots" in self.current_url:
                return [
                    "https://commons.wikimedia.org/wiki/File:Fanuc_C.jpg",
                    "https://commons.wikimedia.org/wiki/File:Manual.pdf",  # ignored non-raster
                ]
            if "Special:MediaSearch" in self.current_url:
                if self.search_scrolls == 0:
                    return ["https://commons.wikimedia.org/wiki/File:Search_1.png"]
                if self.search_scrolls == 1:
                    return [
                        "https://commons.wikimedia.org/wiki/File:Search_1.png",
                        "https://commons.wikimedia.org/wiki/File:Search_2.webp",
                    ]
                return [
                    "https://commons.wikimedia.org/wiki/File:Search_1.png",
                    "https://commons.wikimedia.org/wiki/File:Search_2.webp",
                    "https://commons.wikimedia.org/wiki/File:Search_3.jpg",
                ]
            return []

        def locator(self, selector: str) -> FakeLocator:
            if "next page" in selector:
                return FakeLocator(self, "next")
            return FakeLocator(self, "load_more")

        def wait_for_load_state(self, state: str) -> None:
            pass

        def wait_for_timeout(self, ms: int) -> None:
            pass

        def evaluate(self, script: str) -> None:
            if "Special:MediaSearch" in self.current_url and self.search_scrolls == 0:
                self.search_scrolls = 1

    class FakeContextManager:
        def __init__(self):
            self.launch_kwargs: dict[str, Any] = {}
            self.page = FakePage()

        def __enter__(self):
            outer = self

            class _P:
                class chromium:
                    @staticmethod
                    def launch(**kwargs):
                        outer.launch_kwargs = kwargs

                        class _Browser:
                            def new_context(self, **ctx_kwargs):
                                class _Ctx:
                                    def new_page(self):
                                        return outer.page

                                return _Ctx()

                            def close(self):
                                pass

                        return _Browser()

            return _P()

        def __exit__(self, exc_type, exc, tb):
            pass

    cm = FakeContextManager()
    discovered = ca.discover_wikimedia_playwright(
        categories=["Category:Industrial_robots"],
        queries=["industrial robot"],
        user_agent="TestUA/1.0 (https://github.com/example/repo)",
        max_cat_pages=3,
        max_scrolls=4,
        traverse_subcategories=True,
        request_delay=0.0,
        playwright_factory=lambda: cm,
    )

    urls = {item["file_page_url"] for item in discovered}
    assert urls == {
        "https://commons.wikimedia.org/wiki/File:Robot_A.jpg",
        "https://commons.wikimedia.org/wiki/File:Robot_B.jpg",
        "https://commons.wikimedia.org/wiki/File:Fanuc_C.jpg",
        "https://commons.wikimedia.org/wiki/File:Search_1.png",
        "https://commons.wikimedia.org/wiki/File:Search_2.webp",
        "https://commons.wikimedia.org/wiki/File:Search_3.jpg",
    }
    assert "--disable-logging" in cm.launch_kwargs["args"]
    assert "CHROME_LOG_FILE" in cm.launch_kwargs["env"]


# --- 4. License Normalization, Metadata Parsing & Size Fallback ---

def test_license_normalization_and_rejection():
    assert ca.normalize_license("CC0")[0] is True
    assert ca.normalize_license("Public domain")[0] is True
    assert ca.normalize_license("CC BY 4.0")[0] is True
    assert ca.normalize_license("CC BY-SA 3.0")[0] is True

    assert ca.normalize_license("CC BY-NC 4.0")[0] is False
    assert ca.normalize_license("CC BY-NC-SA 2.0")[0] is False
    assert ca.normalize_license("Unknown")[0] is False
    assert ca.normalize_license("All rights reserved")[0] is False
    assert ca.normalize_license("")[0] is False


def test_select_download_candidate_original_vs_25mb_fallback():
    limit = 25 * 1024 * 1024
    ok, res = ca.select_download_candidate(
        {"url": "https://img/orig.jpg", "width": 2400, "height": 1800, "size": 5_000_000, "mime": "image/jpeg"},
        max_download_bytes=limit,
    )
    assert ok and res["fallback_status"] == "original" and res["downloaded_url"] == "https://img/orig.jpg"

    # > 25 MB original uses verified high-res thumbnail fallback.
    ok_fb, res_fb = ca.select_download_candidate(
        {
            "url": "https://img/huge.png",
            "width": 6000,
            "height": 4000,
            "size": 30 * 1024 * 1024,
            "mime": "image/png",
            "thumburl": "https://img/1920px-huge.png",
            "thumbwidth": 1920,
            "thumbheight": 1280,
            "thumbmime": "image/png",
        },
        max_download_bytes=limit,
    )
    assert ok_fb and res_fb["fallback_status"] == "thumbnail_fallback"

    # Oversized original with low-res fallback must be rejected, never silently downloaded.
    ok_low, res_low = ca.select_download_candidate(
        {
            "url": "https://img/huge.png",
            "width": 6000,
            "height": 4000,
            "size": 30 * 1024 * 1024,
            "mime": "image/png",
            "thumburl": "https://img/400px-huge.png",
            "thumbwidth": 400,
            "thumbheight": 300,
            "thumbmime": "image/png",
        },
        max_download_bytes=limit,
    )
    assert not ok_low and res_low["reason"] == "rejected_fallback_resolution"


# --- 5. EXIF Correction, uint8 pixel_std & SHA-256 Dedup & Retries ---

def test_exif_transpose_and_uint8_pixel_std():
    # Portrait raw (800x1200) with EXIF orientation 6 becomes landscape (1200x800).
    rotated_bytes = _make_jpeg_bytes(width=800, height=1200, textured=True, exif_orientation=6)
    ok, decoded = ca.validate_and_decode_image_bytes(rotated_bytes, min_long_side=1024, min_short_side=512, min_pixel_std=5.0)
    assert ok and decoded["width"] == 1200 and decoded["height"] == 800
    assert decoded["quality_passed"] is True
    assert decoded["pixel_std"] > 20.0  # uint8 0-255 scale, not normalized 0-1 scale

    # Solid blank image passes resolution decode but fails uint8 pixel_std check.
    blank_bytes = _make_jpeg_bytes(width=1200, height=800, textured=False)
    ok_blank, decoded_blank = ca.validate_and_decode_image_bytes(blank_bytes, min_long_side=1024, min_short_side=512, min_pixel_std=5.0)
    assert ok_blank and decoded_blank["quality_passed"] is False
    assert decoded_blank["reason"] == "rejected_blank_pixel_std"


def test_request_with_retries_handles_429_and_503():
    slept: list[float] = []
    session = _FakeSession({
        "https://example.org/data": [
            _FakeResponse(status_code=429, headers={"Retry-After": "3"}),
            _FakeResponse(status_code=503),
            _FakeResponse(status_code=200, json_data={"ok": True}),
        ]
    })
    resp = ca.request_with_retries(session, "https://example.org/data", sleep_fn=slept.append)
    assert resp.json() == {"ok": True}
    assert slept == [3.0, 10.0]


def test_collect_fresh_images_dedup_counters_and_provenance(tmp_path: Path):
    good_bytes = _make_jpeg_bytes(1280, 960, textured=True)
    blank_bytes = _make_jpeg_bytes(1280, 960, textured=False)
    lowres_bytes = _make_jpeg_bytes(800, 600, textured=True)

    discovered = [
        {"file_page_url": "https://commons.wikimedia.org/wiki/File:Good1.jpg", "title": "File:Good1.jpg", "discovery_source": "wikimedia:Category:ABB_robots"},
        {"file_page_url": "https://commons.wikimedia.org/wiki/File:GoodDup.jpg", "title": "File:GoodDup.jpg", "discovery_source": "wikimedia:Category:ABB_robots"},
        {"file_page_url": "https://commons.wikimedia.org/wiki/File:Blank.jpg", "title": "File:Blank.jpg", "discovery_source": "wikimedia:Category:ABB_robots"},
        {"file_page_url": "https://commons.wikimedia.org/wiki/File:BadLic.jpg", "title": "File:BadLic.jpg", "discovery_source": "wikimedia:Category:ABB_robots"},
        {"file_page_url": "https://commons.wikimedia.org/wiki/File:LowRes.jpg", "title": "File:LowRes.jpg", "discovery_source": "wikimedia:Category:ABB_robots"},
        {"file_page_url": "https://commons.wikimedia.org/wiki/File:FailDL.jpg", "title": "File:FailDL.jpg", "discovery_source": "wikimedia:Category:ABB_robots"},
    ]

    api_payload = {
        "query": {
            "pages": {
                "1": {"title": "File:Good1.jpg", "imageinfo": [{"url": "https://dl/good1.jpg", "descriptionurl": discovered[0]["file_page_url"], "width": 1280, "height": 960, "size": len(good_bytes), "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}, "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0/"}, "Artist": {"value": ""}}}]},
                "2": {"title": "File:GoodDup.jpg", "imageinfo": [{"url": "https://dl/gooddup.jpg", "descriptionurl": discovered[1]["file_page_url"], "width": 1280, "height": 960, "size": len(good_bytes), "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC0"}, "Artist": {"value": "<a href='#'>Alice</a>"}}}]},
                "3": {"title": "File:Blank.jpg", "imageinfo": [{"url": "https://dl/blank.jpg", "descriptionurl": discovered[2]["file_page_url"], "width": 1280, "height": 960, "size": len(blank_bytes), "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}}}]},
                "4": {"title": "File:BadLic.jpg", "imageinfo": [{"url": "https://dl/badlic.jpg", "descriptionurl": discovered[3]["file_page_url"], "width": 1280, "height": 960, "size": 5000, "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC BY-NC 4.0"}}}]},
                "5": {"title": "File:LowRes.jpg", "imageinfo": [{"url": "https://dl/lowres.jpg", "descriptionurl": discovered[4]["file_page_url"], "width": 800, "height": 600, "size": len(lowres_bytes), "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC0"}}}]},
                "6": {"title": "File:FailDL.jpg", "imageinfo": [{"url": "https://dl/faildl.jpg", "descriptionurl": discovered[5]["file_page_url"], "width": 1280, "height": 960, "size": 5000, "mime": "image/jpeg", "extmetadata": {"LicenseShortName": {"value": "CC0"}}}]},
            }
        }
    }

    session = _FakeSession({
        ca.API: _FakeResponse(status_code=200, json_data=api_payload),
        "https://dl/good1.jpg": _FakeResponse(status_code=200, content=good_bytes),
        "https://dl/gooddup.jpg": _FakeResponse(status_code=200, content=good_bytes),
        "https://dl/blank.jpg": _FakeResponse(status_code=200, content=blank_bytes),
        "https://dl/faildl.jpg": [_FakeResponse(status_code=500)] * 4,
    })

    img_dir = tmp_path / "fresh_images"
    sources_path = tmp_path / "fresh_sources.json"
    ann_path = tmp_path / "fresh_instances.json"

    coco, sources, report = ca.collect_fresh_images(
        discovered_items=discovered,
        image_dir=img_dir,
        sources_path=sources_path,
        annotations_path=ann_path,
        user_agent="TestUA/1.0 (https://github.com/example/repo)",
        limit=10,
        request_delay=0.0,
        session=session,
        sleep_fn=lambda _: None,
    )

    c = report["counters"]
    assert c["playwright_discovered_file_pages"] == 6
    # Only Good1, GoodDup, Blank decoded as >= 1024x512; LowRes, BadLic, FailDL did not.
    assert c["downloaded_highres_images"] == 3
    assert c["quality_passed_images"] == 2
    assert c["sha256_unique_images"] == 1
    assert report["rejections"]["rejected_license"] == 1
    assert report["rejections"]["rejected_resolution"] == 1
    assert report["rejections"]["failed_download"] == 1
    assert report["rejections"]["rejected_blank_pixel_std"] == 1
    assert report["rejections"]["rejected_duplicate_sha256"] == 1

    assert len(coco["images"]) == 1
    assert len(sources) == 1
    assert sources[0]["creator"] == "Not specified in source metadata"
    assert sources[0]["sha256"] == hashlib.sha256((img_dir / sources[0]["file_name"]).read_bytes()).hexdigest()
    ca.validate_sources_schema(sources, image_dir=img_dir)


def test_source_group_id_deterministic_and_does_not_lump_unrelated():
    g1 = ca.compute_source_group_id(
        "https://commons.wikimedia.org/wiki/File:Welding_Robot.jpg",
        "File:Welding Robot.jpg",
        "Ptmetindoerasakti",
    )
    g2 = ca.compute_source_group_id(
        "https://commons.wikimedia.org/wiki/File:Welding_Robot_resized.jpg",
        "File:Welding Robot resized.jpg",
        "Ptmetindoerasakti",
    )
    assert g1 == g2

    s1 = ca.compute_source_group_id(
        "https://commons.wikimedia.org/wiki/File:ABB_Schweissroboter_Technisches_Museum_Wien_Februar_2013_File1.JPG",
        "File:ABB Schweissroboter Technisches Museum Wien Februar 2013 File1.JPG",
        "Projekt ANA",
    )
    s2 = ca.compute_source_group_id(
        "https://commons.wikimedia.org/wiki/File:ABB_Schweissroboter_Technisches_Museum_Wien_Februar_2013_File2.JPG",
        "File:ABB Schweissroboter Technisches Museum Wien Februar 2013 File2.JPG",
        "Projekt ANA",
    )
    assert s1 == s2

    # Unrelated images with missing creator must not collapse into one group.
    u1 = ca.compute_source_group_id(
        "https://commons.wikimedia.org/wiki/File:Arm_Alpha.jpg",
        "File:Arm Alpha.jpg",
        "Not specified in source metadata",
    )
    u2 = ca.compute_source_group_id(
        "https://commons.wikimedia.org/wiki/File:Welding_Cell_Beta.jpg",
        "File:Welding Cell Beta.jpg",
        "Not specified in source metadata",
    )
    assert u1 != u2


def test_validate_sources_schema_catches_missing_fields_and_hash_mismatch(tmp_path: Path):
    with pytest.raises(ValueError, match="missing required fields"):
        ca.validate_sources_schema([{"file_name": "a.jpg"}])

    img_dir = tmp_path / "fresh_images"
    img_dir.mkdir()
    rec = {
        "file_name": "missing.jpg",
        "sha256": "a" * 64,
        "source_platform": "wikimedia_commons",
        "source_url": "https://commons.wikimedia.org/wiki/File:X.jpg",
        "downloaded_url": "https://upload.wikimedia.org/X.jpg",
        "original_url": "https://upload.wikimedia.org/X.jpg",
        "mime_type": "image/jpeg",
        "file_size_bytes": 100,
        "fallback_status": "original",
        "width": 1200,
        "height": 900,
        "creator": "Not specified in source metadata",
        "license_name": "CC0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution_required": False,
        "attribution_text": "Wikimedia Commons / CC0",
        "retrieval_date": "2026-12-07T00:00:00Z",
        "source_group_id": "g1",
        "download_status": "downloaded",
    }
    with pytest.raises(ValueError, match="missing image file"):
        ca.validate_sources_schema([rec], image_dir=img_dir)

    (img_dir / "missing.jpg").write_bytes(b"actual-bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ca.validate_sources_schema([rec], image_dir=img_dir)
