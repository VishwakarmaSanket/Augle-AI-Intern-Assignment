"""Stage 3A offline tests for audit_dataset.py and clean_coco_dataset.py."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import audit_dataset as ad
import clean_coco_dataset as cc


def _sample_coco() -> dict:
    return {
        "info": {"description": "test", "version": "2.0", "year": 2026, "annotation_stage": "unverified_proposals"},
        "licenses": [],
        "categories": [{"id": 1, "name": "industrial_robotic_arm", "supercategory": "industrial_equipment"}],
        "images": [
            {"id": 10, "file_name": "a.jpg", "width": 1200, "height": 900},
            {"id": 20, "file_name": "b.jpg", "width": 1200, "height": 900},
            {"id": 30, "file_name": "c.jpg", "width": 1200, "height": 900},
            {"id": 40, "file_name": "d.jpg", "width": 1200, "height": 900},
            {"id": 50, "file_name": "e.jpg", "width": 1200, "height": 900},
        ],
        "annotations": [
            {"id": 101, "image_id": 10, "category_id": 1, "bbox": [10.0, 20.0, 100.0, 150.0], "area": 15000.0, "iscrowd": 0, "score": 0.89},
            {"id": 102, "image_id": 20, "category_id": 1, "bbox": [5.0, 5.0, 50.0, 50.0], "area": 2500.0, "iscrowd": 0, "score": 0.41},
            {"id": 103, "image_id": 30, "category_id": 1, "bbox": [10.0, 10.0, 40.0, 40.0], "area": 1600.0, "iscrowd": 0, "score": 0.52},
            {"id": 104, "image_id": 40, "category_id": 1, "bbox": [10.0, 10.0, 40.0, 40.0], "area": 1600.0, "iscrowd": 0, "score": 0.44},
            {"id": 105, "image_id": 50, "category_id": 1, "bbox": [15.0, 15.0, 60.0, 60.0], "area": 3600.0, "iscrowd": 0, "score": 0.36},
        ],
    }


def _create_images_and_sources(tmp_path: Path, coco: dict, license_overrides: dict[str, str] | None = None) -> tuple[Path, Path]:
    img_dir = tmp_path / "fresh_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for idx, im in enumerate(coco["images"]):
        fname = im["file_name"]
        arr = np.full((im["height"], im["width"], 3), 20 + idx * 35, dtype=np.uint8)
        arr[100:300, 100:300, 0] = 200
        img_path = img_dir / fname
        Image.fromarray(arr).save(img_path, format="JPEG", quality=92)
        sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        lic = (license_overrides or {}).get(fname, "CC BY-SA 4.0")
        sources.append({
            "file_name": fname,
            "sha256": sha,
            "source_platform": "wikimedia_commons",
            "source_url": f"https://commons.wikimedia.org/wiki/File:{fname}",
            "downloaded_url": f"https://upload.wikimedia.org/{fname}",
            "original_url": f"https://upload.wikimedia.org/{fname}",
            "mime_type": "image/jpeg",
            "file_size_bytes": img_path.stat().st_size,
            "fallback_status": "original",
            "width": im["width"],
            "height": im["height"],
            "creator": "Test Author",
            "license_name": lic,
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0",
            "attribution_required": True,
            "attribution_text": f"Test Author / Wikimedia Commons / {lic}",
            "retrieval_date": "2026-12-07T00:00:00Z",
            "source_group_id": f"wikimedia:file:{fname}",
            "download_status": "downloaded",
        })
    sources_path = tmp_path / "fresh_sources.json"
    sources_path.write_text(json.dumps(sources, indent=2), encoding="utf-8")
    return img_dir, sources_path


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["image_id", "file_name", "proposed_status", "object_present", "box_review", "reason", "human_verified"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_load_review_rejects_unverified_and_inconsistent_rows(tmp_path: Path):
    csv_path = tmp_path / "review.csv"
    _write_csv(
        csv_path,
        [{"image_id": 1, "file_name": "a.jpg", "proposed_status": "KEEP", "object_present": "YES", "box_review": "OK", "reason": "", "human_verified": "NO"}],
    )
    with pytest.raises(ValueError, match="not human-verified"):
        cc.load_review(csv_path)

    _write_csv(
        csv_path,
        [{"image_id": 1, "file_name": "a.jpg", "proposed_status": "KEEP_REVIEW", "object_present": "YES", "box_review": "REVIEW", "reason": "", "human_verified": "YES"}],
    )
    with pytest.raises(ValueError, match="invalid proposed_status"):
        cc.load_review(csv_path)

    _write_csv(
        csv_path,
        [{"image_id": 1, "file_name": "a.jpg", "proposed_status": "KEEP", "object_present": "NO", "box_review": "OK", "reason": "", "human_verified": "YES"}],
    )
    with pytest.raises(ValueError, match="Inconsistent review"):
        cc.load_review(csv_path)


def test_audit_dataset_generates_full_res_previews_and_compatible_safe_csv(tmp_path: Path):
    coco = _sample_coco()
    img_dir, _ = _create_images_and_sources(tmp_path, coco)
    ann_path = tmp_path / "fresh_instances.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    out_dir = tmp_path / "audit_fresh"

    summary = ad.generate_review_package(ann_path, img_dir, out_dir, per_sheet=3, columns=3)
    assert summary["full_res_previews_rendered"] == 5
    assert (out_dir / "contact_sheets" / "contact_sheet_001.jpg").is_file()

    preview = cv2.imread(str(out_dir / "full_res_previews" / "a.jpg"))
    assert preview is not None and preview.shape == (900, 1200, 3)

    review_csv = out_dir / "review.csv"
    with review_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert all(r["proposed_status"] == "UNCERTAIN" for r in rows)
    assert all(r["human_verified"] == "NO" for r in rows)
    assert "#101:[10.0,20.0,100.0,150.0]@0.89" in rows[0]["annotation_boxes_summary"]

    # Cleaner fails loudly until human_verified=YES; once verified, CSV schema works directly.
    with pytest.raises(ValueError, match="not human-verified"):
        cc.load_review(review_csv)

    for row in rows:
        row["human_verified"] = "YES"
    with review_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    decisions = cc.load_review(review_csv)
    assert len(decisions) == 5


def test_box_correction_add_remove_and_coco_export(tmp_path: Path):
    coco = _sample_coco()
    # Image 10 has ann 101; remove 101 and add two corrected boxes.
    entries = ad.apply_box_edits(
        coco,
        image_id=10,
        remove_ann_ids=[101],
        add_boxes=[[50.0, 60.0, 200.0, 300.0], [400.0, 100.0, 150.0, 250.0]],
        category_id=1,
    )
    assert len(entries) == 2
    assert entries[0]["bbox"] == [50.0, 60.0, 200.0, 300.0]

    corrected_path = tmp_path / "corrected_boxes.json"
    ad.save_corrected_boxes(corrected_path, 10, entries)
    loaded = json.loads(corrected_path.read_text(encoding="utf-8"))
    assert "10" in loaded and len(loaded["10"]) == 2

    edited_coco = dict(coco)
    edited_path = tmp_path / "edited_coco.json"
    edited_path.write_text(json.dumps(edited_coco), encoding="utf-8")
    exported = ad.export_corrected_boxes_from_coco(edited_path, [20], tmp_path / "from_coco.json")
    assert exported["20"] == [{"category_id": 1, "bbox": [5.0, 5.0, 50.0, 50.0]}]


def test_display_scale_and_inverse_coordinate_mapping():
    scale_land, dw_l, dh_l = ad.compute_display_scale(6000, 4000, max_display_dim=1200)
    assert scale_land == pytest.approx(0.2)
    assert (dw_l, dh_l) == (1200, 800)

    scale_port, dw_p, dh_p = ad.compute_display_scale(2106, 3000, max_display_dim=1200)
    assert (dw_p, dh_p) == (842, 1200)
    assert abs((dw_p / dh_p) - (2106 / 3000)) < 0.002

    scale_small, dw_s, dh_s = ad.compute_display_scale(800, 600, max_display_dim=1200)
    assert (scale_small, dw_s, dh_s) == (1.0, 800, 600)

    orig_box = ad.display_box_to_original([100, 200, 300, 400], 6000, 4000, 1200, 800)
    assert orig_box == [500.0, 1000.0, 1500.0, 2000.0]

    edge_box = ad.display_box_to_original([1100, 700, 100, 100], 6000, 4000, 1200, 800)
    assert edge_box == [5500.0, 3500.0, 500.0, 500.0]


def test_interactive_edit_boxes_scales_display_and_saves_original_coords(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    coco = {
        "categories": [{"id": 1, "name": "industrial_robotic_arm"}],
        "images": [{"id": 8, "file_name": "wide.jpg", "width": 3000, "height": 2000}],
        "annotations": [
            {"id": 12, "image_id": 8, "category_id": 1, "bbox": [100.0, 200.0, 500.0, 600.0], "iscrowd": 0},
        ],
    }
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "audit"
    img_dir.mkdir()
    Image.fromarray(np.full((2000, 3000, 3), 120, dtype=np.uint8)).save(img_dir / "wide.jpg")

    shown_shapes: list[tuple[int, int, int]] = []
    # Delete box index 0, add ROI box on 1200x800 display, then save.
    keys = [ord("0"), ord("a"), ord("s")]

    monkeypatch.setattr(ad.cv2, "imshow", lambda win, img: shown_shapes.append(img.shape))
    monkeypatch.setattr(ad.cv2, "waitKey", lambda delay=0: keys.pop(0))
    monkeypatch.setattr(ad.cv2, "selectROI", lambda win, img, **kw: (200, 100, 300, 400))
    monkeypatch.setattr(ad.cv2, "destroyAllWindows", lambda: None)

    corrected_path = out_dir / "corrected_boxes.json"
    entries = ad.interactive_edit_boxes(
        coco,
        image_root=img_dir,
        output_root=out_dir,
        image_id=8,
        corrected_path=corrected_path,
        max_display_dim=1200,
    )

    assert all(shape == (800, 1200, 3) for shape in shown_shapes)
    # 1200x800 -> 3000x2000 is 2.5x scale factor.
    assert entries == [{"category_id": 1, "bbox": [500.0, 250.0, 750.0, 1000.0]}]
    saved = json.loads(corrected_path.read_text(encoding="utf-8"))
    assert saved["8"] == entries

    preview_img = cv2.imread(str(out_dir / "corrected_previews" / "wide.jpg"))
    assert preview_img is not None and preview_img.shape == (2000, 3000, 3)


def test_clean_dataset_strips_scores_verifies_provenance_and_writes_report(tmp_path: Path):
    coco = _sample_coco()
    img_dir, sources_path = _create_images_and_sources(tmp_path, coco)
    source_path = tmp_path / "fresh_instances.json"
    source_raw = json.dumps(coco, indent=2)
    source_path.write_text(source_raw, encoding="utf-8")

    csv_path = tmp_path / "verified.csv"
    _write_csv(
        csv_path,
        [
            {"image_id": 10, "file_name": "a.jpg", "proposed_status": "KEEP", "object_present": "YES", "box_review": "OK", "reason": "ok", "human_verified": "YES"},
            {"image_id": 20, "file_name": "b.jpg", "proposed_status": "CORRECT_BOX", "object_present": "YES", "box_review": "FIX", "reason": "fix", "human_verified": "YES"},
            {"image_id": 30, "file_name": "c.jpg", "proposed_status": "REMOVE", "object_present": "NO", "box_review": "NA", "reason": "off-domain", "human_verified": "YES"},
            {"image_id": 40, "file_name": "d.jpg", "proposed_status": "UNCERTAIN", "object_present": "UNCERTAIN", "box_review": "REVIEW", "reason": "unclear", "human_verified": "YES"},
            {"image_id": 50, "file_name": "e.jpg", "proposed_status": "NEGATIVE", "object_present": "NO", "box_review": "NA", "reason": "hard negative", "human_verified": "YES"},
        ],
    )
    corrected_path = tmp_path / "corrected_boxes.json"
    corrected_path.write_text(json.dumps({"20": [{"category_id": 1, "bbox": [50.0, 60.0, 200.0, 300.0]}]}), encoding="utf-8")
    out_path = tmp_path / "fresh_instances_cleaned.json"
    report_path = tmp_path / "cleaning_report.json"

    cleaned, report = cc.clean_dataset(
        annotations_path=source_path,
        images_dir=img_dir,
        sources_path=sources_path,
        review_csv_path=csv_path,
        output_path=out_path,
        report_path=report_path,
        corrected_boxes_path=corrected_path,
    )

    assert source_path.read_text(encoding="utf-8") == source_raw
    assert cleaned["info"]["annotation_stage"] == "human_verified_ground_truth"
    assert [im["id"] for im in cleaned["images"]] == [10, 20, 50]
    assert all("score" not in ann for ann in cleaned["annotations"])
    assert cleaned["annotations"][0]["id"] == 101  # KEEP annotation ID preserved
    assert report["accepted_positive_images"] == 2
    assert report["accepted_negative_images"] == 1
    assert report["removed_images"] == 1
    assert report["uncertain_images"] == 1
    assert report["corrected_images"] == 1
    assert report["accepted_annotations"] == 2
    assert report["rejected_annotations"] == 3  # image 20 old + image 30 + image 40
    assert report["dropped_false_positive_proposals"] == 1  # image 50 NEGATIVE
    assert report["provenance_failures"] == 0
    assert report["license_failures"] == 0
    assert report["sha256_mismatches"] == 0
    assert report["validation_errors"] == 0


def test_cleaner_rejects_orphan_invalid_keep_provenance_hash_license_and_dups(tmp_path: Path):
    coco = _sample_coco()
    coco["images"] = coco["images"][:2]
    coco["annotations"] = coco["annotations"][:2]
    img_dir, sources_path = _create_images_and_sources(tmp_path, coco)
    ann_path = tmp_path / "fresh_instances.json"
    csv_path = tmp_path / "verified.csv"
    out_path = tmp_path / "cleaned.json"
    report_path = tmp_path / "report.json"
    _write_csv(
        csv_path,
        [
            {"image_id": 10, "file_name": "a.jpg", "proposed_status": "KEEP", "object_present": "YES", "box_review": "OK", "reason": "", "human_verified": "YES"},
            {"image_id": 20, "file_name": "b.jpg", "proposed_status": "KEEP", "object_present": "YES", "box_review": "OK", "reason": "", "human_verified": "YES"},
        ],
    )

    # 1. Orphan annotation rejection
    orphan_coco = json.loads(json.dumps(coco))
    orphan_coco["annotations"].append({"id": 999, "image_id": 9999, "category_id": 1, "bbox": [1, 1, 10, 10], "iscrowd": 0})
    ann_path.write_text(json.dumps(orphan_coco), encoding="utf-8")
    with pytest.raises(ValueError, match="Orphan annotation"):
        cc.clean_dataset(ann_path, img_dir, sources_path, csv_path, out_path, report_path)

    # 2. Invalid KEEP category_id
    bad_cat = json.loads(json.dumps(coco))
    bad_cat["annotations"][0]["category_id"] = 99
    ann_path.write_text(json.dumps(bad_cat), encoding="utf-8")
    with pytest.raises(ValueError, match="validation_errors=1"):
        cc.clean_dataset(ann_path, img_dir, sources_path, csv_path, out_path, report_path)

    # 3. Disallowed license rejection (isolated subdir so sources_path stays clean)
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    bad_lic_dir, bad_lic_sources = _create_images_and_sources(
        tmp_path / "bad_lic", coco, license_overrides={"a.jpg": "CC BY-NC 4.0"}
    )
    with pytest.raises(ValueError, match="license_failures=1"):
        cc.clean_dataset(ann_path, bad_lic_dir, bad_lic_sources, csv_path, out_path, report_path)
    assert json.loads(report_path.read_text(encoding="utf-8"))["license_failures"] == 1

    # 4. SHA-256 mismatch rejection
    sources_list = json.loads(sources_path.read_text(encoding="utf-8"))
    sources_list[0]["sha256"] = "0" * 64
    tampered_sources = tmp_path / "tampered_sources.json"
    tampered_sources.write_text(json.dumps(sources_list), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256_mismatches=1"):
        cc.clean_dataset(ann_path, img_dir, tampered_sources, csv_path, out_path, report_path)

    # 5. Missing provenance rejection
    missing_prov = tmp_path / "missing_prov.json"
    missing_prov.write_text(json.dumps(sources_list[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance_failures=1"):
        cc.clean_dataset(ann_path, img_dir, missing_prov, csv_path, out_path, report_path)

    # 6. Duplicate SHA-256 rejection across kept images
    dup_bytes = (img_dir / "a.jpg").read_bytes()
    (img_dir / "b.jpg").write_bytes(dup_bytes)
    dup_hash = hashlib.sha256(dup_bytes).hexdigest()
    dup_sources = json.loads(sources_path.read_text(encoding="utf-8"))
    dup_sources[0]["sha256"] = dup_hash
    dup_sources[1]["sha256"] = dup_hash
    dup_sources_path = tmp_path / "dup_sources.json"
    dup_sources_path.write_text(json.dumps(dup_sources), encoding="utf-8")
    with pytest.raises(ValueError, match="validation_errors=1"):
        cc.clean_dataset(ann_path, img_dir, dup_sources_path, csv_path, out_path, report_path)
    assert "Duplicate SHA-256" in json.loads(report_path.read_text(encoding="utf-8"))["failure_details"]["validation_errors"][0]


def test_cleaner_protects_legacy_paths_and_triage_csv(tmp_path: Path):
    with pytest.raises(ValueError, match="unverified triage proposal CSV"):
        cc.load_review(cc.ROOT / "audit_triage_proposal.csv")

    with pytest.raises(ValueError, match="legacy baseline artifact"):
        cc.clean_dataset(
            annotations_path=cc.ROOT / "annotations" / "instances.json",
            images_dir=tmp_path,
            sources_path=tmp_path / "s.json",
            review_csv_path=tmp_path / "r.csv",
            output_path=tmp_path / "out.json",
            report_path=tmp_path / "rep.json",
        )


def test_generate_review_package_preserves_verified_rows(tmp_path: Path):
    coco = _sample_coco()
    img_dir, _ = _create_images_and_sources(tmp_path, coco)
    ann_path = tmp_path / "fresh_instances.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    out_dir = tmp_path / "audit_fresh"

    ad.generate_review_package(ann_path, img_dir, out_dir, per_sheet=3, columns=3)
    csv_path = out_dir / "review.csv"
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig", newline="")))
    rows[0]["proposed_status"] = "KEEP"
    rows[0]["object_present"] = "YES"
    rows[0]["box_review"] = "GOOD"
    rows[0]["reason"] = "Verified manually"
    rows[0]["human_verified"] = "YES"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ad.generate_review_package(ann_path, img_dir, out_dir, per_sheet=3, columns=3)
    updated = list(csv.DictReader(csv_path.open("r", encoding="utf-8-sig", newline="")))
    assert updated[0]["proposed_status"] == "KEEP"
    assert updated[0]["human_verified"] == "YES"
    assert updated[0]["reason"] == "Verified manually"
    assert updated[1]["proposed_status"] == "UNCERTAIN"
    assert updated[1]["human_verified"] == "NO"
