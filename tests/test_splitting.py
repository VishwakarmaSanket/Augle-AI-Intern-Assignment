"""Tests for group-aware splitting and leakage prevention contracts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import dataset as ds


def test_sha256_detects_identical_images_across_different_filenames(tmp_path: Path):
    payload = b"synthetic-identical-jpeg-bytes"
    p1 = tmp_path / "robot_arm_0002.jpg"
    p2 = tmp_path / "robot_arm_0020.jpg"
    p3 = tmp_path / "robot_arm_0099.jpg"
    p1.write_bytes(payload)
    p2.write_bytes(payload)
    p3.write_bytes(b"distinct-image-bytes")

    h1 = hashlib.sha256(p1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(p2.read_bytes()).hexdigest()
    h3 = hashlib.sha256(p3.read_bytes()).hexdigest()
    assert h1 == h2
    assert h1 != h3


def test_group_aware_split_helper_exists():
    assert hasattr(ds, "group_train_val_split")
    assert hasattr(ds, "group_train_val_test_split")


def test_group_split_prevents_source_group_and_sha256_leakage(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    dup_bytes = np.full((64, 64, 3), 40, dtype=np.uint8)
    Image.fromarray(dup_bytes).save(img_dir / "dup_a.jpg")
    Image.fromarray(dup_bytes).save(img_dir / "dup_b.jpg")

    images = []
    sources = []
    for i in range(10):
        fname = f"img_{i}.jpg" if i >= 2 else ("dup_a.jpg" if i == 0 else "dup_b.jpg")
        if i >= 2:
            arr = np.full((64, 64, 3), 50 + i * 15, dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / fname)
        sha = ds.compute_file_sha256(img_dir / fname)
        # Put images 2 and 3 in one Wikimedia creator/series group, and keep dup_a/dup_b distinct group IDs to test SHA unioning.
        sgroup = "series_alpha" if i in (2, 3) else f"unique_{i}"
        images.append({"id": i + 1, "file_name": fname, "width": 64, "height": 64})
        sources.append({"file_name": fname, "sha256": sha, "source_group_id": sgroup})

    sources_path = tmp_path / "sources.json"
    sources_path.write_text(json.dumps(sources), encoding="utf-8")

    split = ds.group_train_val_test_split(
        images, val_fraction=0.2, test_fraction=0.2, seed=42, image_root=img_dir, sources_path=sources_path
    )
    train_set, val_set, test_set = set(split["train"]), set(split["val"]), set(split["test"])
    assert train_set and val_set and test_set
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert len(train_set | val_set | test_set) == 10

    # Identical content bytes (indices 0 & 1) must stay in the same split; same group (2 & 3) must stay together.
    for pair in ({0, 1}, {2, 3}):
        in_splits = sum(1 for s in (train_set, val_set, test_set) if not pair.isdisjoint(s))
        assert in_splits == 1

    # Determinism check
    split_again = ds.group_train_val_test_split(
        images, val_fraction=0.2, test_fraction=0.2, seed=42, image_root=img_dir, sources_path=sources_path
    )
    assert split_again["train"] == split["train"]
    assert split_again["val"] == split["val"]
    assert split_again["test"] == split["test"]

    manifest_path = tmp_path / "splits.json"
    manifest = ds.save_split_manifest(images, split, manifest_path, image_root=img_dir, sources_path=sources_path)
    assert manifest_path.is_file()
    assert manifest["counts"]["total"] == 10

