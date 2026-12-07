"""Stage 1 baseline tests for dataset.py OpenCV geometry transforms and COCO loading."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import dataset as ds


def test_coco_xywh_to_xyxy():
    boxes = np.array([[10.0, 20.0, 30.0, 40.0], [0.0, 5.0, 100.0, 50.0]], dtype=np.float32)
    xyxy = ds.coco_xywh_to_xyxy(boxes)
    np.testing.assert_allclose(xyxy, [[10.0, 20.0, 40.0, 60.0], [0.0, 5.0, 100.0, 55.0]])


def test_clip_boxes_clips_and_filters_degenerate_with_aligned_mask():
    boxes = np.array(
        [
            [-10.0, 5.0, 50.0, 80.0],   # clipped to [0, 5, 50, 80] -> kept
            [110.0, 10.0, 120.0, 50.0], # entirely past width=100 -> dropped
            [20.0, 40.0, 20.0, 60.0],   # zero width -> dropped
        ],
        dtype=np.float32,
    )
    clipped, keep = ds.clip_boxes(boxes, width=100, height=100, return_mask=True)
    assert keep.tolist() == [True, False, False]
    np.testing.assert_allclose(clipped, [[0.0, 5.0, 50.0, 80.0]])


def test_resize_image_and_boxes_scales_accurately():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    boxes = np.array([[40.0, 20.0, 200.0, 100.0]], dtype=np.float32)
    resized, scaled, keep = ds.resize_image_and_boxes(image, boxes, (200, 400))
    assert resized.shape == (400, 200, 3)
    assert keep.tolist() == [True]
    np.testing.assert_allclose(scaled, [[20.0, 40.0, 100.0, 200.0]])


def test_affine_image_and_boxes_handles_empty_and_out_of_frame_boxes():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    empty = np.zeros((0, 4), dtype=np.float32)
    out_img, out_boxes, out_keep = ds.affine_image_and_boxes(image, empty)
    assert out_img.shape == (128, 128, 3)
    assert out_boxes.shape == (0, 4)
    assert out_keep.shape == (0,)

    random.seed(7)
    boxes = np.array([[20.0, 20.0, 80.0, 80.0]], dtype=np.float32)
    out_img2, out_boxes2, out_keep2 = ds.affine_image_and_boxes(image, boxes)
    assert out_img2.shape == (128, 128, 3)
    assert out_keep2.tolist() == [True]
    assert out_boxes2.shape == (1, 4)
    assert np.all(out_boxes2[:, 2] > out_boxes2[:, 0])
    assert np.all(out_boxes2[:, 3] > out_boxes2[:, 1])


def test_coco_dataset_supports_positive_and_negative_samples_and_flip(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.fromarray(np.full((200, 400, 3), 100, dtype=np.uint8)).save(img_dir / "pos.png")
    Image.fromarray(np.full((200, 400, 3), 50, dtype=np.uint8)).save(img_dir / "neg.png")

    coco = {
        "categories": [{"id": 1, "name": "industrial_robotic_arm"}],
        "images": [
            {"id": 1, "file_name": "pos.png", "width": 400, "height": 200},
            {"id": 2, "file_name": "neg.png", "width": 400, "height": 200},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [40.0, 20.0, 100.0, 80.0], "area": 8000.0, "iscrowd": 0},
        ],
    }
    ann_path = tmp_path / "instances.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")

    dataset = ds.CocoDetectionDataset(ann_path, img_dir, image_size=(256, 256), augment=False)
    pos_img, pos_tgt = dataset[0]
    neg_img, neg_tgt = dataset[1]

    assert pos_img.shape == (3, 256, 256)
    assert pos_img.dtype == torch.float32
    assert pos_tgt["boxes"].shape == (1, 4)
    assert pos_tgt["labels"].tolist() == [1]

    assert neg_img.shape == (3, 256, 256)
    assert neg_tgt["boxes"].shape == (0, 4)
    assert neg_tgt["labels"].shape == (0,)

    # Forced horizontal flip without affine transform verifies exact x-mirroring.
    flip_dataset = ds.CocoDetectionDataset(
        ann_path,
        img_dir,
        image_size=(400, 200),
        augment=True,
        horizontal_flip_probability=1.0,
        affine_probability=0.0,
    )
    _, flipped_tgt = flip_dataset[0]
    # Original x=[40, 140] in width=400 -> flipped x=[260, 360].
    np.testing.assert_allclose(flipped_tgt["boxes"].numpy(), [[260.0, 20.0, 360.0, 100.0]])

    loader, _ = ds.build_dataloader(ann_path, img_dir, batch_size=2, image_size=(256, 256), shuffle=False)
    batch_imgs, batch_tgts = next(iter(loader))
    assert batch_imgs.shape == (2, 3, 256, 256)
    assert len(batch_tgts) == 2


def test_dataset_clips_minor_boundary_tolerance_instead_of_dropping(tmp_path: Path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.fromarray(np.full((200, 400, 3), 100, dtype=np.uint8)).save(img_dir / "edge.png")

    coco = {
        "categories": [{"id": 1, "name": "industrial_robotic_arm"}],
        "images": [{"id": 1, "file_name": "edge.png", "width": 400, "height": 200}],
        "annotations": [
            # Passes clean_coco_dataset.validate_bbox (+1e-3 tolerance) and validate_coco; clips to x2=400.0.
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [300.0, 50.0, 100.0005, 100.0], "area": 10000.05, "iscrowd": 0},
            # Box entirely outside after clipping (x1=400.2 -> clipped to [400, 400], zero width -> dropped).
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [400.2, 50.0, 0.5, 50.0], "area": 25.0, "iscrowd": 0},
        ],
    }
    ann_path = tmp_path / "instances.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")

    dataset = ds.CocoDetectionDataset(ann_path, img_dir, image_size=(400, 200), augment=False)
    _, target = dataset[0]
    assert target["boxes"].shape == (1, 4)
    assert target["labels"].tolist() == [1]
    assert target["image_id"].tolist() == [1]
    assert target["orig_size"].tolist() == [200, 400]
    assert target["size"].tolist() == [200, 400]
    np.testing.assert_allclose(target["boxes"].numpy(), [[300.0, 50.0, 400.0, 150.0]])
