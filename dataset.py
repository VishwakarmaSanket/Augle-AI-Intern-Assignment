"""COCO detection dataset with geometry-safe OpenCV augmentation."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def coco_xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(boxes):
        boxes[:, 2] += boxes[:, 0]
        boxes[:, 3] += boxes[:, 1]
    return boxes


def clip_boxes(boxes: np.ndarray, width: int, height: int,
               return_mask: bool = False):
    """Clip xyxy boxes and optionally return a mask aligned to input rows."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if not len(boxes):
        mask = np.zeros((0,), dtype=bool)
        return (boxes, mask) if return_mask else boxes

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    clipped = boxes[keep]
    return (clipped, keep) if return_mask else clipped


def resize_image_and_boxes(image, boxes, target_size):
    """Resize image and xyxy boxes; return a keep-mask for label alignment."""
    target_width, target_height = target_size
    old_height, old_width = image.shape[:2]
    if old_width <= 0 or old_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    resized = cv2.resize(image, (target_width, target_height))
    scaled = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(scaled):
        scaled[:, [0, 2]] *= target_width / old_width
        scaled[:, [1, 3]] *= target_height / old_height
    clipped, keep = clip_boxes(
        scaled, target_width, target_height, return_mask=True
    )
    return resized, clipped, keep


def affine_image_and_boxes(image, boxes, angle_degrees=6.0,
                           translate_fraction=0.03,
                           scale_range=(0.97, 1.03)):
    """Apply one affine transform to image and all four corners of each box."""
    height, width = image.shape[:2]
    scale = random.uniform(*scale_range)
    angle = random.uniform(-angle_degrees, angle_degrees)
    tx = random.uniform(-translate_fraction, translate_fraction) * width
    ty = random.uniform(-translate_fraction, translate_fraction) * height

    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    transformed_image = cv2.warpAffine(
        image, matrix, (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if not len(boxes):
        return transformed_image, boxes.copy(), np.zeros((0,), dtype=bool)

    corners = np.stack(
        [
            boxes[:, [0, 1]], boxes[:, [2, 1]],
            boxes[:, [0, 3]], boxes[:, [2, 3]],
        ],
        axis=1,
    )
    homogeneous = np.concatenate(
        [corners, np.ones((*corners.shape[:2], 1), dtype=np.float32)],
        axis=2,
    )
    points = homogeneous @ matrix.T
    transformed = np.column_stack(
        [
            points[:, :, 0].min(axis=1),
            points[:, :, 1].min(axis=1),
            points[:, :, 0].max(axis=1),
            points[:, :, 1].max(axis=1),
        ]
    ).astype(np.float32)

    clipped, keep = clip_boxes(
        transformed, width, height, return_mask=True
    )
    return transformed_image, clipped, keep


class CocoDetectionDataset(Dataset):
    """Return normalized full images and COCO-derived detection targets."""

    def __init__(
        self,
        annotation_file: str | Path,
        image_root: str | Path,
        image_size=(512, 512),
        augment=False,
        horizontal_flip_probability=0.5,
        affine_probability=0.35,
    ):
        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root)
        self.image_size = tuple(image_size)  # (width, height)
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError("image_size must be (positive_width, positive_height)")
        self.augment = augment
        self.horizontal_flip_probability = horizontal_flip_probability
        self.affine_probability = affine_probability

        with self.annotation_file.open(encoding="utf-8") as file:
            coco = json.load(file)

        categories = coco.get("categories", [])
        if not categories:
            raise ValueError("COCO file has no categories.")
        self.category_to_label = {
            int(cat["id"]): index + 1
            for index, cat in enumerate(categories)
        }

        self.images = sorted(coco.get("images", []), key=lambda item: item["id"])
        if not self.images:
            raise ValueError("COCO file has no images.")

        self.annotations = {int(image["id"]): [] for image in self.images}
        for annotation in coco.get("annotations", []):
            image_id = int(annotation["image_id"])
            if image_id not in self.annotations:
                raise ValueError(
                    f"Annotation references unknown image_id {image_id}."
                )
            category_id = int(annotation["category_id"])
            if category_id not in self.category_to_label:
                raise ValueError(
                    f"Unknown category_id {category_id} in annotation."
                )
            self.annotations[image_id].append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        image_id = int(info["id"])
        path = self.image_root / info["file_name"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_height, original_width = image.shape[:2]
        annotations = self.annotations[image_id]

        boxes = coco_xywh_to_xyxy(
            np.asarray(
                [annotation["bbox"] for annotation in annotations],
                dtype=np.float32,
            ).reshape(-1, 4)
        )
        labels = np.asarray(
            [
                self.category_to_label[int(annotation["category_id"])]
                for annotation in annotations
            ],
            dtype=np.int64,
        )

        if len(boxes):
            # Tolerate minor floating-point boundary overflow (e.g. +1e-3/+1 px from COCO JSON)
            # and clip to image dimensions before enforcing positive box area.
            boundary_tolerance = 1.0
            valid = (
                np.isfinite(boxes).all(axis=1)
                & (boxes[:, 0] >= -boundary_tolerance)
                & (boxes[:, 1] >= -boundary_tolerance)
                & (boxes[:, 2] <= original_width + boundary_tolerance)
                & (boxes[:, 3] <= original_height + boundary_tolerance)
            )
            boxes, labels = boxes[valid], labels[valid]
            boxes, keep = clip_boxes(
                boxes, original_width, original_height, return_mask=True
            )
            labels = labels[keep]

        if self.augment and random.random() < self.horizontal_flip_probability:
            image = cv2.flip(image, 1)
            if len(boxes):
                x1 = boxes[:, 0].copy()
                x2 = boxes[:, 2].copy()
                boxes[:, 0] = original_width - x2
                boxes[:, 2] = original_width - x1

        if self.augment and random.random() < self.affine_probability:
            image, boxes, keep = affine_image_and_boxes(image, boxes)
            labels = labels[keep]

        image, boxes, keep = resize_image_and_boxes(
            image, boxes, self.image_size
        )
        labels = labels[keep]

        target_width, target_height = self.image_size
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        image_tensor = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        ).float()

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "orig_size": torch.tensor(
                [original_height, original_width], dtype=torch.int64
            ),
            "size": torch.tensor(
                [target_height, target_width], dtype=torch.int64
            ),
        }
        return image_tensor, target


def detection_collate_fn(batch):
    """Stack images while retaining variable-length targets as a list."""
    images, targets = zip(*batch)
    return torch.stack(images, dim=0), list(targets)


def build_dataloader(
    annotation_file,
    image_root,
    batch_size=4,
    image_size=(512, 512),
    augment=False,
    shuffle=True,
    num_workers=0,
):
    dataset = CocoDetectionDataset(
        annotation_file,
        image_root,
        image_size=image_size,
        augment=augment,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )
    return loader, dataset


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_image_groups(
    images: list[dict[str, Any]],
    image_root: str | Path | None = None,
    sources_path: str | Path | None = None,
) -> list[str]:
    """Assign a leak-proof group key to each image using source_group_id and SHA-256."""
    source_by_file: dict[str, dict[str, Any]] = {}
    if sources_path is not None:
        sp = Path(sources_path)
        if sp.is_file():
            records = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(records, list):
                for rec in records:
                    fname = str(rec.get("file_name", ""))
                    if fname:
                        source_by_file[fname] = rec

    img_dir = Path(image_root) if image_root is not None else None
    raw_groups: list[str] = []
    hashes: list[str | None] = []

    for idx, im in enumerate(images):
        fname = str(im.get("file_name", f"idx_{idx}"))
        rec = source_by_file.get(fname, {})
        file_hash: str | None = rec.get("sha256")
        if file_hash is None and img_dir is not None:
            cand = img_dir / fname
            if cand.is_file():
                file_hash = compute_file_sha256(cand)
        hashes.append(file_hash)

        sgroup = rec.get("source_group_id") or im.get("source_group_id")
        if sgroup:
            raw_groups.append(f"src:{sgroup}")
        elif file_hash:
            raw_groups.append(f"sha256:{file_hash}")
        else:
            raw_groups.append(f"file:{fname}")

    # Merge any indices sharing either the same raw source group or identical SHA-256 bytes.
    parent = list(range(len(images)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_raw: dict[str, int] = {}
    seen_hash: dict[str, int] = {}
    for idx in range(len(images)):
        rg = raw_groups[idx]
        if rg in seen_raw:
            union(idx, seen_raw[rg])
        else:
            seen_raw[rg] = idx

        h = hashes[idx]
        if h:
            if h in seen_hash:
                union(idx, seen_hash[h])
            else:
                seen_hash[h] = idx

    return [raw_groups[find(idx)] for idx in range(len(images))]


def group_train_val_test_split(
    images: list[dict[str, Any]],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    image_root: str | Path | None = None,
    sources_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically split images into train/val/test without group or hash leakage."""
    n = len(images)
    if n < 2:
        raise ValueError("At least 2 images are required to split.")
    if val_fraction <= 0 or test_fraction < 0 or (val_fraction + test_fraction) >= 1.0:
        raise ValueError(
            "Require val_fraction > 0, test_fraction >= 0, and val_fraction + test_fraction < 1.0."
        )

    group_keys = build_image_groups(images, image_root=image_root, sources_path=sources_path)
    grouped_indices: dict[str, list[int]] = {}
    for idx, gkey in enumerate(group_keys):
        grouped_indices.setdefault(gkey, []).append(idx)

    unique_groups = list(grouped_indices.keys())
    if len(unique_groups) < 2:
        raise ValueError(
            f"Need at least 2 independent image groups to avoid leakage; found {len(unique_groups)}."
        )

    rng = random.Random(seed)
    rng.shuffle(unique_groups)

    target_test = max(1, round(n * test_fraction)) if (test_fraction > 0 and len(unique_groups) >= 3) else 0
    target_val = max(1, round(n * val_fraction))

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    # Reserve largest/first single group for train so train is never starved on small datasets.
    first_group = unique_groups.pop(0)
    train_idx.extend(grouped_indices[first_group])

    for pos_idx, gkey in enumerate(unique_groups):
        members = grouped_indices[gkey]
        remaining_after = len(unique_groups) - pos_idx - 1
        # Keep at least one remaining group available if val is still empty.
        can_take_test = target_test > 0 and len(test_idx) < target_test and (len(val_idx) > 0 or remaining_after >= 1)
        if can_take_test:
            test_idx.extend(members)
        elif len(val_idx) < target_val:
            val_idx.extend(members)
        else:
            train_idx.extend(members)

    if not val_idx and len(train_idx) >= 2:
        # Ensure non-empty val if all extra groups fell into test.
        raise ValueError("Could not allocate a non-empty validation group.")

    return {
        "train": sorted(train_idx),
        "val": sorted(val_idx),
        "test": sorted(test_idx),
        "group_assignments": group_keys,
        "unique_groups": len(grouped_indices),
    }


def group_train_val_split(
    images: list[dict[str, Any]],
    val_fraction: float = 0.2,
    seed: int = 42,
    image_root: str | Path | None = None,
    sources_path: str | Path | None = None,
) -> tuple[list[int], list[int]]:
    """Deterministically split images into train/val without group or SHA-256 leakage."""
    result = group_train_val_test_split(
        images,
        val_fraction=val_fraction,
        test_fraction=0.0,
        seed=seed,
        image_root=image_root,
        sources_path=sources_path,
    )
    return result["train"], result["val"]


def save_split_manifest(
    images: list[dict[str, Any]],
    split_result: dict[str, Any],
    output_path: str | Path,
    image_root: str | Path | None = None,
    sources_path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist exact train/val/test membership and source groups for reproducibility."""
    group_keys = split_result.get("group_assignments") or build_image_groups(
        images, image_root=image_root, sources_path=sources_path
    )
    membership: dict[int, str] = {}
    for split_name in ("train", "val", "test"):
        for idx in split_result.get(split_name, []):
            membership[idx] = split_name

    records = []
    for idx, im in enumerate(images):
        records.append({
            "index": idx,
            "image_id": int(im["id"]),
            "file_name": str(im["file_name"]),
            "split": membership.get(idx, "unassigned"),
            "group_key": group_keys[idx],
        })

    manifest = {
        "counts": {
            "total": len(images),
            "train": len(split_result.get("train", [])),
            "val": len(split_result.get("val", [])),
            "test": len(split_result.get("test", [])),
            "unique_groups": split_result.get("unique_groups", len(set(group_keys))),
        },
        "splits": {
            "train": [int(images[i]["id"]) for i in split_result.get("train", [])],
            "val": [int(images[i]["id"]) for i in split_result.get("val", [])],
            "test": [int(images[i]["id"]) for i in split_result.get("test", [])],
        },
        "images": records,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
