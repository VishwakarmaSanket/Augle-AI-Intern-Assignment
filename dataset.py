"""COCO detection dataset with geometry-safe OpenCV augmentation."""
from __future__ import annotations

import json
import random
from pathlib import Path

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
            valid = (
                (boxes[:, 2] > boxes[:, 0])
                & (boxes[:, 3] > boxes[:, 1])
                & (boxes[:, 0] >= 0)
                & (boxes[:, 1] >= 0)
                & (boxes[:, 2] <= original_width)
                & (boxes[:, 3] <= original_height)
            )
            boxes, labels = boxes[valid], labels[valid]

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
