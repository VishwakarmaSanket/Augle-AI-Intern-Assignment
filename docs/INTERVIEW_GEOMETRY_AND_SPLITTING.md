# Geometry, Preprocessing & Leakage-Free Splitting Deep Dive

Covers [`dataset.py`](../dataset.py) and its unit tests in [`tests/test_dataset_transforms.py`](../tests/test_dataset_transforms.py) and [`tests/test_splitting.py`](../tests/test_splitting.py).

---

## 1. OpenCV Bounding-Box Geometry Pipeline

### 1) What it does
Loads COCO ground-truth images and annotations, converts boxes across coordinate conventions, applies geometry-consistent OpenCV augmentations (horizontal flip, rotation/translation/scale affine warp, resizing), clips boxes to image boundaries, removes degenerate boxes while keeping class labels aligned, and normalizes tensors for PyTorch.

### 2) Why it exists
A common CV bug is transforming pixels without transforming boxes—or rotating only two corners `[x1, y1]` and `[x2, y2]` of an axis-aligned rectangle (which produces shrunken or inverted boxes under rotation).

### 3) Inputs and exact formats
- **On disk (COCO JSON):** `[x, y, width, height]` in original image pixel coordinates.
- **Internal boundary (`coco_xywh_to_xyxy`):** `[x_min, y_min, x_max, y_max]` float32 array of shape `[N, 4]`.
- **Target image size:** `(512, 512)` `(width, height)`.

### 4) Exact math for every transform

1. **Boundary tolerance & clipping (`clip_boxes`):**
   - Minor floating-point rounding (`±1.0 px`) at image edges is tolerated and clamped to `[0, width] × [0, height]`, rather than silently dropping valid edge boxes.
   - Degenerate boxes (`x2 <= x1` or `y2 <= y1`) are filtered out using a boolean `keep` mask, and the **same mask** slices `labels = labels[keep]` so boxes and labels never go out of sync.

2. **Horizontal flip (`cv2.flip(image, 1)`):**
   - `new_x1 = original_width - old_x2`
   - `new_x2 = original_width - old_x1`
   *(Notice `x1` and `x2` swap because the right edge mirrors to the left edge.)*

3. **Affine transformation (`affine_image_and_boxes`):**
   - Samples `scale ∈ [0.97, 1.03]`, `angle ∈ [-6°, +6°]`, `tx, ty ∈ [-0.03, +0.03] × (width, height)`.
   - Builds `2×3` OpenCV matrix `M = cv2.getRotationMatrix2D((width/2, height/2), angle, scale)` and adds `(tx, ty)` to `M[:, 2]`.
   - Warps image with `cv2.warpAffine(..., flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)`.
   - **Four-corner box math:** Expands each box into its 4 corners `[(x1, y1), (x2, y1), (x1, y2), (x2, y2)]`, converts to homogeneous coordinates `[x, y, 1]`, multiplies by `M.T`, and takes the axis-aligned enclosing bounds `[min_x, min_y, max_x, max_y]`, followed by `clip_boxes(..., return_mask=True)`.

4. **Resizing (`resize_image_and_boxes`) & Normalization:**
   - Calls `cv2.resize(image, (target_width, target_height))` and scales `x` coordinates by `target_width / old_width` and `y` coordinates by `target_height / old_height`.
   - Scales `uint8` RGB to `[0, 1]` float32 and applies ImageNet mean/std normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), transposing `HWC -> CHW`.

### 5) Outputs and exact formats
- `CocoDetectionDataset.__getitem__` returns `(image_tensor, target)`:
  - `image_tensor`: `torch.FloatTensor` of shape `[3, 512, 512]`
  - `target`: dict with `"boxes"` (`[N, 4]` `xyxy` in `512×512` pixels), `"labels"` (`[N]` `int64`), `"image_id"`, `"orig_size"`, `"size"`.
- `detection_collate_fn` stacks images to `[B, 3, H, W]` while keeping variable-length `targets` as a Python `list[dict]` (since images have different numbers of boxes `N`).

### 6) Key decisions & alternatives
- **Why `BORDER_REFLECT_101` instead of black zero-padding (`BORDER_CONSTANT`)?** Zero-padding creates artificial sharp black borders around rotated images, which can bias edge detectors; reflection padding preserves natural texture continuity.
- **Why clamp `±6°` rotation?** Axis-aligned bounding boxes expand area when rotated (the tight AABB around a 45° rotated diagonal arm adds large background corners). Keeping rotation modest (`±6°`) improves invariance without distorting box tightness.

---

## 2. Leakage-Free Group Splitting (`build_image_groups`, `group_train_val_test_split`)

### 1) What it does
Partitions the verified dataset deterministically (`seed=42`, `70/15/15` default) into `train` / `val` / `test` while guaranteeing that images sharing **either** a `source_group_id` (same camera/upload series) **or** identical file bytes (`sha256`) always land in the same split.

### 2) Why it exists
Wikimedia Commons often contains multiple angles or consecutive shots of the exact same robotic arm cell (or duplicate re-uploads under different filenames). A naive random split (`train_test_split`) leaks near-identical scenes into validation/test, artificially inflating AP.

### 3) How the algorithm works (Union-Find / Disjoint Set)
1. For every image, resolves `sha256` (from `fresh_sources.json` or `compute_file_sha256` on disk) and `source_group_id`.
2. Builds disjoint-set (`parent` array with path compression) merging any two image indices that share the same `raw_group` **or** the same `sha256`.
3. Shuffles unique merged groups with `random.Random(seed)`.
4. Reserves the first group for `train` (so tiny datasets never starve `train`), then fills `test` and `val` up to target counts while guaranteeing `val` stays non-empty.
5. `save_split_manifest` writes exact split IDs and group keys to `runs/fresh/splits.json`.

### 4) How correctness is verified
- [`tests/test_dataset_transforms.py`](../tests/test_dataset_transforms.py) verifies `xywh -> xyxy`, clipping + label mask alignment, resize scaling, empty/out-of-frame affine transforms, horizontal flip, and 1 px boundary tolerance.
- [`tests/test_splitting.py`](../tests/test_splitting.py) verifies SHA-256 equivalence across different filenames and zero leakage across `source_group_id` and `sha256`.

### 5) Likely interview questions
- **Q:** *Why do you transform all 4 box corners under an affine matrix instead of just `(x1, y1)` and `(x2, y2)`?*
  - **A:** Under rotation, the top-left and bottom-right corners of the original box no longer determine the minimum and maximum `x`/`y` extents of the rotated rectangle. Transforming all 4 corners and taking `[min_x, min_y, max_x, max_y]` produces the true tight axis-aligned bounding box.
- **Q:** *Why Union-Find instead of simple `groupby(source_group_id)`?*
  - **A:** An image could share a `source_group_id` with image B and share exact `sha256` bytes with image C under a different filename/metadata record. Union-Find computes transitive closure across both equivalence keys cleanly in $O(N \alpha(N))$.
