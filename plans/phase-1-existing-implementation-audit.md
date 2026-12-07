# Phase 1 Existing Implementation Audit — Augle AI Assignment

**Audit Date:** 2026-12-07  
**Repository Inspected:** `e:\Augle.ai\AI engineer\augle_ai_submission` (`main` @ `ca6a54e`)  
**Authoritative Requirements Source:** `docs/Augle_AI_AI_Intern_Assignment.pdf`  
**Decisions & Guidelines Sources:** `AGENTS.md`, `DECISIONS.md`, `README.md`  
**Audit Scope:** Complete read-only audit of Phase 1 (Automated Collection, Zero-Shot Annotation, COCO Structuring, Review/Cleaning, Preprocessing/Augmentation, Splitting, and Tests/Logging/Reproducibility) and its boundaries into Phase 2/3.

> **Authority Labeling Convention (per `AGENTS.md` / `DECISIONS.md`):**
> - **ASSIGNMENT REQUIREMENT**: Explicitly stated in `docs/Augle_AI_AI_Intern_Assignment.pdf`.
> - **PROJECT DECISION**: Recorded in `DECISIONS.md` or `AGENTS.md`.
> - **OBSERVED IMPLEMENTATION**: Directly verified in repository code, data, logs, or read-only command execution.
> - **RECOMMENDATION**: Auditor proposal (not yet accepted or implemented).
> - **UNRESOLVED**: Insufficient evidence or open decision.

---

## 1. Executive Summary

The repository contains a working, end-to-end prototype covering image collection, Grounding DINO Tiny zero-shot pseudo-labeling, visual review package generation, dataset cleaning, a PyTorch `Dataset`/`DataLoader` with geometry-aware OpenCV transformations, a baseline custom CNN detector (`train.py`), and deterministic/experimental auditing utilities (`llm_auditor.py`).

However, inspecting the actual code, dataset files, and runtime artifacts reveals **critical gaps between the PDF requirements, README claims, and the actual state of Phase 1**:

1. **Collection Method Mismatch (ASSIGNMENT REQUIREMENT vs. OBSERVED IMPLEMENTATION):** The assignment PDF explicitly mandates *"Use Playwright to systematically scrape at least 150 high-resolution images."* While `playwright==1.49.1` is pinned in `requirements.txt`, `collect_and_annotate.py` never imports or uses Playwright; it uses `requests` against the Wikimedia Commons MediaWiki API.
2. **Dataset Size & Purity Deficit:** Only **109** image files exist on disk (below the 150-image PDF minimum). Worse, SHA-256 inspection proves **4 exact duplicate pairs** (`105` unique files), **1 pure black/blank image** (`robot_arm_0034.jpg`, std `0.203`), and human review (`audit_reviewed_confirmed.csv`) classifies **55 of 109 (50.5%)** images as `REMOVE` (cougars, rally cars, soccer players, lions, maps, shoes, helicopters) and **16** as `UNCERTAIN`. Only **38 images** (`32 KEEP + 6 CORRECT_BOX`) are confirmed positive robotic-arm samples (34 unique after accounting for the 4 duplicate pairs, all 4 of which are marked `KEEP`).
3. **Broken Provenance Metadata:** `data/sources.json` contains only **4** records (`robot_arm_0001.jpg`–`0004.jpg`), leaving **105 of 109** images without license, artist, or source-URL attribution.
4. **Cleaning Pipeline Disconnection & Default Failure:**
   - Running `clean_coco_dataset.py` with default arguments immediately crashes with `ValueError: Image 1 is not human-verified` because `--review-csv` defaults to `audit_triage_proposal.csv` (`human_verified=NO`, invalid `KEEP_REVIEW` statuses).
   - `audit_dataset.py` exports `audit_output/review.csv` with a `decision` column and no `human_verified` column, making it **schema-incompatible** with `clean_coco_dataset.py`.
   - `clean_coco_dataset.py` requires a compact `--corrected-boxes` JSON mapping for the 6 `CORRECT_BOX` images (`8, 9, 10, 45, 59, 61`), which **does not exist** in the repo; only a full COCO draft (`annotations/instances_bbox_corrected_draft.json`) exists, and no cleaned export (`annotations/instances_cleaned.json`) has ever been generated.
5. **Data-Loss Bug in Collector (`--skip-model`):** Running `collect_and_annotate.py --limit 150 --skip-model` (the exact command documented in `README.md`) initializes `coco["annotations"] = []` and overwrites `annotations/instances.json`, **wiping all existing annotations**.
6. **Train/Validation Data Leakage & Uncleaned Baseline:** `train.py` performs a naive random index split (`seed=42`, 87 train / 22 val) on the uncleaned `annotations/instances.json`. Exact duplicate pair `robot_arm_0002.jpg` (val) and `robot_arm_0020.jpg` (train) leaks across the split, and **12 of the 22 validation images** are `REMOVE` non-target images (cougars, cars, etc.).
7. **Zero Phase 1 Test Coverage:** `tests/test_auditor.py` has only 2 tests for `llm_auditor.py`. There are zero tests for collection, validation, cleaning, `CocoDetectionDataset`, or bounding-box geometry transforms. Moreover, `pytest` is not even installed in `.venv`.

---

## 2. Existing Architecture and Data Flow

### Actual Observed Data Flow

```mermaid
flowchart TD
    WM[Wikimedia Commons MediaWiki API] -->|requests in collect_and_annotate.py| IMG[data/images/robot_arm_0001..0109.jpg]
    WM -->|partial metadata: 4 records only| SRC[data/sources.json]
    IMG -->|IDEA-Research/grounding-dino-tiny| COCO[annotations/instances.json: 109 imgs, 118 boxes]
    COCO --> PREV[preview_annotations.py -> runs/annotation_preview/]
    COCO --> AUD[audit_dataset.py -> audit_output/contact_sheets + review.csv]
    COCO -. manual/proposed triage .-> TRI[audit_triage_proposal.csv: unverified]
    COCO -. manual review .-> CONF[audit_reviewed_confirmed.csv: 109 YES]
    COCO -. manual draft edits .-> DRAFT[annotations/instances_bbox_corrected_draft.json: 123 boxes]
    CONF -. blocked: missing compact corrected_boxes.json .-> CLEAN[clean_coco_dataset.py -> NOT RUN]
    COCO -->|uncleaned! bypasses CLEAN| DS[dataset.py: CocoDetectionDataset]
    DS -->|random index split, leaks 0002/0020| TRAIN[train.py -> runs/best_detector.pt + evaluation.json]
    TRAIN --> VIS[visualize_predictions.py -> runs/diagnostics/]
    COCO --> RAG[llm_auditor.py]
    TRAIN -. metrics path mismatch: runs/detector_metrics.json vs runs/metrics.json .-> RAG
```

### Key Architectural Observations
- **Intended vs. Actual Path:** `README.md` and `DECISIONS.md` envision cleaning (`clean_coco_dataset.py`) sitting between pseudo-labeling (`annotations/instances.json`) and training (`dataset.py` / `train.py`). In practice, `clean_coco_dataset.py` has never produced `annotations/instances_cleaned.json`, and `train.py`, `visualize_predictions.py`, `preview_annotations.py`, and `llm_auditor.py` all default to `annotations/instances.json`.
- **Empty `src/` Directory:** An empty `src/` folder exists at the repository root with no modules inside; all Python scripts live directly in the repository root.

---

## 3. Component-by-Component Implementation Audit

---

### Component 1: Image Collection and Downloading

- **Purpose:** Systematically discover and download at least 150 high-resolution robotic-arm images from the web into local storage (`data/images/`).
- **Relevant Source Files:**
  - `collect_and_annotate.py` (`discover_file_pages` lines 53–109, `load_existing_dataset` lines 112–135, `download_images` lines 138–323, `main` lines 507–610)
  - `requirements.txt` (`playwright==1.49.1`, `requests==2.32.3`, `Pillow==11.0.0`)
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Uses `requests.Session()` against Wikimedia Commons MediaWiki API (`https://commons.wikimedia.org/w/api.php`) with `action=query&list=search&srnamespace=6&srlimit=50`, paginated via `continue` tokens with `time.sleep(1)`.
  - Fetches `imageinfo` (`iiprop=url|size|extmetadata`, `iiurlwidth=1600`) in batches of 50 titles, handles HTTP `429` with exponential backoff (`Retry-After` or `15 * 2**attempt`), filters extensions to `{.jpg, .jpeg, .png, .webp}`, opens raw bytes via `PIL.Image.open(...).convert("RGB")`, rejects images `< 500x300`, saves JPEG (`quality=92, optimize=True`) as `robot_arm_{id:04d}.jpg`, and sleeps `2.5s` between downloads.
  - **Playwright is completely unused** in `collect_and_annotate.py` or any other file in the repo.
- **Input and Input Format:**
  - CLI args: `--query` (str, default `"industrial robotic arm"`), `--limit` (int, default `150`), `--skip-model` (flag), `--annotate-existing` (flag).
  - Existing state: `annotations/instances.json` (`images` list) and `data/sources.json` (list of dicts).
- **Output and Exact Output Format:**
  - Image files: `data/images/robot_arm_0001.jpg` ... `robot_arm_0109.jpg` (RGB JPEG).
  - In-memory `images` list of COCO image dicts: `{"id": int, "file_name": str, "width": int, "height": int}`.
  - Writes `data/sources.json` and `annotations/instances.json`.
- **Dependencies:** `requests==2.32.3`, `Pillow==11.0.0`, Wikimedia Commons API network access.
- **Downstream Consumer:** `annotate_grounding_dino` (in `collect_and_annotate.py`), `audit_dataset.py`, `dataset.py`.
- **Current Status:** **Incomplete & Non-Compliant with PDF Requirement.**
  - Collected 109 images (target: >=150).
  - Does not use Playwright as required by PDF Phase 1 Step 01.
  - High search noise: Wikimedia Commons full-text search for `"industrial robotic arm"` returned ~50.5% off-topic images (cougars, cars, soccer, maps, etc.).
- **Evidence Supporting Status:**
  - `collect_and_annotate.py` lines 28–31, 53–323 contain zero `playwright` imports.
  - Disk inspection of `data/images/` confirms 109 `.jpg` files (`robot_arm_0001.jpg`–`0109.jpg`), all width `1920` px, heights `713`–`2902` px.
  - `audit_reviewed_confirmed.csv` shows 55 `REMOVE`, 16 `UNCERTAIN`, 38 positive (`32 KEEP + 6 CORRECT_BOX`).
- **Known Limitations and Failure Cases:**
  1. **Critical Data-Loss Bug (`--skip-model`):** In `main()` lines 577–591, when running `python collect_and_annotate.py --limit 150 --skip-model` (documented in `README.md` line 143), `load_existing_dataset()` only loads `images`, `coco` is initialized with `"annotations": []` (line 585), and `if args.skip_model:` preserves `coco.get("annotations", [])` (which is `[]`!), overwriting `annotations/instances.json` with zero annotations.
  2. **Placeholder `User-Agent`:** `HEADERS` (line 42) still contains `YOUR_REAL_EMAIL@example.com`, violating Wikimedia User-Agent policy.
  3. **No Image Content Deduplication:** Deduplication only checks `known_source_pages` from `sources.json` (which only has 4 entries). Different Commons file pages or missing `sources.json` records allowed 4 exact duplicate image files (`0001/0012`, `0002/0020`, `0003/0021`, `0004/0024`) to be saved.
  4. **`iiurlwidth` Drift:** Code requests `iiurlwidth=1600`, whereas all 109 existing images on disk are `1920` px wide (`sources.json` URLs show `1920px-`), indicating the stored corpus came from an earlier version of the script.
- **How Correctness Should Be Verified:**
  - Decide whether Playwright is strictly required (`DECISIONS.md` / user clarification) or if MediaWiki API is accepted.
  - Unit test `--skip-model` preservation of existing `annotations` using mocked API/files; verify `>=150` unique, non-duplicate, on-topic images with SHA-256 deduplication.

---

### Component 2: Image Validation and Source Metadata

- **Purpose:** Validate downloaded image integrity, resolution, orientation, and visual validity, and maintain complete provenance/license attribution in `data/sources.json`.
- **Relevant Source Files:**
  - `collect_and_annotate.py` (lines 112–162, 244–299, 311–315)
  - `data/sources.json`
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Validates image decodability via `Image.open(BytesIO(raw.content)).convert("RGB")` and minimum size (`width >= 500 and height >= 300`). Does NOT check pixel variance/blankness, EXIF orientation (`ImageOps.exif_transpose`), or SHA-256 content hashes.
  - Records `file_name`, `source_page`, `image_url`, `license` (`LicenseShortName`), and `artist` (`Artist` raw HTML) in `data/sources.json`.
  - When `download_images` runs, it preserves existing `sources` from `data/sources.json` without reconciling against `annotations/instances.json` or `data/images/`.
- **Input and Input Format:** Raw HTTP image bytes and MediaWiki `imageinfo` JSON dict (`descriptionurl`, `thumburl`/`url`, `extmetadata`).
- **Output and Exact Output Format:** `data/sources.json` — JSON array of objects:
  ```json
  {
    "file_name": "robot_arm_0001.jpg",
    "source_page": "https://commons.wikimedia.org/wiki/File:...",
    "image_url": "https://thumb.wikimedia.org/.../1920px-...",
    "license": "CC BY-SA 4.0",
    "artist": "<a href=\"...\">Oleg Yunakov</a>"
  }
  ```
- **Dependencies:** `Pillow==11.0.0`, MediaWiki `extmetadata`.
- **Downstream Consumer:** Manual license/attribution auditing and `known_source_pages` deduplication in `download_images`.
- **Current Status:** **Severely Incomplete / Broken Provenance.**
  - `data/sources.json` only has **4 records** (`robot_arm_0001.jpg`–`0004.jpg`), leaving **105 images** untracked.
  - Allows completely blank/black images (`robot_arm_0034.jpg`) and exact duplicate files.
- **Evidence Supporting Status:**
  - `data/sources.json` has 30 lines, 4 JSON objects.
  - Read-only image scan of all 109 files found:
    - `robot_arm_0034.jpg`: `1920x1173`, `mean=0.00496`, `std=0.20317` (pure black image).
    - 4 exact SHA-256 duplicate pairs: `[0001, 0012]`, `[0002, 0020]`, `[0003, 0021]`, `[0004, 0024]`.
    - 0 corrupt JPEG headers, 0 EXIF orientation mismatches, 0 images `< 500x300` (all 109 are `1920` px wide, `713`–`2902` px high).
- **Known Limitations and Failure Cases:**
  1. Missing 105 provenance records violates attribution requirements for CC BY-SA Wikimedia images (`AGENTS.md` Safety and secrets).
  2. `artist` field retains raw HTML markup (`<a href="...">...</a>`).
  3. No EXIF orientation normalization (`exif_transpose`) in `collect_and_annotate.py` (though `cv2.imread` in `dataset.py` handles EXIF, causing a potential mismatch if an EXIF-rotated image is ever downloaded, because PIL `image.width`/`image.height` would be pre-rotation).
  4. No blank/corrupt-content check (pixel std/entropy).
- **How Correctness Should Be Verified:**
  - Check `len(sources) == len(images)` with 1:1 filename mapping, unique SHA-256 hashes, `std > threshold`, and EXIF-transposed dimensions matching `cv2.imread` dimensions.

---

### Component 3: Grounding DINO Initialization and Inference

- **Purpose:** Run zero-shot open-vocabulary object detection on collected images to propose robotic-arm bounding boxes without manual pre-labeling.
- **Relevant Source Files:** `collect_and_annotate.py` (`annotate_grounding_dino` lines 326–445).
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Loads `IDEA-Research/grounding-dino-tiny` via Hugging Face `AutoProcessor.from_pretrained(model_id)` and `AutoModelForZeroShotObjectDetection.from_pretrained(model_id)`, sets `model.eval()`.
  - Runs per-image (batch size 1) with text prompt `"industrial robotic arm."`, `torch.no_grad()`, on CPU (no `device` selection or `.to(device)`).
  - Updates `item["width"]` and `item["height"]` in-place from `Image.open(image_path).convert("RGB")`.
- **Input and Input Format:**
  - `images`: list of COCO image dicts (`id`, `file_name`, `width`, `height`) pointing to RGB JPEGs in `data/images/`.
  - Text prompt: hardcoded `"industrial robotic arm."`.
- **Output and Exact Output Format:** Tensor dict from `model(**inputs)` containing `logits` and `pred_boxes`, passed to `processor.post_process_grounded_object_detection(...)`.
- **Dependencies:** `torch==2.5.1`, `transformers==4.46.3`, `accelerate==1.1.1`, `safetensors==0.4.5`, `Pillow==11.0.0`, Hugging Face Hub cache/network (first run).
- **Downstream Consumer:** Bounding-box post-processing & NMS in `annotate_grounding_dino`.
- **Current Status:** **Implemented and Previously Executed (Produces Noisy Pseudo-Labels).**
- **Evidence Supporting Status:**
  - `annotations/instances.json` contains 118 annotations across 109 images with Grounding DINO confidence `score` values (`min=0.3511`, `max=0.9182`).
  - `runs/annotation_preview/` contains 12 rendered images showing `Score: 0.xx` from `instances.json`.
- **Known Limitations and Failure Cases:**
  1. **Prompt Mismatch vs. Intended Scope:** Prompt is strictly `"industrial robotic arm."`, whereas `README.md` and `clean_coco_dataset.py` define scope as industrial arms, cobots, and laboratory robotic arms.
  2. **Severe False Positives on Out-of-Domain / Blank Images:** Grounding DINO produced boxes on 52+ off-topic images (e.g., cougars, rally cars, soccer players, helicopter illustration, map) and produced a **98.6% image-area box** (`score` present, `[6.83, 3.27, 1907.46, 1164.4]`) on completely black image `robot_arm_0034.jpg`.
  3. **CPU-only hardcoded & unpinned model revision:** `from_pretrained("IDEA-Research/grounding-dino-tiny")` has no revision/commit pin and ignores CUDA if available.
  4. **No EXIF transpose** on `Image.open` (safe on current 109 images, latent bug on future images).
  5. **No segmentation masks:** Uses Grounding DINO only (no SAM), so only bounding boxes are produced (allowed by PDF Step 02 *"bounding boxes and/or segmentation masks"*).
- **How Correctness Should Be Verified:**
  - Smoke-test model loading and single-image inference on a known positive image and a blank/negative image; inspect visual overlays (never rely solely on `score`).

---

### Component 4: Bounding-Box Generation and Confidence Filtering

- **Purpose:** Filter Grounding DINO raw proposals by confidence, clip coordinates to image bounds, remove degenerate boxes, suppress duplicate overlapping detections via NMS, and format into COCO `xywh`.
- **Relevant Source Files:** `collect_and_annotate.py` (lines 347–369, 394–435).
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Calls `processor.post_process_grounded_object_detection(outputs, inputs.input_ids, box_threshold=threshold, text_threshold=threshold, target_sizes=[(image.height, image.width)])[0]` with default `threshold=0.35`.
  - Clamps `[x1, y1, x2, y2]` to `[0.0, image.width]` and `[0.0, image.height]`.
  - Discards boxes with `x2 - x1 < 2` or `y2 - y1 < 2` pixels.
  - Runs custom greedy class-agnostic `nms()` with `nms_iou=0.65` (keeps candidates with `IoU < 0.65`).
  - Converts `xyxy` to `[round(x1, 2), round(y1, 2), round(width, 2), round(height, 2)]`, sets `"area": round(width * height, 2)` and `"score": round(score, 6)`.
- **Input and Input Format:** `results["boxes"]` (tensor `[N, 4]` in pixel `xyxy`), `results["scores"]` (tensor `[N]`), `threshold` (float, default `0.35`), `nms_iou` (float, default `0.65`).
- **Output and Exact Output Format:** List of COCO annotation dicts:
  ```json
  {
    "id": 1,
    "image_id": 1,
    "category_id": 1,
    "bbox": [x, y, width, height],
    "area": float,
    "iscrowd": 0,
    "score": float
  }
  ```
- **Dependencies:** `torch==2.5.1`, Python stdlib.
- **Downstream Consumer:** `validate_coco` and `annotations/instances.json`.
- **Current Status:** **Implemented and Executed (Minor Arithmetic & Threshold Issues).**
- **Evidence Supporting Status:**
  - In `annotations/instances.json`: 118 annotations total; `score` range `0.351072` to `0.918221`; 16 annotations `< 0.40`; 5 images have 0 boxes (`[33, 41, 57, 58, 60]`); 9 images have multiple boxes (`8:2, 55:3, 69:3, 82:3, 85:2, 92:3, 99:3, 100:2, 102:2`).
  - 2 boxes on `image_id=82` (which is a `REMOVE` landscape/building image) are `< 0.002` image area (`0.00125`, `0.00122`).
  - 8 boxes exceed `0.85` of image area (including image 34 black image at `0.9862`).
- **Known Limitations and Failure Cases:**
  1. **Rounding Inconsistency in `area`:** `area` is computed from unrounded `width * height` then rounded (`round(width * height, 2)`), whereas `bbox` rounds `width` and `height` separately (`round(width, 2)`). Verified discrepancy `|area - bbox[2]*bbox[3]|` up to **`17.87` px²** in `annotations/instances.json`.
  2. **Non-standard `"score"` field in ground-truth schema:** Retaining Grounding DINO `"score"` in `instances.json` is useful for triage, but standard COCO ground-truth annotations do not carry `"score"` (it is typically reserved for detection results).
  3. **Low `threshold=0.35` + permissive `nms_iou=0.65`:** Admits very noisy low-confidence boxes and near-duplicate overlapping boxes on the same object.
  4. **`transformers` API compatibility risk:** `post_process_grounded_object_detection` signature changed across `transformers` versions (`box_threshold` vs `threshold`); works on pinned `4.46.3` but fragile on upgrade.
- **How Correctness Should Be Verified:**
  - Recompute `area = round(bbox_w * bbox_h, 2)` after rounding `bbox`; unit-test `box_iou` and `nms` on synthetic overlapping boxes.

---

### Component 5: COCO Annotation Generation and Schema Correctness

- **Purpose:** Serialize dataset metadata, images, categories, and bounding-box annotations strictly in COCO JSON format and validate schema compliance before Phase 2.
- **Relevant Source Files:**
  - `collect_and_annotate.py` (`validate_coco` lines 448–478, `print_annotation_quality_report` lines 482–504, `main` lines 557–603)
  - `annotations/instances.json`
  - `annotations/instances_bbox_corrected_draft.json`
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Builds COCO JSON with top-level keys `info`, `licenses` (`[]`), `images`, `annotations`, `categories` (`[{"id": 1, "name": "industrial_robotic_arm", "supercategory": "industrial_equipment"}]`).
  - `validate_coco` checks: unique `image["id"]`, unique `ann["id"]`, `ann["image_id"]` exists in `images`, `w > 0, h > 0, x >= 0, y >= 0`, and `x + w <= img_w + 1` and `y + h <= img_h + 1`.
- **Input and Input Format:** In-memory `coco` dictionary assembled by `main()`.
- **Output and Exact Output Format:** `annotations/instances.json` (2,325 lines, 109 images, 118 annotations, 1 category).
- **Dependencies:** `json` (stdlib).
- **Downstream Consumer:** `audit_dataset.py`, `preview_annotations.py`, `clean_coco_dataset.py`, `dataset.py`, `llm_auditor.py`.
- **Current Status:** **Implemented & Syntactically Valid COCO, with Schema-Validator Gaps.**
- **Evidence Supporting Status:**
  - Direct inspection of `annotations/instances.json` confirms all 5 required COCO top-level keys, 0 duplicate image/annotation IDs, 0 missing image files, 0 image-dimension mismatches vs. disk, 0 negative/zero boxes, and 0 out-of-bounds boxes (`x + w <= W` and `y + h <= H` strictly).
- **Known Limitations and Failure Cases:**
  1. **`validate_coco` is incomplete:** Does NOT validate:
     - Required top-level keys (`info`, `licenses`, `categories`, `images`, `annotations`) or required subkeys (`file_name`, `width`, `height`, `category_id`, `iscrowd`, `area`).
     - `category_id` existence in `coco["categories"]`.
     - Finite float coordinates (`NaN` / `inf`).
     - Positive image `width`/`height` and existence of `file_name` on disk.
     - Consistency between `area` and `bbox[2] * bbox[3]`.
  2. **Tolerance Mismatch (`+1` px vs. `dataset.py` strict `<=`):** `validate_coco` allows `x + w <= W + 1`, whereas `dataset.py` drops any box where `x2 > W` (even by `0.001`). Currently no box in `instances.json` triggers this, but future boxes within `(W, W+1]` would pass `validate_coco` and be silently dropped during training!
  3. **Empty `"licenses": []`:** Image licenses are not linked to COCO `licenses` or `image["license"]` fields.
- **How Correctness Should Be Verified:**
  - Run comprehensive schema validator checking types, finite values, `category_id` foreign keys, file existence, and `pycocotools` compatibility (if added) or strict JSON schema tests.

---

### Component 6: Human Annotation Review and Corrected-Box Handling

- **Purpose:** Provide visual contact sheets for human inspection of pseudo-labels, record per-image keep/fix/remove/uncertain decisions, and capture corrected bounding boxes for mislocalized objects.
- **Relevant Source Files:**
  - `audit_dataset.py` (contact sheets & `review.csv` generator)
  - `preview_annotations.py` (preview overlays for first 12 images)
  - `audit_output/contact_sheets/contact_sheet_001.jpg`..`010.jpg`, `audit_output/review.csv`, `audit_output/audit_summary.json`
  - `audit_triage_proposal.csv`, `audit_reviewed_confirmed.csv`
  - `annotations/instances_bbox_corrected_draft.json`
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** `audit_dataset.py` renders 10 contact sheets (12 images/sheet, 3 columns, green boxes + footer with `ID` and `file_name`) and generates a blank template `audit_output/review.csv` (all 109 rows set to `decision=UNCERTAIN`).
  - Separately (outside `audit_dataset.py` schema), two CSVs exist in the repo root:
    - `audit_triage_proposal.csv`: 109 rows, `human_verified=NO` on all rows (`41 KEEP_REVIEW, 13 UNCERTAIN, 55 REMOVE`).
    - `audit_reviewed_confirmed.csv`: 109 rows, `human_verified=YES` on all rows (`32 KEEP, 6 CORRECT_BOX, 16 UNCERTAIN, 55 REMOVE`).
  - `annotations/instances_bbox_corrected_draft.json` is a full copy of `instances.json` with modified/added boxes for the 6 `CORRECT_BOX` images (`8, 9, 10, 45, 59, 61`), increasing total annotations from 118 to 123, tagged `"source": "manual_bbox_correction_draft"` and `"annotation_note": "Approximate manually drawn box; verify on original full-resolution image before training."`.
- **Input and Input Format:** `annotations/instances.json` + `data/images/*.jpg`.
- **Output and Exact Output Format:**
  - `audit_output/contact_sheets/contact_sheet_001..010.jpg` (`1136x1020x3` for 12-tile sheets).
  - `audit_output/review.csv`: columns `image_id,file_name,image_path,width,height,annotation_count,category_names,decision,object_present,box_review,notes`.
  - `audit_reviewed_confirmed.csv`: columns `image_id,file_name,proposed_status,object_present,box_review,reason,human_verified`.
  - `annotations/instances_bbox_corrected_draft.json`: full COCO JSON with 109 images, 123 annotations.
- **Dependencies:** `opencv-python==4.10.0.84`, `numpy==1.26.4`.
- **Downstream Consumer:** `clean_coco_dataset.py`.
- **Current Status:** **Partially Completed & Internally Disconnected.**
- **Evidence Supporting Status:**
  - Verified all 10 contact sheets, 12 preview images, and 109 rows in all 3 CSVs.
  - Verified the 6 images modified in `instances_bbox_corrected_draft.json` (`8, 9, 10, 45, 59, 61`) exactly match the 6 `CORRECT_BOX` rows in `audit_reviewed_confirmed.csv`, and all corrected boxes are positive and within image bounds.
- **Known Limitations and Failure Cases:**
  1. **Schema Break Between `audit_dataset.py` and `clean_coco_dataset.py`:** `audit_dataset.py` writes `decision` (no `human_verified`), whereas `clean_coco_dataset.py` requires `proposed_status` and `human_verified`.
  2. **Draft Boxes Still Unverified:** `instances_bbox_corrected_draft.json` explicitly warns boxes are *"Approximate manually drawn box; verify on original full-resolution image before training."*
  3. **Missing Compact `--corrected-boxes` JSON:** `clean_coco_dataset.py` expects `{ "<image_id>": [{"category_id": 1, "bbox": [...]}] }`, which does not exist on disk.
  4. **Duplicate Pairs All Marked `KEEP`:** Both halves of all 4 duplicate pairs (`0001/0012`, `0002/0020`, `0003/0021`, `0004/0024`) are marked `KEEP` in `audit_reviewed_confirmed.csv`.
  5. **16 `UNCERTAIN` Images Unresolved:** Still need final `KEEP`/`REMOVE`/`NEGATIVE` adjudication.
  6. **`preview_annotations.py` Side-Effects:** Lacks `if __name__ == "__main__":` guard; runs on import and has hardcoded paths.
- **How Correctness Should Be Verified:**
  - Render full-resolution previews of `instances_bbox_corrected_draft.json` for images `8, 9, 10, 45, 59, 61` for human visual sign-off; align CSV column schemas between `audit_dataset.py` and `clean_coco_dataset.py`.

---

### Component 7: Dataset Cleaning Pipeline

- **Purpose:** Filter and update the raw pseudo-labeled COCO dataset into a separate, verified, training-ready COCO JSON (`annotations/instances_cleaned.json`) using human-verified review decisions and corrected boxes, without mutating source files.
- **Relevant Source Files:** `clean_coco_dataset.py` (lines 1–240).
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Reads source COCO JSON, review CSV, and optional `--corrected-boxes` JSON.
  - Validates that every row has `human_verified` in `{YES, Y, TRUE, 1}`, status in `{KEEP, CORRECT_BOX, REMOVE, NEGATIVE, UNCERTAIN}`, and CSV IDs match source image IDs 1:1.
  - Drops `REMOVE` and `UNCERTAIN` images; retains `NEGATIVE` images with 0 annotations; keeps `KEEP` annotations (rejecting if 0 boxes); replaces `CORRECT_BOX` annotations from `--corrected-boxes`.
  - Validates box finiteness, positive dimensions, and image bounds (`+1e-3` tolerance), re-indexes `annotation["id"]` from `1`, filters unused categories (keeping category if all-negative), and writes cleaned JSON + summary report.
- **Input and Input Format:**
  - `--annotations`: COCO JSON (default `annotations/instances.json`).
  - `--review-csv`: CSV with `image_id, proposed_status, human_verified` (default `audit_triage_proposal.csv`).
  - `--corrected-boxes`: JSON dict `{"<image_id>": [{"category_id": int, "bbox": [x,y,w,h]}]}` (default `None`).
- **Output and Exact Output Format:**
  - `--output`: Cleaned COCO JSON (default `annotations/instances_cleaned.json` — **does not exist yet**).
  - `--report`: Cleaning report JSON (default `audit_output/cleaning_report.json` — **does not exist yet**).
- **Dependencies:** Python stdlib (`argparse`, `csv`, `json`, `collections`, `pathlib`).
- **Downstream Consumer:** Intended for `dataset.py` / `train.py` / `llm_auditor.py`, though none currently default to it.
- **Current Status:** **Implemented in Code, Blocked by Defaults/Missing Input, Never Executed.**
- **Evidence Supporting Status:**
  - Executing `.venv\Scripts\python.exe clean_coco_dataset.py` directly failed with `ValueError: Image 1 is not human-verified. Review every row and set human_verified=YES.`
  - Neither `annotations/instances_cleaned.json` nor `audit_output/cleaning_report.json` exists in the workspace.
- **Known Limitations and Failure Cases:**
  1. **Broken Default `--review-csv`:** Defaults to `audit_triage_proposal.csv` (`human_verified=NO`, `KEEP_REVIEW` invalid).
  2. **Blocked on Missing `--corrected-boxes` File:** Passing `--review-csv audit_reviewed_confirmed.csv` will fail at line 156 (`Image 8 marked CORRECT_BOX but no entry exists in --corrected-boxes JSON`) unless a compact mapping is extracted from `instances_bbox_corrected_draft.json` (after visual verification).
  3. **No Duplicate Image Removal/Grouping:** Does not check or deduplicate identical SHA-256 images (`0001/0012`, `0002/0020`, `0003/0021`, `0004/0024`), so all 4 duplicate pairs would remain in `instances_cleaned.json`.
  4. **Does Not Clean `data/sources.json` or Validate Image Files on Disk:** Only checks COCO JSON metadata `width`/`height`.
  5. **Tolerance Mismatch:** Allows `x + w <= width + 1e-3`, whereas `dataset.py` drops boxes with `x2 > width`.
- **How Correctness Should Be Verified:**
  - Visual verification of the 6 corrected images -> extract compact `corrected_boxes.json` -> run `clean_coco_dataset.py` -> inspect `cleaning_report.json` and run full COCO validation + visual spot-check on `instances_cleaned.json`.

---

### Component 8: PyTorch Dataset Implementation

- **Purpose:** Implement a custom PyTorch `Dataset` and `DataLoader` from scratch that parses COCO JSON, loads images, applies preprocessing/augmentations, and yields normalized image tensors and aligned detection targets.
- **Relevant Source Files:** `dataset.py` (`CocoDetectionDataset` lines 105–232, `detection_collate_fn` lines 235–238, `build_dataloader` lines 241–263).
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Parses COCO JSON (`categories`, `images` sorted by `id`, `annotations` grouped by `image_id`). Validates non-empty `categories`/`images` and foreign-key integrity (`image_id`, `category_id`).
  - `__getitem__`: reads BGR via `cv2.imread`, converts to RGB, converts COCO `[x, y, w, h]` to `[x1, y1, x2, y2]`, maps `category_id` to `1..K`, filters valid boxes, applies optional flip and affine augmentations, resizes to `image_size`, normalizes with ImageNet `mean`/`std`, and returns `(image_tensor, target)`.
  - `detection_collate_fn`: stacks images `[B, 3, H, W]` and keeps `targets` as `list[dict]`.
- **Input and Input Format:**
  - `annotation_file`: path to COCO JSON.
  - `image_root`: path to image directory.
  - `image_size`: `(width, height)` tuple, default `(512, 512)`.
  - `augment`: bool, default `False`.
- **Output and Exact Output Format:**
  - `image_tensor`: `torch.FloatTensor` of shape `[3, H, W]` (`[3, 512, 512]`), ImageNet-normalized (`~[-2.118, 2.640]`).
  - `target`: dict with:
    - `"boxes"`: `torch.FloatTensor` `[N, 4]` in resized pixel `xyxy` (`[0, W] x [0, H]`)
    - `"labels"`: `torch.LongTensor` `[N]` (`1` for `industrial_robotic_arm`)
    - `"image_id"`: `torch.LongTensor` `[1]`
    - `"orig_size"`: `torch.LongTensor` `[2]` (`[orig_h, orig_w]`)
    - `"size"`: `torch.LongTensor` `[2]` (`[target_h, target_w]`)
- **Dependencies:** `torch==2.5.1`, `opencv-python==4.10.0.84`, `numpy==1.26.4`.
- **Downstream Consumer:** `train.py` (uses `CocoDetectionDataset` and `detection_collate_fn`, bypassing `build_dataloader`), `visualize_predictions.py` (uses `CocoDetectionDataset`).
- **Current Status:** **Implemented and Functional at Runtime (with Edge-Case & Splitting Gaps).**
- **Evidence Supporting Status:**
  - Read-only execution of `CocoDetectionDataset` and `build_dataloader` on `annotations/instances.json` succeeded: verified sample 0 (`[3, 512, 512]`, `boxes [1, 4]`, `labels [1]`), sample 32 with 0 boxes (`boxes [0, 4]`, `labels [0]`), and batch collation (`[4, 3, 512, 512]`, `len(targets)==4`).
- **Known Limitations and Failure Cases:**
  1. **Silent Box Dropping at Strict Boundary (`dataset.py` lines 185–193):** Uses strict `boxes[:, 2] <= original_width` and `boxes[:, 3] <= original_height` *before* clipping. Any box validated with `validate_coco` (`+1` px) or `clean_coco_dataset.py` (`+1e-3` px) that slightly touches/exceeds the right/bottom edge is **silently dropped** instead of clipped.
  2. **Category Mapping Order-Dependence (line 132):** `self.category_to_label` assigns labels by list order in JSON rather than sorted `cat["id"]` (benign for 1 category, fragile for multi-class).
  3. **Duplicate JSON Parsing in `train.py`:** `train.py` instantiates `CocoDetectionDataset` 3 times (`base_dataset`, `train_base`, `val_base`).
  4. **Unused `build_dataloader` & No Split Support:** `build_dataloader` provides no train/val split support, forcing `train.py` and `visualize_predictions.py` to duplicate split logic.
  5. **Worker RNG Safety:** Uses Python global `random`; unsafe if `num_workers > 0` is ever enabled without `worker_init_fn`.
- **How Correctness Should Be Verified:**
  - Unit tests for boundary boxes (`x+w == W + 0.001`), empty annotations, invalid `image_id`/`category_id`, collate batching, and tensor ranges.

---

### Component 9: Image Preprocessing and Augmentation

- **Purpose:** Resize variable-resolution images to fixed `512x512` network inputs, normalize pixel distributions, and apply stochastic geometric augmentations during training.
- **Relevant Source Files:** `dataset.py` (lines 37–103, 195–220).
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:**
    1. **Horizontal Flip (`p=0.5`, train only):** `cv2.flip(image, 1)`.
    2. **Random Affine (`p=0.35`, train only):** `cv2.getRotationMatrix2D((width/2, height/2), angle, scale)` with `angle in [-6.0, 6.0]` deg, `scale in [0.97, 1.03]`, `tx, ty in [-0.03, 0.03] * (W, H)`, warped via `cv2.warpAffine(..., flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)`.
    3. **Resize (all splits):** `cv2.resize(image, (512, 512))` (direct stretch to square, not letterbox/aspect-ratio preserving).
    4. **Normalization (all splits):** `float32 / 255.0`, standardized with ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`, transposed to `CHW`.
- **Input and Input Format:** `uint8` RGB NumPy image `[H, W, 3]`, arbitrary resolution (`1920x713` to `1920x2902` in current corpus).
- **Output and Exact Output Format:** `torch.FloatTensor` `[3, 512, 512]`.
- **Dependencies:** `opencv-python==4.10.0.84`, `numpy==1.26.4`, `random`.
- **Downstream Consumer:** `GridDetector` in `train.py` and `visualize_predictions.py`.
- **Current Status:** **Implemented and Executed (with Normalization & Aspect-Ratio Caveats).**
- **Evidence Supporting Status:**
  - Verified on `CocoDetectionDataset` (`augment=True` and `augment=False`) and visible in `runs/diagnostics/validation_*.jpg`.
- **Known Limitations and Failure Cases:**
  1. **Non-Aspect-Preserving Resize:** Portrait images (`1920x2902`, aspect `0.66`) and wide images (`1920x713`, aspect `2.69`) are squashed/stretched into `512x512` (`1:1`), distorting arm geometry up to `~2.7x` horizontally vs. vertically.
  2. **ImageNet Normalization on From-Scratch CNN:** Uses pretrained-ImageNet `mean`/`std` (not harmful, but not derived from dataset statistics and `GridDetector` trains from scratch).
  3. **No `INTER_AREA` for Downscaling:** `cv2.resize` uses default `INTER_LINEAR` when downsampling 1920px images to 512px (`3.75x` reduction), whereas `audit_dataset.py` uses `INTER_AREA`.
  4. **No Mask Support:** PDF Phase 1 Step 04 states *"Ensure bounding boxes and masks adjust correctly under all applied transformations."* No mask transforms exist (consistent with bounding-box-only scope).
- **How Correctness Should Be Verified:**
  - Visual inspection of augmented samples (image + boxes overlaid) across random seeds, checking aspect distortion and `BORDER_REFLECT_101` edge artifacts.

---

### Component 10: Bounding-Box Transformations

- **Purpose:** Keep bounding-box coordinates and class labels mathematically synchronized under every image transformation (coordinate conversion, flip, affine, resize, clipping).
- **Relevant Source Files:** `dataset.py` (`coco_xywh_to_xyxy` lines 14–19, `clip_boxes` lines 22–34, `resize_image_and_boxes` lines 37–52, `affine_image_and_boxes` lines 55–102, flip lines 197–201).
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:**
    - `coco_xywh_to_xyxy`: `[x, y, w, h] -> [x, y, x+w, y+h]`.
    - Horizontal flip: `x1_new = orig_w - x2`, `x2_new = orig_w - x1` (executed before affine and resize, while image still has `orig_w`).
    - Affine transform: constructs all 4 box corners `(x1,y1), (x2,y1), (x1,y2), (x2,y2)` in homogeneous coords `[N, 4, 3]`, multiplies by `matrix.T` (`(2,3)` from `cv2.getRotationMatrix2D` + translation), takes axis-aligned min/max enclosing box, clips to `[0, width] x [0, height]`, returns `keep` boolean mask so `labels = labels[keep]`.
    - Resize: scales `x` by `target_w / old_w`, `y` by `target_h / old_h`, clips, returns `keep` mask, filters `labels = labels[keep]`.
- **Input and Input Format:** NumPy `float32` array `[N, 4]` (`xyxy` or `xywh`), aligned `labels` `int64` `[N]`.
- **Output and Exact Output Format:** Transformed, clipped NumPy `float32` array `[M, 4]` (`M <= N`) in `xyxy` pixel coordinates + boolean mask `[N]`.
- **Dependencies:** `numpy==1.26.4`, `opencv-python==4.10.0.84`.
- **Downstream Consumer:** `CocoDetectionDataset.__getitem__` -> `train.py:encode_targets`.
- **Current Status:** **Implemented and Mathematically Sound for 4-Corner AABB.**
- **Evidence Supporting Status:**
  - Code audit of lines 14–102 and 195–210 confirms exact corner transformation, aligned `labels[keep]`, and empty-box handling (`(0, 4)` verified in read-only test).
- **Known Limitations and Failure Cases:**
  1. **AABB Inflation Under Rotation:** Taking `min/max` of 4 rotated corners expands the bounding box around diagonal objects (standard for axis-aligned detection, mild here since `|angle| <= 6°`).
  2. **Sub-pixel Degenerate Boxes Pass `clip_boxes`:** `clip_boxes` checks `x2 > x1` (e.g., `0.1` px wide box survives `dataset.py`), whereas `train.py:encode_targets` silently ignores boxes `<= 1.0` px (`line 82`).
  3. **No Unit Tests:** Zero automated tests exist in `tests/` verifying flip symmetry, affine inverse/corner correspondence, resize scaling, or `labels` alignment when a box is clipped out of frame.
- **How Correctness Should Be Verified:**
  - Write deterministic unit tests in `pytest`: synthetic corner-pixel image markers transformed alongside boxes, verifying box boundaries match transformed marker pixels, label alignment on out-of-frame translation, and double-flip identity.

---

### Component 11: Dataset Splitting and Leakage Prevention

- **Purpose:** Partition dataset into train and validation subsets without leaking identical or near-duplicate images across splits.
- **Relevant Source Files:**
  - `train.py` (lines 309–325)
  - `visualize_predictions.py` (lines 30–34)
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:** Both `train.py` and `visualize_predictions.py` independently build `indices = list(range(len(dataset)))`, shuffle with `random.Random(args.seed).shuffle(indices)` (`seed=42`), and slice `val_indices = indices[:val_count]` (`round(N * 0.2)`) and `train_indices = indices[val_count:]`.
  - No duplicate detection, perceptual/SHA-256 hashing, or source/session grouping is performed.
- **Input and Input Format:** `len(CocoDetectionDataset)` (109 on `instances.json`), `--val-fraction` (default `0.2`), `--seed` (default `42`).
- **Output and Exact Output Format:** `torch.utils.data.Subset` objects: `train_dataset` (87 images), `val_dataset` (22 images).
- **Dependencies:** Python `random`, `torch.utils.data.Subset`.
- **Downstream Consumer:** `DataLoader` in `train.py`, diagnostic loop in `visualize_predictions.py`.
- **Current Status:** **Implemented but Defective (Confirmed Train/Val Data Leakage).**
- **Evidence Supporting Status:**
  - Reproducing `train.py` split (`seed=42, val_fraction=0.2`) against SHA-256 hashes of `data/images/` proves:
    - **`robot_arm_0002.jpg` (val) and `robot_arm_0020.jpg` (train)** have identical SHA-256 hashes — **active train/validation leakage** in the recorded baseline run.
    - `0001/0012`, `0003/0021`, `0004/0024` happened to both land in `train` (biasing training weights 2x for those images).
    - Furthermore, `data/sources.json` and `audit_triage_proposal.csv` show series/session clusters (e.g., `"KUKA industrial robotic arm performing 'The Beach' by Roy Nachum"` spanning IDs `1–4` and `11–25`), which are split randomly rather than by source group.
    - Of the 22 validation images, 12 are `REMOVE`, 2 are `UNCERTAIN`, 2 are `CORRECT_BOX`, and only **6** are `KEEP`.
- **Known Limitations and Failure Cases:**
  1. **Active duplicate leakage** invalidates validation loss and IoU metrics.
  2. **Duplicated split logic** between `train.py` and `visualize_predictions.py` risks divergence if one script changes.
  3. **No saved split manifest** (`train_ids` / `val_ids` are not persisted to `runs/`).
  4. **Split depends on `len(dataset)` and `id` order:** Adding/removing any image completely reshuffles which images are in val.
- **How Correctness Should Be Verified:**
  - Assert zero SHA-256 overlap and zero source/group-ID overlap between `train` and `val`; persist `split.json` manifest and verify `visualize_predictions.py` loads the exact same split.

---

### Component 12: Tests, Logging, and Reproducibility

- **Purpose:** Ensure software reliability through automated tests, track experiment metrics/visuals via TensorBoard, pin exact dependencies, and guarantee reproducible runs across Windows CPU/GPU environments.
- **Relevant Source Files:**
  - `tests/test_auditor.py`
  - `requirements.txt`, `requirements-dev.txt`
  - `train.py` (lines 294–300, 343–350, 416–477)
  - `runs/detector_metrics.json`, `runs/evaluation.json`, `runs/detector_tensorboard/`, `runs/best_detector.pt`, `runs/diagnostics/`
- **Current Implementation:**
  - **OBSERVED IMPLEMENTATION:**
    - `tests/test_auditor.py`: 2 unit tests (`test_stats`, `test_small_box_tool`) for `llm_auditor.py`.
    - `requirements.txt`: pins 13 exact packages (`playwright==1.49.1`, `torch==2.5.1`, etc.); `requirements-dev.txt` pins `pytest==8.3.4`.
    - `train.py`: sets `random.seed`, `np.random.seed`, `torch.manual_seed`; detects `"cuda"` unless `--cpu`; logs 7 scalars per epoch to TensorBoard (`SummaryWriter`); saves per-epoch metrics to `runs/detector_metrics.json`, best checkpoint to `runs/best_detector.pt`, and final eval to `runs/evaluation.json`.
- **Input and Input Format:** CLI args (`--seed 42`, `--log-dir`, `--metrics`, `--output`), COCO JSON.
- **Output and Exact Output Format:**
  - `runs/detector_metrics.json`: JSON array of 10 epoch dicts (`epoch, train_loss, val_loss, train_objectness_loss, train_box_loss, val_objectness_loss, val_box_loss, lr, train_grid_collisions, val_grid_collisions`).
  - `runs/evaluation.json`: JSON dict (`precision_iou50=0.1818`, `recall_iou50=0.0909`, `true_positives=2`, `false_positives=9`, `false_negatives=20`, `best_val_loss=1.0788`, `train_images=87`, `validation_images=22`, `dataset_images=109`).
  - `runs/detector_tensorboard/events.out.tfevents...`: TensorBoard event file.
  - `runs/diagnostics/validation_01_id_62.jpg` ... `validation_12_id_71.jpg`: 12 visual overlays.
- **Dependencies:** `tensorboard==2.18.0`, `pytest==8.3.4` (missing from `.venv`).
- **Downstream Consumer:** `visualize_predictions.py`, `llm_auditor.py`, human reviewer / evaluator.
- **Current Status:** **Partially Implemented; Test Suite Incomplete & `pytest` Uninstalled in `.venv`.**
- **Evidence Supporting Status:**
  - Running `.\.venv\Scripts\python.exe -m pytest -v` failed: `No module named pytest`.
  - Direct invocation of `test_stats()` and `test_small_box_tool()` via Python passed.
  - `runs/detector_metrics.json`, `runs/evaluation.json`, `runs/best_detector.pt` (`epoch: 5, val_loss: 1.07884`), and `runs/diagnostics/` (12 images) exist and match `README.md` reported numbers.
- **Known Limitations and Failure Cases:**
  1. **Missing Phase 1 & Phase 2 Tests:** Zero tests for `collect_and_annotate.py`, `audit_dataset.py`, `clean_coco_dataset.py`, `dataset.py`, or `train.py`.
  2. **`pytest` Missing from `.venv`:** `requirements-dev.txt` was never installed in `.venv`.
  3. **PDF Experiment Tracking Gap (Phase 2 Step 04):** PDF states *"log augmented sample images at each epoch checkpoint."* `train.py` only logs scalars (`add_scalar`) to TensorBoard, not augmented sample images (`add_image`), and `visualize_predictions.py` runs post-hoc on validation images only.
  4. **Metrics Path Mismatch with `llm_auditor.py`:** `train.py` writes `runs/detector_metrics.json`, while `llm_auditor.py` defaults `--metrics` to `runs/metrics.json`.
  5. **Incomplete Reproducibility Metadata:** `runs/evaluation.json` and `runs/detector_metrics.json` do not record CLI args, `seed`, `annotations` path, git commit, or split IDs; `torch.load` in `train.py` line 463 omits `weights_only=True`.
  6. **PEP-8 / Formatting Violations:** `llm_auditor.py` and `tests/test_auditor.py` contain multiple single-line statements, missing spaces around `=`/`:`, and semicolon-separated statements (PDF Evaluation Criteria explicitly lists *PEP-8 compliance*).
- **How Correctness Should Be Verified:**
  - Install `requirements-dev.txt`, run `python -m pytest`, add unit tests for all Phase 1 components, and verify deterministic repeated runs produce identical split/metrics.

---

## 4. File and Folder Responsibility Map

| Path | Role / Responsibility | Status | Notes |
|---|---|---|---|
| `AGENTS.md` | Project agent rules & authority labels | Active | Defines verification & non-destructive rules |
| `DECISIONS.md` | Engineering decisions & open questions | Active | Records Q-001..Q-013, D-001..D-016 |
| `README.md` | Setup, workflow & baseline summary | Active | Baseline reflects uncleaned 109-image run |
| `docs/Augle_AI_AI_Intern_Assignment.pdf` | Authoritative assignment specification | Reference | 3 phases, deliverables, evaluation rubric |
| `collect_and_annotate.py` | Wikimedia collection + Grounding DINO | Active (Flawed) | No Playwright; `--skip-model` annotation-wipe bug |
| `audit_dataset.py` | Contact sheets + `review.csv` generator | Active (Mismatch) | `review.csv` schema incompatible with cleaner |
| `preview_annotations.py` | Draws first 12 COCO images to `runs/` | Active (Script) | Runs on import (no `main()` guard) |
| `clean_coco_dataset.py` | Filters/updates COCO via verified CSV | Blocked / Unused | Default CSV invalid; lacks compact `corrected_boxes` |
| `dataset.py` | PyTorch `Dataset` + OpenCV geometry | Active | Strict box-drop bug at `> W/H`; no masks; no split |
| `train.py` | Custom CNN `GridDetector` training loop | Active (Phase 2) | Naive split leaks `0002/0020`; no `add_image` TB logs |
| `visualize_predictions.py` | Validation prediction overlays | Active (Phase 2) | Duplicates split logic from `train.py` |
| `llm_auditor.py` | Deterministic COCO checks + RAG/Gemini | Active (Phase 3) | `--metrics` defaults to wrong path `runs/metrics.json` |
| `tests/test_auditor.py` | 2 unit tests for `llm_auditor.py` | Minimal | `pytest` not installed in `.venv`; 0 Phase 1 tests |
| `requirements.txt` | Pinned runtime dependencies | Active | `torch==2.5.1` (`+cpu` in `.venv`); `playwright` unused |
| `requirements-dev.txt` | `pytest==8.3.4` | Uninstalled | Not installed in `.venv` |
| `data/images/` | 109 RGB JPEG images (`0001`–`0109`) | Dirty Corpus | 4 dup pairs, 1 black image, ~50% off-topic |
| `data/sources.json` | Wikimedia source/license metadata | Incomplete | Only 4 records for 109 images |
| `annotations/instances.json` | Initial Grounding DINO COCO JSON | Dirty Baseline | 109 images, 118 boxes (`area` rounding drift) |
| `annotations/instances_bbox_corrected_draft.json` | Draft COCO with 6 edited images | Draft / Unverified | 123 boxes; incompatible with `--corrected-boxes` |
| `audit_output/` | 10 contact sheets, `review.csv`, summary | Generated | `review.csv` still all `UNCERTAIN` |
| `audit_triage_proposal.csv` | Unverified triage (`human_verified=NO`) | Proposal | Breaks `clean_coco_dataset.py` default run |
| `audit_reviewed_confirmed.csv` | Confirmed review (`human_verified=YES`) | Reviewed | 32 KEEP, 6 CORRECT_BOX, 16 UNCERTAIN, 55 REMOVE |
| `runs/` | Untracked baseline checkpoints & logs | Generated | Trained on uncleaned `instances.json` |
| `src/` | Empty directory | Unused | Contains no files |

---

## 5. Dataset and Annotation Quality Findings

Direct Python inspection of `data/images/`, `data/sources.json`, `annotations/instances.json`, `annotations/instances_bbox_corrected_draft.json`, and all 3 CSVs established the following exact metrics:

1. **Corpus Size & Dimensions:**
   - **109** JPEG files on disk (`robot_arm_0001.jpg`–`robot_arm_0109.jpg`), all `1920` px wide (`713`–`2902` px tall), 0 corrupt JPEGs, 0 EXIF orientation mismatches, 0 files `< 500x300`.
2. **Exact Byte-Level Duplicates (4 pairs = 8 files, 105 unique files):**
   - `['robot_arm_0001.jpg', 'robot_arm_0012.jpg']`
   - `['robot_arm_0002.jpg', 'robot_arm_0020.jpg']` *(currently leaked across train/val!)*
   - `['robot_arm_0003.jpg', 'robot_arm_0021.jpg']`
   - `['robot_arm_0004.jpg', 'robot_arm_0024.jpg']`
3. **Blank / Corrupt-Content Image:**
   - `robot_arm_0034.jpg` (`1920x1173`) has pixel `mean = 0.0050`, `std = 0.2032` (essentially solid black), yet `instances.json` has Grounding DINO annotation `id=34` covering **98.62%** of the frame (`[6.83, 3.27, 1907.46, 1164.4]`).
4. **Human-Reviewed Class Composition (`audit_reviewed_confirmed.csv`, 109 rows, all `human_verified=YES`):**
   - `KEEP`: **32** (includes all 8 files of the 4 duplicate pairs -> **28** unique images)
   - `CORRECT_BOX`: **6** (images `8, 9, 10, 45, 59, 61`)
   - `UNCERTAIN`: **16** (images `5, 6, 7, 32, 33, 39, 41, 42, 47, 55, 57, 58, 60, 78, 79, 81`)
   - `REMOVE`: **55** (wildlife/cougars, rally cars, soccer player, lion, helicopter illustration, shoes, map, landscape, black image `34`)
   - `NEGATIVE`: **0** (all 5 zero-box images `33, 41, 57, 58, 60` were marked `UNCERTAIN`)
   - **Effective Usable Positive Images Currently Available:** **38** (`34` unique after deduplication), which is **22.7%** of the 150-image PDF requirement.
5. **Annotation Statistics (`annotations/instances.json`):**
   - **118** annotations across **104** images (`5` images with 0 boxes; `9` images with 2–3 boxes).
   - Grounding DINO `score`: `min=0.3511`, `max=0.9182`, `16` annotations `< 0.40`.
   - `2` suspiciously small boxes (`< 0.002` image area) both on `image_id=82` (`REMOVE` landscape image).
   - `8` huge boxes (`> 0.85` image area), including `image_id=34` (`0.9862`).
   - `area` vs `bbox[2] * bbox[3]` discrepancy up to **`17.87` px²** due to independent rounding.
6. **Draft Corrections (`annotations/instances_bbox_corrected_draft.json`):**
   - **123** annotations across 109 images. Only the 6 `CORRECT_BOX` images (`8, 9, 10, 45, 59, 61`) differ from `instances.json`; all replacement boxes are positive and strictly within image bounds, and `area == w * h` exactly.
   - Still flagged as approximate draft boxes requiring full-resolution visual verification.
7. **Source Provenance (`data/sources.json`):**
   - Only **4** of **109** images have source URLs, license, and artist records.

---

## 6. Technical Errors and Inconsistencies

| ID | Component | Issue Description | Impact | Evidence |
|---|---|---|---|---|
| E-01 | `collect_and_annotate.py` | `--skip-model` without `--annotate-existing` initializes `coco["annotations"] = []` and overwrites `annotations/instances.json`, wiping all existing annotations. | **Data Loss** | `collect_and_annotate.py:577-603` |
| E-02 | `clean_coco_dataset.py` | Default `--review-csv` points to unverified `audit_triage_proposal.csv` (`human_verified=NO`, invalid `KEEP_REVIEW`). | **Runtime Crash** on default CLI | Verified by running script (`ValueError` at line 62) |
| E-03 | `audit_dataset.py` vs `clean_coco_dataset.py` | `review.csv` uses column `decision` and omits `human_verified`; cleaner requires `proposed_status` and `human_verified`. | **Broken Pipeline Integration** | `audit_dataset.py:125-129` vs `clean_coco_dataset.py:52` |
| E-04 | `clean_coco_dataset.py` vs `annotations/` | No compact `--corrected-boxes` JSON exists for `CORRECT_BOX` images (`8, 9, 10, 45, 59, 61`); `instances_bbox_corrected_draft.json` is full COCO format. | **Cleaning Blocked** | `clean_coco_dataset.py:156-162` |
| E-05 | `train.py` | Random index split without SHA-256 or source grouping leaks exact duplicate `0002`/`0020` across val/train, and evaluates on 12 `REMOVE` images. | **Invalid Validation Metrics** | Hash & split reproduction script |
| E-06 | `dataset.py` | Strict `boxes[:, 2] <= original_width` (lines 185–193) silently drops boxes within `(W, W+1]` that pass `validate_coco` (`+1` px) or `clean_coco_dataset.py` (`+1e-3`). | **Silent GT Box Loss** | `dataset.py:185-193` vs `collect_and_annotate.py:474` |
| E-07 | `collect_and_annotate.py` | `area` computed before rounding `width`/`height` for `bbox`, creating up to `17.87` px² mismatch. | **Schema Inconsistency** | `collect_and_annotate.py:429-430`, JSON inspection |
| E-08 | `collect_and_annotate.py` | No SHA-256 content dedup or blank-image variance check; `sources.json` missing 105/109 records; placeholder email in `HEADERS`. | **Duplicates, Blank Image, Attribution Violation** | `data/sources.json`, SHA-256 scan, `robot_arm_0034.jpg` |
| E-09 | `llm_auditor.py` | `--metrics` defaults to `runs/metrics.json` while `train.py` writes `runs/detector_metrics.json`. | **Silent Context Omission** | `llm_auditor.py:95` vs `train.py:493` |
| E-10 | `preview_annotations.py` | Top-level execution without `if __name__ == "__main__":` guard. | **Side-effects on Import** | `preview_annotations.py:10-48` |
| E-11 | `.venv` / `tests/` | `pytest` (`requirements-dev.txt`) not installed in `.venv`; 0 Phase 1 tests exist. | **Unverified Phase 1 Code** | `.venv\Scripts\python.exe -m pytest` failed |

---

## 7. Missing Assignment Requirements

Comparing strictly against `docs/Augle_AI_AI_Intern_Assignment.pdf`:

1. **Phase 1 — 01 Browser Automation (`Playwright` & `>=150` High-Res Images):**
   - **ASSIGNMENT REQUIREMENT:** *"Use Playwright to systematically scrape at least 150 high-resolution images."*
   - **Gap:** Playwright is not used at all (MediaWiki API via `requests` is used instead), and only 109 raw / 105 unique / 38 confirmed positive images exist.
2. **Phase 1 — 03 Dataset Structuring (Validated Schema Before Phase 2):**
   - **ASSIGNMENT REQUIREMENT:** *"Validate schema compliance before proceeding to Phase 2."*
   - **Gap:** Phase 2 (`train.py`) was run on the uncleaned, duplicate-containing, 50.5%-off-topic `annotations/instances.json`, while `validate_coco` omits `category_id`, finite-value, `area`-consistency, and key-completeness checks.
3. **Phase 1 — 04 Preprocessing (Bounding Boxes and Masks):**
   - **ASSIGNMENT REQUIREMENT:** *"Ensure bounding boxes and masks adjust correctly under all applied transformations."*
   - **Gap:** Bounding-box transformations are implemented; segmentation masks are not implemented (allowed if scope is bounding-box-only per Step 02 *"bounding boxes and/or segmentation masks"*, **UNRESOLVED** unless formally recorded in `DECISIONS.md`).
4. **Phase 2 — 04 Experiment Tracking (Epoch Checkpoint Images):** *(Cross-Phase Intersection)*
   - **ASSIGNMENT REQUIREMENT:** *"Track loss/metric curves and log augmented sample images at each epoch checkpoint."*
   - **Gap:** `train.py` logs scalars to TensorBoard, but never logs augmented sample images per epoch checkpoint.
5. **Deliverables & Evaluation Criteria:**
   - **ASSIGNMENT REQUIREMENT:** *"Include at least one end-to-end demo run in the README with logged outputs"* and *"PEP-8 compliance, and full reproducibility."*
   - **Gap:** Cleaned-data end-to-end run has not occurred; `llm_auditor.py` Gemini end-to-end run is unverified; `llm_auditor.py` & `tests/test_auditor.py` violate PEP-8; `.venv` lacks `pytest` and tests cover none of Phase 1.

---

## 8. Risks and Dependencies

- **Playwright vs. MediaWiki API Decision Risk:** Switching to Playwright scraping on commercial sites risks anti-bot/CAPTCHA blocks or license issues, whereas keeping MediaWiki API conflicts with the literal PDF wording *"Use Playwright"*. Needs an explicit user/evaluator decision recorded in `DECISIONS.md` (or a Playwright-based Wikimedia/public-domain browser scraper if Playwright is strictly required).
- **Dataset Size / Class Definition Risk:** After cleaning the current 109 images, only **34 unique confirmed positive** images remain (or up to 50 if all 16 `UNCERTAIN` are resolved positively). Collecting 115+ *new, clean, unique* robotic-arm images is required to reach `>=150` usable images.
- **License / Attribution Compliance Risk:** Without restoring `data/sources.json` for the 105 unattributed images (or re-collecting with full metadata), CC BY-SA attribution obligations cannot be met.
- **CPU Compute & Network Constraints:** `grounding-dino-tiny` and `sentence-transformers` run on CPU in `.venv` (`torch==2.5.1+cpu`) and depend on Hugging Face model downloads/cache; `GEMINI_API_KEY` is required for Phase 3 LLM generation.
- **Library Pin Fragility:** `transformers==4.46.3` is pinned for Grounding DINO `post_process_grounded_object_detection` compatibility; upgrading `transformers` without testing may break `collect_and_annotate.py`.

---

## 9. Prioritized Issues

### P0 — Critical Blockers (Must Fix Before Any Cleaned Export or Phase 2 Retraining)
1. **Resolve Playwright vs. MediaWiki API requirement & reach >=150 clean, unique, attributed images** (currently 34 unique confirmed positives; 105 missing `sources.json` entries; black image `0034`).
2. **Fix `collect_and_annotate.py --skip-model` annotation-wipe bug** and add SHA-256 deduplication + blank-image check + real contact email in `HEADERS`.
3. **Unblock & run dataset cleaning (`clean_coco_dataset.py`):** Visually verify the 6 `CORRECT_BOX` images (`8, 9, 10, 45, 59, 61`), adjudicate the 16 `UNCERTAIN` images, generate compact `corrected_boxes.json`, fix default `--review-csv` / `audit_dataset.py` CSV schema mismatch, deduplicate exact duplicate pairs, and export `annotations/instances_cleaned.json`.
4. **Fix train/val leakage (`train.py` & `visualize_predictions.py`):** Implement group-aware / duplicate-aware splitting with a persisted split manifest (`split.json`).

### P1 — High-Priority Correctness & Verification Gaps
5. **Fix `dataset.py` strict boundary box-drop bug** (clip `[0, orig_w]` / `[0, orig_h]` before filtering degenerate boxes rather than dropping `+1e-3`/`+1` px boundary boxes).
6. **Harden COCO schema validator (`validate_coco`):** Validate top-level keys, `category_id`, finite coordinates, file existence, and post-rounding `area == bbox[2] * bbox[3]`.
7. **Install `requirements-dev.txt` in `.venv` and add Phase 1 unit tests** covering `validate_coco`, `clean_coco_dataset.py`, `dataset.py` transforms (flip, affine, resize, clipping, label alignment), and group-aware splitting.

### P2 — Medium-Priority Quality, Tracking & Style Improvements
8. **Aspect-ratio handling & resize interpolation:** Evaluate letterbox padding vs. direct `512x512` stretch and use `cv2.INTER_AREA` for downscaling in `dataset.py`.
9. **Fix `llm_auditor.py` default `--metrics` path (`runs/detector_metrics.json`)** and PEP-8 formatting in `llm_auditor.py` / `tests/test_auditor.py`.
10. **Add `if __name__ == "__main__":` guard to `preview_annotations.py`**, `weights_only=True` in `train.py:463`, and clarify mask scope in `DECISIONS.md`.

---

## 10. Recommended Implementation Sequence

*(High-level remediation sequence only — awaiting user review before creating an implementation plan or editing any code.)*

1. **Stage A — Decisions & Scope Lock:** Confirm in `DECISIONS.md`: (a) Playwright scraping strategy vs. MediaWiki API, (b) bounding-box-only scope vs. adding SAM segmentation masks, (c) broad robotic-arm class inclusion (`cobots` / `lab arms`) and `NEGATIVE` image policy.
2. **Stage B — Fix Data Collection & Validation Safeguards:** Fix `--skip-model` data-loss bug, add SHA-256 deduplication, blank-image rejection, EXIF transpose, complete `sources.json` provenance logging, and strict COCO schema validation (fixing `area` rounding).
3. **Stage C — Complete Corpus Acquisition & Human Review:** Expand dataset to >=150 unique, high-resolution, attributed robotic-arm images; visually verify the 6 `CORRECT_BOX` drafts and resolve the 16 `UNCERTAIN` images.
4. **Stage D — Harmonize & Execute Cleaning Pipeline:** Align `audit_dataset.py` and `clean_coco_dataset.py` CSV schemas, fix cleaner defaults, create verified `corrected_boxes.json`, and generate + validate `annotations/instances_cleaned.json`.
5. **Stage E — Harden Preprocessing, Splitting & Phase 1 Tests:** Fix `dataset.py` boundary clipping, implement deterministic group-aware train/val splitting, install `pytest` in `.venv`, and pass a full Phase 1 test suite before restarting Phase 2 training.
