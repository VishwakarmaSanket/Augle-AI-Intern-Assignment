# Phase 1 Deep Dive — Scraping, Proposals, Human Audit & COCO Cleaning

Covers [`collect_and_annotate.py`](../collect_and_annotate.py), [`audit_dataset.py`](../audit_dataset.py), and [`clean_coco_dataset.py`](../clean_coco_dataset.py).

---

## 1. Automated Collection & Zero-Shot Annotation (`collect_and_annotate.py`)

### 1) What it does
Collects `150` unique, commercially licensed images of industrial/collaborative/laboratory robotic arms from Wikimedia Commons via Playwright browser automation + MediaWiki `imageinfo` API, validates image quality and provenance, deduplicates by SHA-256, and generates incremental Grounding DINO Tiny bounding-box proposals in COCO JSON format.

### 2) Why it exists
- The assignment PDF requires using **Playwright** to scrape at least `150` high-resolution images of a complex object category and auto-labeling them with an open-source foundation vision model in validated COCO JSON format.
- Simply downloading thumbnails from Google Images breaks licensing/attribution, produces low-res images, and introduces duplicates or noisy scraped pages.

### 3) Inputs and exact formats
- CLI arguments: `--limit` (`150`), `--contact` (or `AUGLE_CONTACT` env var), `--skip-model`, `--annotate-existing`, `--dino-shortest-edge` (`512`), `--request-delay` (`0.5`), `--max-bytes` (`25 MB` limit for original download before high-res thumbnail fallback).
- Discovery sources:
  - `DEFAULT_CATEGORIES` (11 Wikimedia Commons categories such as `Category:Industrial_robots`, `Category:Welding_robots`, `Category:ABB_robots`, `Category:Fanuc_robots`, `Category:Yaskawa_robots`, etc.)
  - `DEFAULT_QUERIES` (8 `Special:MediaSearch` queries)
  - `DEFAULT_EXCLUDED_CATEGORIES` (rejects off-target subcategories like AGVs, teach pendants, SMT placement machines, people-with-robots).

### 4) Outputs and exact formats
- **Images:** `data/fresh_images/fresh_robot_arm_0001.jpg` … `0150.jpg` (EXIF-transposed RGB).
- **Provenance (`data/fresh_sources.json`):** JSON array of `150` objects, each containing all `19` `REQUIRED_PROVENANCE_FIELDS` (`file_name`, `sha256`, `source_platform`, `source_url`, `downloaded_url`, `original_url`, `mime_type`, `file_size_bytes`, `fallback_status`, `width`, `height`, `creator`, `license_name`, `license_url`, `attribution_required`, `attribution_text`, `retrieval_date`, `source_group_id`, `download_status`).
- **Proposals (`annotations/fresh_instances.json`):** Standard COCO JSON with `"info": {"annotation_stage": "pseudo_label_proposals", ...}`, `"images"`, `"categories": [{"id": 1, "name": "industrial_robotic_arm", "supercategory": "industrial_equipment"}]`, and `"annotations"` (`bbox` in `[x, y, w, h]`, `area`, `iscrowd: 0`, and `score`).
- **Collection report (`audit_output/fresh/collection_report.json`):** Counts discovered (`450` file pages), downloaded, skipped, fallback modes (`148` original, `2` `thumbnail_fallback`), and license counts.

### 5) Consumers
- [`audit_dataset.py`](../audit_dataset.py) consumes `annotations/fresh_instances.json` + `data/fresh_images/`.
- [`clean_coco_dataset.py`](../clean_coco_dataset.py) verifies `data/fresh_sources.json` hashes/licenses 1:1 against disk files.
- [`dataset.py`](../dataset.py) uses `source_group_id` and `sha256` from `data/fresh_sources.json` for leakage-free splitting.

### 6) Key technical decisions and alternatives
- **Playwright discovery + MediaWiki `imageinfo` API:** Playwright handles JS-rendered `Special:MediaSearch` scrolling/pagination and category traversal, while `imageinfo` resolves authoritative original URLs, byte sizes, MIME types, and structured `extmetadata` (license, creator, attribution). *Alternative:* Pure HTML scraping (fragile for `Special:MediaSearch` and error-prone for license parsing).
- **D-019 license allowlist (`normalize_license`):** Explicitly normalizes and accepts `CC0`, `Public domain`, `CC BY *`, and `CC BY-SA *`, rejecting non-commercial (`NC`), no-derivatives (`ND`), or unknown licenses.
- **25 MB cap + verified high-res fallback:** Prevents multi-hundred-MB TIFF/RAW/giant PNG downloads from stalling CPU pipelines while recording `fallback_status` transparently.
- **EXIF transpose + `pixel_std` check:** Calls `ImageOps.exif_transpose` before measuring dimensions/saving so rotated smartphone photos don't have swapped width/height or sideways boxes, and checks `uint8` RGB `pixel_std` to reject blank/corrupt solid-color images.
- **Legacy protection (`assert_not_legacy_path`):** Hard-refuses writing to frozen `data/images/`, `data/sources.json`, and `annotations/instances.json` (D-004).
- **Two-stage execution (`--skip-model` then `--annotate-existing`):** Decouples flaky network scraping from deterministic GPU/CPU Grounding DINO inference.

### 7) How correctness is verified
- [`tests/test_collector_contracts.py`](../tests/test_collector_contracts.py) tests: fail-fast `resolve_contact`, legacy path refusal, COCO schema validation (including verifying `human_verified_ground_truth` rejects `score` fields), category exclusion, Playwright pagination/scrolling, license normalization/rejection, 25 MB fallback selection, EXIF/pixel_std checks, 429/503 retries, SHA-256 dedup, deterministic `source_group_id`, and source schema validation.

### 8) Known limitations & likely interview questions
- **Limitation:** Zero-shot Grounding DINO Tiny (`159` boxes across `150` images; `20` images got `0` proposals) can miss occluded arms, merge adjacent arms, or fire on unrelated machinery.
- **Interview Q:** *Why did you decouple Playwright discovery from Grounding DINO inference?*
  - **Answer:** Network scraping is rate-limited and stateful, whereas foundation-model inference is compute-heavy. Separating `--skip-model` and `--annotate-existing` lets collection checkpoint cleanly and allows re-running or tuning Grounding DINO (`--dino-shortest-edge`) without re-scraping 450 pages.

---

## 2. Human Audit & Interactive Box Editor (`audit_dataset.py`)

### 1) What it does
Generates full-resolution annotated previews (`audit_output/fresh/full_res_previews/`), numbered multi-image contact sheets (`audit_output/fresh/contact_sheets/`), and `audit_output/fresh/review.csv`; also provides an interactive OpenCV ROI editor (`--edit-image-id`) to redraw/add/remove bounding boxes cleanly.

### 2) Why it exists
Per D-003, model confidence scores from Grounding DINO do not prove spatial box accuracy. Humans must visually inspect proposals at full resolution and correct coordinates before training.

### 3) Inputs / Outputs / Consumers
- **Inputs:** `annotations/fresh_instances.json`, `data/fresh_images/`, existing `review.csv` (preserves prior `human_verified=YES` decisions on regeneration!).
- **Outputs:** `full_res_previews/*.jpg` (`150`), `contact_sheets/*.jpg` (`13`), `review.csv` (`150` rows), and `audit_output/fresh/corrected_boxes.json` (mapping `image_id` -> corrected `[x, y, w, h]` boxes in **original pixel coordinates**).
- **Consumer:** Human reviewer + `clean_coco_dataset.py`.

### 4) Key technical decision: Aspect-preserving display scaling
High-res Wikimedia images can be `4000x3000+` px, which won't fit on a `1080p` laptop screen. The interactive editor scales display down to `max_display_dim=1200` while preserving aspect ratio, then maps user-drawn ROI rectangles back to original pixel coordinates via exact inverse scaling (`scale_x`, `scale_y`) and clamps to `[0, width] x [0, height]`.

---

## 3. Strict Verification & Cleaning Gate (`clean_coco_dataset.py`)

### 1) What it does
Produces the verified ground-truth COCO dataset (`annotations/fresh_instances_cleaned.json`) and audit trail (`audit_output/fresh/cleaning_report.json`) strictly from human-verified rows.

### 2) Why it exists
Prevents accidental training on unverified pseudo-labels (`audit_triage_proposal.csv` or `human_verified=NO` rows) or corrupted/unlicensed images.

### 3) Exact validation checks enforced
1. Refuses `audit_triage_proposal.csv` and legacy paths.
2. Refuses any row with `human_verified != YES` (must pass explicit `--review-csv` or reviewed rows).
3. Rejects inconsistent states (e.g., `KEEP`/`CORRECT_BOX` with `object_present=NO`, or `NEGATIVE` with `object_present=YES`).
4. Strips proposal `"score"` fields so ground truth never carries pseudo-label scores (`annotation_stage = "human_verified_ground_truth"`).
5. Validates finite coordinates, positive `w, h`, and image bounds (`x + w <= width + 1e-3`).
6. Verifies 1:1 provenance in `data/fresh_sources.json`, recomputes SHA-256 on disk against recorded `sha256`, checks for duplicate hashes, and re-verifies D-019 license eligibility.

### 4) Current observed output
- `12` verified positive images (`9` `CORRECT_BOX`, `3` `KEEP`), `27` accepted annotations (`14` rejected/replaced), `0` provenance/license/SHA-256/validation failures.
- `138` images remain unreviewed in `review.csv` (`human_verified=NO`).
- Verified by [`tests/test_coco_cleaner.py`](../tests/test_coco_cleaner.py).
