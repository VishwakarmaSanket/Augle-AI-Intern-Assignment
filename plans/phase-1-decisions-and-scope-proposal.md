# Phase 1: Decisions and Scope Lock — Final Approved Baseline

**Document Status:** Final Scope Lock Proposal (Pending Explicit User Approval to Apply `DECISIONS.md` Updates)  
**Date:** 2026-12-07  
**Target Repository:** `e:\Augle.ai\AI engineer\augle_ai_submission` (`main` @ `ca6a54e`)  
**Remote URL:** `https://github.com/VishwakarmaSanket/augle-ai-ml-engineering-assignment`  
**Authoritative References:**
- `docs/Augle_AI_AI_Intern_Assignment.pdf` (Pages 1–3)
- `AGENTS.md`
- `DECISIONS.md`
- `plans/phase-1-existing-implementation-audit.md`

> **Authority Labeling Convention:**
> - **Assignment requirement:** Explicitly stated in `docs/Augle_AI_AI_Intern_Assignment.pdf`.
> - **Existing implementation:** Directly verified in repository code, data, logs, or read-only checks.
> - **Approved project decision / Engineering decision:** Confirmed in user review feedback (2026-12-07); not a verbatim PDF mandate unless explicitly labeled as an Assignment requirement.
> - **Stretch target / Recommendation:** Non-mandatory engineering target or proposal.
> - **Unresolved / Open action item:** Requires runtime execution, visual verification, or remaining clarification.

---

## 1. Purpose and Current Project State

### Purpose
This document locks the six Phase 1 technical decisions (**D1–D6**), all operational rules (`User-Agent` contact, original size/format fallback, hard-negative sourcing, high-resolution pixel floor, uint8 EXIF-corrected `pixel_std` calculation, and granular 150-image pipeline accounting), defines exact proposed edits to `DECISIONS.md` covering **all `D-001`–`D-019`** and **all `Q-001`–`Q-013`** (not yet applied), and outlines the next-phase implementation sequence.

### Verified Current Repository Snapshot (Baseline Figures — Subject to Change After Collection & Cleaning)
- **Collection (`collect_and_annotate.py`):** Uses `requests` + Wikimedia Commons MediaWiki API (`discover_file_pages`, `download_images`). `playwright==1.49.1` and Chromium (`chromium-1148`) are installed locally in `.venv` / `%LOCALAPPDATA%\ms-playwright`, but Playwright is never imported or invoked. `--skip-model` without `--annotate-existing` resets `coco["annotations"] = []` and overwrites `annotations/instances.json`. `HEADERS` contains placeholder `YOUR_REAL_EMAIL@example.com`.
- **Image Corpus (`data/images/`):** Contains **109** baseline JPEG files (`robot_arm_0001.jpg`–`0109.jpg`), all `1920` px wide (`713–2902` px high). SHA-256 and uint8 RGB pixel checks confirm **4 exact duplicate pairs** (`0001/0012`, `0002/0020`, `0003/0021`, `0004/0024` → **105 SHA-256-unique files**) and **1 blank image** (`robot_arm_0034.jpg`, uint8 `mean=0.005`, `std=0.203`).
- **Provenance (`data/sources.json`):** Contains only **4** baseline records (`robot_arm_0001.jpg`–`0004.jpg`); **105** images lack provenance records.
- **Annotations (`annotations/instances.json`):** **109** images, **118** Grounding DINO Tiny boxes (`category_id=1`, `industrial_robotic_arm`), including a `98.6%`-area box on `robot_arm_0034.jpg` and up to `17.87` px² rounding mismatch between `area` and `bbox[2] * bbox[3]`.
- **Human Review (`audit_reviewed_confirmed.csv`):** 109 rows (`human_verified=YES`): **32 `KEEP`**, **6 `CORRECT_BOX`** (`8, 9, 10, 45, 59, 61`), **16 `UNCERTAIN`**, **55 `REMOVE`**, **0 `NEGATIVE`**. Removing the 4 duplicate `KEEP` copies (`0012, 0020, 0021, 0024`) leaves **34 baseline unique confirmed positive images**.
- **Cleaning (`clean_coco_dataset.py`):** Blocked on default invocation (`ValueError` on unverified `audit_triage_proposal.csv`), schema-incompatible with `audit_dataset.py` (`decision` vs `proposed_status`, missing `human_verified`), and missing compact `--corrected-boxes` JSON (`annotations/instances_bbox_corrected_draft.json` is a full COCO export). No `annotations/instances_cleaned.json` exists.
- **Preprocessing & Splitting (`dataset.py`, `train.py`):** `dataset.py` and `train.py` handle 0-box images without crashing, and `dataset.py` implements geometry-aligned flip/affine/resize transforms (with a strict `<= original_width/height` drop bug at `dataset.py:185-193`). `train.py` ran on uncleaned `instances.json` with a naive random split (`seed=42`) that leaked duplicate pair `0002` (val) / `0020` (train).

---

## 2. Assignment Requirements Relevant to These Decisions

All citations below come directly from `docs/Augle_AI_AI_Intern_Assignment.pdf`:

| Requirement ID | PDF Location | Exact Requirement Wording / Substance | Consistency Check Against Final Decisions |
|---|---|---|---|
| **AR-01** | Page 1, Phase 1 — 01 Browser Automation | *"Use Playwright to systematically scrape at least 150 high-resolution images."* | **Consistent with D1 & D5:** Playwright headless Chromium genuinely navigates Wikimedia Commons pages to extract `File:` links; the mandatory `150`-image threshold counts **successfully downloaded images that meet the high-resolution requirement**, while licensing eligibility, quality rejection, and SHA-256 deduplication are tracked separately (never counting discovered URLs as downloaded images). |
| **AR-02** | Page 1, Phase 1 — 01 Browser Automation | *"Target a complex object category (e.g. industrial robotic arms, circuit boards, or human poses)."* | **Consistent with D2 & D3:** Single category `industrial_robotic_arm` with explicit inclusion/exclusion rubric. |
| **AR-03** | Page 1, Phase 1 — 02 Auto-Labeling Pipeline | *"Write a Python script utilizing an open-source foundational vision model (e.g. Grounding DINO, SAM). Automatically detect objects and generate annotations (bounding boxes and/or segmentation masks)."* | **Consistent with D2:** Grounding DINO Tiny generates 2D bounding boxes (`"bounding boxes and/or segmentation masks"` permits bbox-only without SAM). |
| **AR-04** | Page 1, Phase 1 — 03 Dataset Structuring | *"Output must be saved strictly in COCO JSON format. Validate schema compliance before proceeding to Phase 2."* | **Consistent with D2 & D4:** Strict COCO JSON contract + schema validation gate before Phase 2. |
| **AR-05** | Page 1, Phase 1 — 04 Preprocessing | *"Implement an OpenCV transformation pipeline for resizing, normalization, and affine augmentations. Ensure bounding boxes and masks adjust correctly under all applied transformations."* | **Consistent with D2:** OpenCV resize/normalize/flip/affine transforms adjust bounding boxes accurately; masks are N/A under bbox-only scope from AR-03. |
| **AR-06** | Page 2, Phase 2 — 01 & 02 | *"Parser must correctly read and yield samples from the COCO JSON format."* / *"Define a custom CNN architecture — do NOT use a pre-built ResNet or similar off-the-shelf backbone."* | **Consistent with D2 & D4:** `CocoDetectionDataset` and custom `GridDetector` consume COCO JSON including 0-box `NEGATIVE` samples. |
| **AR-07** | Page 3, Deliverables | `collect_and_annotate.py`: *"Playwright scraper and zero-shot foundation-model annotation script."* | **Consistent with D1 & D2:** Both Playwright browser discovery and Grounding DINO annotation reside in `collect_and_annotate.py`. |
| **AR-08** | Page 3, Evaluation Criteria | *"Data Engineering & Geometry — Accuracy of OpenCV transformations and COCO JSON formatting (25%)."* / *"Software Engineering — Decoupled functions, PEP-8 compliance, and full reproducibility (20%)."* | **Consistent with D1–D6:** Enforces provenance, SHA-256 dedup, group-aware splitting, boundary-safe box geometry, and configurable thresholds. |

---

## 3. Final D1–D6 Decision Summary

### D1 — Image Collection & Operational Rules
- **Assignment requirement:** Use Playwright (`collect_and_annotate.py`) to systematically scrape `>= 150` high-resolution images (PDF Page 1 Step 01, Page 3 Deliverables).
- **Approved project decision / Engineering decision:**
  1. **Genuine Playwright Browser Automation:** Use `playwright.sync_api` (headless Chromium) to genuinely navigate Wikimedia Commons category/search pages (`page.goto`, pagination/scrolling) and extract canonical `/wiki/File:...` links from the rendered DOM.
  2. **MediaWiki API for Metadata & URLs:** Use Wikimedia Commons MediaWiki API (`action=query&prop=imageinfo&iiprop=url|size|mime|extmetadata`) to retrieve licensing, creator, dimensions, MIME type, and image URLs.
  3. **Configurable `User-Agent` Contact (No Invented Email):** Configure the contact identifier via `--contact` CLI flag or `AUGLE_CONTACT` environment variable (`--contact` takes precedence). A public GitHub repository URL (`https://github.com/VishwakarmaSanket/augle-ai-ml-engineering-assignment`) may be used as the contact identifier. **Never invent or hardcode an email address.**
     - **Missing Contact Behavior:** If neither `--contact` nor `AUGLE_CONTACT` is set when running collection/API calls (`--annotate-existing` offline inference excepted), the collector **fails fast before making network requests** with a clear configuration error.
  4. **Original Image Size, Supported Formats & High-Res Fallback:**
     - Support **JPEG, PNG, and WebP** (`image/jpeg`, `image/png`, `image/webp`) for the initial pipeline.
     - Prefer **original Wikimedia image URLs** (`info["url"]`) when the format is supported and file size is `<= 25 MB` (configurable via `--max-download-mb 25`).
     - If the original exceeds `25 MB` (or is a non-JPEG/PNG/WebP original with a supported raster thumbnail), use a **verified high-resolution thumbnail fallback** (`iiurlwidth`, configurable, e.g., `1920`).
     - **Reject** any original or fallback that fails the engineering resolution requirement (`max(W, H) >= 1024` and `min(W, H) >= 512`). **Never silently download a low-resolution image.**
     - Record in `data/sources.json`: `downloaded_url`, `original_url`, `width`, `height`, `mime_type`, `file_size_bytes`, and `fallback_status` (`"original"`, `"thumbnail_fallback"`, or logged rejection reason in a collection manifest).
  5. **Resolution, Blank-Image & Integrity Thresholds (Engineering Decisions — NOT Verbatim PDF Requirements):**
     - Longest dimension `>= 1024` px (configurable `--min-long-side 1024`).
     - Shortest dimension `>= 512` px (configurable `--min-short-side 512`).
     - **Pixel Standard Deviation (`pixel_std`) Calculation:** Explicitly compute `pixel_std` on the **EXIF-corrected RGB image (`ImageOps.exif_transpose(...).convert("RGB")`) using original `uint8` pixel values (`0–255`), before any normalization**. Reject effectively blank images (`pixel_std < 5.0`, configurable `--min-pixel-std 5.0`); never apply this threshold to normalized float tensors.
     - Record image dimensions and explicit rejection reasons for every skipped/rejected candidate.
  6. **Deduplication, Retries & Annotation Safety:**
     - Compute `sha256` before saving to reject exact duplicates; use exponential backoff (`Retry-After` on HTTP `429`) and polite request pacing; preserve all existing `annotations` and `images` when `--skip-model` is passed.

---

### D2 — Detection Scope
- **Assignment requirement:** Foundation model generating *"bounding boxes and/or segmentation masks"* (Step 02), strict COCO JSON validated before Phase 2 (Step 03), OpenCV transforms adjusting boxes/masks (Step 04), custom from-scratch CNN (Phase 2).
- **Approved project decision:**
  - Single-category 2D bounding-box object detection (`category_id: 1`, `name: "industrial_robotic_arm"`, `supercategory: "industrial_equipment"`).
  - Keep Grounding DINO (`IDEA-Research/grounding-dino-tiny`) for initial pseudo-label proposals (threshold/NMS configurable).
  - **Do NOT introduce SAM or segmentation masks.**
  - Strict COCO JSON as the Phase 2 contract (`area == round(w * h, 2)` post-rounding, finite bounds `[0, W] x [0, H]`, `iscrowd: 0`, no Grounding DINO `"score"` in verified GT annotations).
  - Fix `dataset.py` boundary handling (`lines 185–193`) so boxes within minor rounding tolerances are clipped rather than silently dropped.

---

### D3 — Category Definition (`industrial_robotic_arm`)
- **Assignment requirement:** Target a complex object category (PDF Page 1 Step 01).
- **Approved project decision:**
  - **Include (`KEEP` / `CORRECT_BOX`):**
    - Industrial articulated robotic arms (4–7+ DOF factory/cell manipulators).
    - Collaborative robotic arms (cobots).
    - Genuine laboratory and research robotic manipulators.
    - Tabletop robotic arms that independently meet the same physical articulated manipulator definition (identifiable base, links, rotary/linear joints, end-effector).
  - **Exclude (`REMOVE`):**
    - Legged and spider robots without a manipulator arm (e.g., `0042`, `0055`).
    - Standalone prosthetic hands (e.g., `0078`).
    - CAD diagrams, technical drawings, schematics, and illustrations (e.g., `0080`, `0081`).
    - Non-robotic machinery (`0007`), wildlife, vehicles, people, landscapes, blank/corrupt files (`0034`), and duplicate copies (`0012, 0020, 0021, 0024`).
    - Surgical robotic systems **unless** a clearly identifiable manipulator arm independently meets the category definition.
- **Engineering decision (configurable quality/multi-arm rules):** Annotate every clearly separable arm individually; enforce `max(W, H) >= 1024`, `min(W, H) >= 512`, uint8 `pixel_std >= 5.0`, and `box_area / img_area >= 0.005` (configurable) with at least 2 visible joints/links.

---

### D4 — Negative Samples & Human Review Gate
- **Assignment requirement:** Validate strict COCO JSON before Phase 2 (Step 03).
- **Approved project decision:**
  - Target **15–25 verified hard-negative images** (`NEGATIVE`: industrial or laboratory scenes confirmed to contain **0 robotic arms** and **0 bounding-box annotations**).
  - If existing candidates yield fewer than 15 valid negatives, run targeted Playwright searches on Wikimedia Commons for industrial/lab scenes without robotic arms.
  - Every negative must undergo full-resolution human verification (`human_verified=YES`).
  - If fewer than 15 valid negatives are available after review, **retain the verified available count and document the limitation** transparently.
  - **Never classify `UNCERTAIN` images as `NEGATIVE`.**
  - Exclude **100%** of `UNCERTAIN` and `REMOVE` images from training and validation (`annotations/instances_cleaned.json`).
  - Require full-resolution visual review (not contact sheets alone) for all 16 `UNCERTAIN` items and all 6 `CORRECT_BOX` drafts (`8, 9, 10, 45, 59, 61`).
  - Align `audit_dataset.py` CSV schema with `clean_coco_dataset.py` (`proposed_status`, `human_verified`, `reason`) and remove the broken `audit_triage_proposal.csv` default.

---

### D5 — Dataset Size Accounting, Targets & Leakage-Free Group-Aware Splitting
- **Assignment requirement:** Scrape **at least 150 high-resolution images using Playwright** (PDF Page 1 Step 01).
- **Approved project decision / Engineering targets:**
  - **Mandatory Assignment Requirement:** Count **`>= 150` successfully downloaded images that meet the high-resolution requirement** (`max(W, H) >= 1024` and `min(W, H) >= 512`) scraped via Playwright.
  - **150-Image Accounting Rule:** Report **licensing eligibility, quality rejection, and SHA-256 deduplication** as separate pipeline outcomes, and **never count discovered URLs as downloaded images**:
    1. `playwright_discovered_file_pages` (Playwright DOM discovery count — excluded from the 150-image count)
    2. `downloaded_highres_images` (successfully downloaded images meeting the high-resolution requirement — the mandatory `>= 150` counter)
    3. `license_eligible_images` (subset passing `CC0` / `Public Domain` / `CC BY` / `CC BY-SA` checks)
    4. `quality_passed_images` (subset passing JPEG/PNG/WebP format integrity and EXIF-corrected uint8 `pixel_std >= 5.0`)
    5. `sha256_unique_images` (unique files retained after SHA-256 deduplication)
    6. `annotated_human_verified_images` (split by `KEEP`, `CORRECT_BOX`, `NEGATIVE`, `UNCERTAIN`, `REMOVE`)
  - **Engineering Quality Target:** Maximize unique, human-verified, and correctly annotated positive images.
  - **Stretch Target (Explicitly Non-Mandatory):** `150` unique verified positive images after cleaning. Never claim this 150-positive post-cleaning count is mandated by the assignment, and never relax inclusion, licensing, or box-quality rules to hit a numerical count.
  - **Group-Aware Train/Validation Splitting (Engineering Safeguard):**
    - **Do NOT assume filename proximity proves source-series membership.**
    - Derive verifiable `group_id` keys from **`sha256` content hash** and **verifiable source identifiers** recorded in `data/sources.json` (e.g., canonical Commons `source_page` / shared Commons upload series / gallery / artist+event title cluster). Use perceptual similarity only if explicitly implemented and validated in code and tests.
    - Partition `80/20` splits at the **`group_id` level** so all members of a group land exclusively in `train` OR exclusively in `val`, persisting `runs/split_manifest.json` for `train.py` and `visualize_predictions.py` to prevent duplicate and near-duplicate leakage.

---

### D6 — Licensing and Data Provenance
- **Assignment requirement:** Respect image-source licensing and attribution (`AGENTS.md`); keep source metadata consistent.
- **Approved project decision:**
  - **Allowed Licenses:** `CC0`, `Public Domain` (`PD` / `PDM`), `CC BY` (any version), `CC BY-SA` (any version) with required attribution preserved.
  - **Rejected Licenses:** `CC BY-NC*`, `Unknown` / missing licenses, and `All Rights Reserved` images.
  - **100% Verifiable Provenance:** Every image in `annotations/instances_cleaned.json` must have a complete record in `data/sources.json`:
    `file_name`, `sha256`, `source_platform`, `source_url`, `downloaded_url`, `original_url`, `mime_type`, `file_size_bytes`, `fallback_status`, `width`, `height`, `creator` (plain text, or `"Not specified in source metadata"` when genuinely absent—never fabricated), `license_name`, `license_url`, `attribution_required`, `attribution_text`, `retrieval_date` (UTC ISO-8601), `source_group_id`, and `download_status`.
  - **Existing Corpus Recovery:** Attempt automated read-only/API provenance recovery for existing kept/uncertain images; **never infer or fabricate source URLs, creators, or licenses**; exclude any image whose source or license cannot be verified.

---

## 4. Exact Proposed Updates to `DECISIONS.md` (Preserving Existing IDs & Document Structure — Not Yet Applied)

Below are the complete, exact proposed states/updates across **every existing decision (`D-001`–`D-016`)**, **new decisions (`D-017`–`D-019`)**, and **every open question (`Q-001`–`Q-013`)** in `DECISIONS.md`, preserving the original section layout (`Sections 1–9`) and all existing IDs.

### Section 3 (`## 3. Data and annotation decisions`) — Updates to `D-001`–`D-006` and Additions `D-017`–`D-019`

- **`D-001 — COCO is the annotation interchange format`** *(Update Status: `Existing implementation` → `Approved project decision`)*
  - Retain COCO JSON as canonical interchange format and Phase 2 contract (`[x, y, width, height]` on disk; `[x_min, y_min, x_max, y_max]` at dataset/model boundary).
  - Add strict schema rules: `area == round(width * height, 2)` computed after rounding `bbox`, finite coordinates within `[0, width] x [0, height]`, `iscrowd: 0`, and **no model `"score"` field** in verified cleaned GT exports.
  - Record that `dataset.py` will clip minor rounding boundary tolerances rather than silently dropping valid edge boxes.

- **`D-002 — One foreground category`** *(Update Status: `Existing implementation` → `Approved project decision`)*
  - Lock single category `industrial_robotic_arm` (`id: 1`, `supercategory: "industrial_equipment"`).
  - Replace open semantic check with approved inclusion/exclusion rubric:
    - **Include:** industrial articulated robotic arms, collaborative robotic arms (cobots), genuine laboratory/research manipulators, and tabletop robotic arms meeting the same manipulator definition.
    - **Exclude:** legged/spider robots without a manipulator arm, standalone prosthetic hands, CAD diagrams/drawings/illustrations, non-robotic machinery/unrelated subjects, and surgical robotic systems unless a clearly identifiable manipulator arm independently meets the category definition.

- **`D-003 — Grounding DINO boxes are pseudo-labels`** *(Update Status: `Existing implementation` → `Approved project decision`)*
  - Retain Grounding DINO Tiny for initial pseudo-label proposals requiring human review; **explicitly lock single-category 2D bounding-box detection without SAM or segmentation masks** (consistent with PDF Step 02 *"bounding boxes and/or segmentation masks"*).

- **`D-004 — Preserve source artifacts`** *(Retain Status: `Agreed project rule` / `Approved project decision`)*
  - Never overwrite original `annotations/instances.json` or source images during cleaning; write derived outputs to distinct paths.
  - Add rule that `collect_and_annotate.py --skip-model` must preserve existing `annotations` and `images` in `annotations/instances.json` instead of resetting `annotations` to `[]`.

- **`D-005 — Human review status controls cleaning`** *(Update Status: `Cleaner implementation` → `Approved project decision`)*
  - Require full-resolution visual review (not contact sheets alone) for `UNCERTAIN` and `CORRECT_BOX` resolution.
  - Align `audit_dataset.py` exported CSV columns (`proposed_status`, `human_verified`, `reason`) with `clean_coco_dataset.py`, and remove `audit_triage_proposal.csv` as the default `--review-csv`.

- **`D-006 — Dataset review status and hard-negative policy`** *(Update Status: `Open validation item` → `Approved project decision; visual reconciliation pending`)*
  - Target **15–25 verified hard-negative** (`NEGATIVE`) industrial/lab scenes containing `0` robotic arms and `0` bounding-box annotations (using targeted Wikimedia searches if needed; if fewer than 15 are available, retain the verified available count and document the limitation).
  - Strictly exclude all `UNCERTAIN` and `REMOVE` images from training/validation; **never classify `UNCERTAIN` images as `NEGATIVE`**.
  - Visual verification of the 6 `CORRECT_BOX` drafts (`8, 9, 10, 45, 59, 61`) and resolution of the 16 `UNCERTAIN` images remain pending until executed.

- **`D-017 — Playwright + MediaWiki hybrid collection and image quality floor`** *(New entry in Section 3; Status: `Approved project decision`)*
  - Playwright headless Chromium genuinely navigates Wikimedia Commons pages and extracts `/wiki/File:...` links; MediaWiki `imageinfo` API retrieves metadata, licenses, and original URLs.
  - `User-Agent` contact identifier configured via `--contact` or `AUGLE_CONTACT` (public GitHub repo URL allowed; never invent or hardcode an email); fail fast before network requests if missing during scraping.
  - Support JPEG, PNG, and WebP; prefer original URL when `<= 25 MB` (configurable); use verified high-resolution thumbnail fallback if oversized; reject any original or fallback failing minimum resolution (`max(W, H) >= 1024`, `min(W, H) >= 512` — **engineering decisions**, not verbatim PDF requirements).
  - Compute `pixel_std` on **EXIF-corrected RGB uint8 (`0–255`) pixel values before normalization** (never on normalized tensors) and reject blank/corrupt images (`pixel_std < 5.0`, configurable).
  - Enforce SHA-256 deduplication, HTTP `429` retry/backoff, and explicit rejection/fallback logging.

- **`D-018 — Mandatory assignment image count vs. quality target and stretch target`** *(New entry in Section 3; Status: `Approved project decision`)*
  - Mandatory PDF requirement (Page 1 Step 01): at least `150` successfully downloaded images meeting the high-resolution requirement (`max(W, H) >= 1024` and `min(W, H) >= 512`) scraped via Playwright.
  - Engineering quality target: maximize unique, human-verified, correctly annotated positive images.
  - Stretch target (non-mandatory): `150` unique verified positive images after cleaning. Never claim this 150-positive target is mandated by the PDF or reduce annotation quality to hit a count.
  - Report licensing eligibility, quality rejection (`pixel_std`/corrupt), and SHA-256 deduplication as separate pipeline outcomes alongside discovered file pages, downloaded high-res images, and annotated/human-verified images; never count discovered URLs as downloaded images.

- **`D-019 — Licensing and verifiable provenance policy`** *(New entry in Section 3; Status: `Approved project decision`)*
  - Allow `CC0`, `Public Domain`, `CC BY`, and `CC BY-SA` (with attribution); reject `CC BY-NC`, `Unknown`, and `All Rights Reserved`.
  - Require 1:1 verifiable `data/sources.json` records (`file_name`, `sha256`, `source_platform`, `source_url`, `downloaded_url`, `original_url`, `mime_type`, `file_size_bytes`, `fallback_status`, `width`, `height`, `creator`, `license_name`, `license_url`, `attribution_required`, `attribution_text`, `retrieval_date`, `source_group_id`, `download_status`).
  - Attempt honest recovery of existing image provenance without fabricating fields; exclude images whose source or license cannot be verified; represent unavailable creator information honestly.

### Sections 4, 5, 6 — Existing Decisions `D-007`–`D-016`

| Decision ID | Section | Proposed Status & Action |
|---|---|---|
| **`D-007`** | Section 4 (Detector architecture) | **Status → `Confirmed PDF requirement & project decision`:** Confirmed via `docs/Augle_AI_AI_Intern_Assignment.pdf` Page 2 Phase 2 Step 02 (*"do NOT use a pre-built ResNet or similar off-the-shelf backbone"*). Retain custom from-scratch CNN direction. |
| **`D-008`** | Section 4 (Detector architecture) | **Unchanged (`Existing implementation`):** Retain custom `GridDetector` until Phase 2 evaluation on cleaned data (`Q-005`). |
| **`D-009`** | Section 4 (Detector architecture) | **Unchanged (`Existing implementation`):** Baseline training config remains non-prescriptive pending Phase 2 tuning. |
| **`D-010`** | Section 4 (Detector architecture) | **Unchanged (`Agreed project rule`):** Honest reporting of initial weak baseline retained. |
| **`D-011`** | Section 5 (Phase 3 auditor) | **Unchanged (`Existing implementation`):** Deterministic Python statistics rule retained. |
| **`D-012`** | Section 5 (Phase 3 auditor) | **Unchanged (`Existing implementation`):** Retrieval/Gemini path remains experimental until `Q-007` end-to-end check. |
| **`D-013`** | Section 5 (Phase 3 auditor) | **Unchanged (`Methodological constraint`):** Single-class interpretation note retained. |
| **`D-014`** | Section 6 (Environment) | **Update note (`Verified locally`):** `.venv` confirmed as Python `3.11.0` with `torch==2.5.1+cpu`; `requirements-dev.txt` (`pytest==8.3.4`) noted as not yet installed in `.venv`. |
| **`D-015`** | Section 6 (Environment) | **Unchanged (`Working environment assumption`):** CPU-safe execution retained. |
| **`D-016`** | Section 6 (Environment) | **Update (`Approved project decision`):** Mandate **group-aware 80/20 train/validation splitting** using `sha256` and verifiable source identifiers (never filename proximity; perceptual similarity only if implemented and validated), persisted to `runs/split_manifest.json`; keep all thresholds configurable. |

### Section 8 (`## 8. Open questions and next actions`) — Exact Updates to `Q-001`–`Q-013`

| ID | Question / Action (Preserved ID) | Proposed New Status | Proposed Resolution / Next Action Note |
|---|---|---|---|
| **Q-001** | Reconcile PDF's exact image-count requirement with README's 150-image target. | **Closed (Resolved by `D-018`)** | PDF Page 1 Step 01 mandates `>=150` Playwright-scraped high-res images; `150` cleaned positives is a non-mandatory stretch target. |
| **Q-002** | Inspect current local data and reconcile repository README counts with actual files. | **Closed (Baseline Snapshot Reconciled)** | Reconciled current baseline repository snapshot (`109` raw files, `105` SHA-256-unique, `4` dup pairs, `1` blank image `0034`, `34` unique confirmed positives / `38` pre-dedup, `16` uncertain, `55` remove, `4/109` `sources.json` records). **Note: these are baseline figures that will change after further collection and cleaning.** |
| **Q-003** | Visually verify six corrected-box cases and resolve 16 uncertain images. | **Open (Action Item)** | Policy locked by `D-002`, `D-005`, `D-006`; full-resolution visual review execution pending. |
| **Q-004** | Generate and validate a separate cleaned COCO export. | **Open (Action Item)** | Blocked on `Q-003`, `Q-010`, `Q-012`, and Phase 1 collection/cleaning execution. |
| **Q-005** | Inspect current detector target assignment, grid size, collisions, decoding, NMS and evaluation code. | **Open (Phase 2 Action Item)** | Deferred until Phase 1 cleaned dataset is produced; includes TensorBoard epoch image logging gap. |
| **Q-006** | Confirm exact Phase 2 model task and constraints in the PDF. | **Closed (Resolved by `D-002`, `D-003`, `D-007`)** | PDF confirms custom CNN from scratch for COCO single-class 2D bounding-box detection; no masks/SAM. |
| **Q-007** | Validate Phase 3 retrieval and Gemini flow end-to-end, including fallback behavior. | **Open (Phase 3 Action Item)** | Includes fixing `llm_auditor.py` default `--metrics` (`runs/metrics.json` vs `runs/detector_metrics.json`). |
| **Q-008** | Confirm local Python version and dependency compatibility. | **Closed / Minor Action (`D-014`)** | Confirmed Python `3.11.0` in `.venv`; remaining action is installing `requirements-dev.txt` (`pytest==8.3.4`). |
| **Q-009** | Inspect source metadata, duplicate groups and image licenses/attribution. | **Open (Policy Locked by `D-017`, `D-019`; Execution Pending)** | Audit completed (`4` dup pairs, `4/109` metadata); recovery and license filtering execution pending. |
| **Q-010** | Reconcile provenance metadata (`data/sources.json` has 4/109 records). | **Open (Action Item)** | Honest API recovery without fabrication + exclusion of unverifiable images governed by `D-019`. |
| **Q-011** | Handle four exact duplicate image-file groups (`0001/0012`, `0002/0020`, `0003/0021`, `0004/0024`). | **Open (Policy Resolved by `D-016`, `D-017`; Execution Pending)** | Confirmed `0002`/`0020` train/val leak in baseline; SHA-256 dedup + group-aware splitting execution pending. |
| **Q-012** | Fix or explicitly override the cleaner's default review CSV before using it. | **Open (Policy Resolved by `D-005`; Code Edit Pending)** | Approved removing `audit_triage_proposal.csv` default and aligning `audit_dataset.py` CSV columns. |
| **Q-013** | Make the original assignment PDF available in workspace. | **Closed (Resolved)** | `docs/Augle_AI_AI_Intern_Assignment.pdf` is present in the repository and verified. |

---

## 5. Final List of Resolved vs. Unresolved Questions

### Resolved Policy & Technical Specifications
- All six Phase 1 decision areas (**D1–D6**) and all operational clarifications (`AUGLE_CONTACT`/`--contact` fail-fast, `25 MB` original + thumbnail fallback, JPEG/PNG/WebP, `max>=1024` & `min>=512` engineering floor, uint8 EXIF-corrected `pixel_std >= 5.0` before normalization, separate downloaded high-res `150`-image counter with distinct licensing/quality/SHA-256 outcomes, `15–25` hard-negative rules, verifiable `sha256`/source-ID group splitting, and `Q-001`, `Q-002` baseline snapshot, `Q-006`, `Q-008` Python version, `Q-013`).

### Remaining Open Execution / Verification Items
1. Applying the approved updates above to `DECISIONS.md` (awaiting explicit user approval).
2. Full-resolution visual review of the 6 `CORRECT_BOX` drafts and 16 `UNCERTAIN` images (`Q-003`).
3. Honest provenance recovery for the existing kept/uncertain subset (`Q-010`) and Playwright collection run (`D5`).
4. Phase 1 cleaning export (`Q-004`, `Q-009`, `Q-011`, `Q-012`), Phase 2 detector diagnostics (`Q-005`), and Phase 3 auditor verification (`Q-007`).

---

## 6. Implementation Sequence for the Next Phase

*(Pending explicit approval to apply `DECISIONS.md` updates and begin implementation.)*

1. **Step 1 — Update `DECISIONS.md`:** Apply Section 4 updates (`D-001`–`D-019` and `Q-001`–`Q-013`), preserving existing IDs and structure.
2. **Step 2 — Install `pytest` & Build Phase 1 Test Baseline:** Install `requirements-dev.txt` (`pytest==8.3.4`) in `.venv`; add tests for `validate_coco`, `--skip-model` annotation preservation, uint8 EXIF-corrected `pixel_std`, SHA-256 dedup, `dataset.py` boundary clipping/transforms, and group-aware splitting.
3. **Step 3 — Upgrade `collect_and_annotate.py`:** Implement genuine Playwright Wikimedia Commons navigation/DOM extraction, `--contact`/`AUGLE_CONTACT` fail-fast, `25 MB` original vs. verified thumbnail fallback, `max>=1024 & min>=512`, uint8 `pixel_std>=5.0`, SHA-256 dedup, separate downloaded-high-res / license / quality / dedup counters, full `sources.json` schema, `--skip-model` preservation, and strict `validate_coco`.
4. **Step 4 — Provenance Recovery & Collection Expansion:** Run honest provenance recovery for existing kept/uncertain images (excluding unverifiable ones); run Playwright scraping + Grounding DINO pseudo-labeling for `>= 150` scraped high-res images and targeted hard-negative searches (`15–25` candidates).
5. **Step 5 — Harmonize Review/Cleaning & Export Cleaned Dataset:** Align `audit_dataset.py` CSV schema with `clean_coco_dataset.py`; remove broken `audit_triage_proposal.csv` default; perform full-resolution human review; export and validate `annotations/instances_cleaned.json` and `audit_output/cleaning_report.json`.
6. **Step 6 — Fix `dataset.py` & Group-Aware Splitting (`train.py` / `visualize_predictions.py`):** Clip minor boundary tolerances instead of dropping boxes in `dataset.py`; use `cv2.INTER_AREA` for downscaling; implement verifiable `sha256` + source-ID group-aware `80/20` splitting persisted to `runs/split_manifest.json`.
