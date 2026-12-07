# Augle AI Assignment — Decisions and Evidence Register

**Repository:** `VishwakarmaSanket/augle-ai-intern-assignment`  
**Default branch inspected:** `main`  
**Last inspected:** 7 December 2026  
**Purpose:** Single source of truth for agreed engineering choices, assumptions, observed implementation and open questions. This file is not a replacement for the assignment PDF.

---

## 1. Project goal and scope

### Observed project direction
The repository README describes a Python computer-vision pipeline for:
- Collecting robotic-arm images from Wikimedia Commons.
- Generating COCO-format bounding-box pseudo-labels with Grounding DINO Tiny.
- Reviewing and cleaning annotations.
- Training a custom PyTorch CNN detector from scratch.
- Auditing COCO data and training metrics with deterministic Python tools and an optional embedding/Gemini answer path.

### Current task formulation
**Working direction:** single-category object detection of robotic arms, using bounding boxes.

This is the implemented project direction, not a claim that every detail is explicitly mandated by the assignment PDF. Confirm every requirement against the original PDF before calling it an assignment requirement.

### Scope not currently established
- Working/faulty condition classification is not represented by the current single-category annotation schema.
- Segmentation masks are not part of the current primary data flow.
- 3D pose estimation is not evidenced by the current implementation summary.
- Do not add these tasks without checking the PDF and recording a decision.

---

## 2. Repository baseline — observed, not yet independently rerun

The following status is reported by the repository README dated 4 December 2026 and should be rechecked locally before relying on it as current runtime truth.

| Area | README-reported state |
|---|---|
| Image collection | Implemented with Wikimedia Commons MediaWiki API |
| Grounding DINO Tiny | Implemented for single-class bounding-box pseudo-labeling |
| Initial COCO dataset | 109 images, 118 annotations, one category |
| Human review | Review CSV and confirmed-decision CSV exist |
| Corrected boxes | Separate corrected-box draft exists for six images; still requires visual verification |
| Dataset cleaning | Cleaner implemented; final cleaned export not recorded as completed |
| PyTorch dataset | COCO loading, resizing, normalization and geometric augmentation implemented |
| Detector | Custom CNN grid detector implemented and run on initial data |
| Evaluation | Precision/recall at IoU 0.50 reported |
| Logging | TensorBoard logging reported |
| Dataset auditor | Deterministic statistics and small-box analysis implemented |
| Retrieval/LLM | Sentence Transformers + ChromaDB + optional Gemini path exists; end-to-end run not recorded as verified |
| Assignment image target | README states target is 150 images; verify wording against original PDF |

### Baseline result reported by README
- Initial train/validation split: 87 / 22 images.
- Early stopping: epoch 10.
- Best validation loss: 1.0788.
- Precision at IoU 0.50: 0.1818.
- Recall at IoU 0.50: 0.0909.
- True positives: 2; false positives: 9; false negatives: 20.
- Grid-cell collisions: 0.

These are reported historical results, not independently reproduced results. README explicitly characterizes this as a weak baseline trained on the original uncleaned dataset.

---

## 3. Data and annotation decisions

### D-001 — COCO is the annotation interchange format
**Status:** Approved project decision  
**Decision:** Retain COCO JSON as the canonical annotation interchange format and Phase 2 contract.

**Coordinate convention:**
- COCO file: `[x, y, width, height]` in original-image pixels.
- Dataset/model boundary: convert to `[x_min, y_min, x_max, y_max]` where required.
- Do not mix these conventions.

**Strict annotation contract:**
- Compute `area == round(width * height, 2)` after rounding the `bbox` values.
- Coordinates must be finite and remain within `[0, image_width] × [0, image_height]`.
- Require `iscrowd: 0` for this single-object-category dataset.
- Do not include the Grounding DINO model `score` field in verified ground-truth annotations.
- Clip minor floating-point/rounding boundary tolerances in `dataset.py` rather than silently dropping otherwise valid edge boxes.

**Verification:** Validate COCO schema, IDs, categories, image references, finite coordinates, positive dimensions, area consistency and image bounds before Phase 2.

### D-002 — One foreground category
**Status:** Approved project decision  
**Decision:** Lock the single foreground category as `industrial_robotic_arm`, category ID `1`, supercategory `industrial_equipment`.

**Category rubric:**
- Include industrial articulated robotic arms, collaborative robotic arms (cobots), genuine laboratory/research manipulators, and tabletop robotic arms that meet the same physical manipulator definition.
- A qualifying manipulator has an identifiable base, links, joints (rotary or linear), and end-effector.
- Exclude legged/spider robots without a manipulator arm, standalone prosthetic hands, CAD diagrams/drawings/schematics/illustrations, non-robotic machinery and unrelated subjects.
- Surgical robotic systems are excluded unless a clearly identifiable manipulator arm independently meets the category definition.

Annotate every clearly separable qualifying arm individually. Keep image/box quality thresholds configurable; the proposed engineering floor is recorded in D-017 and D-002's category quality rule.

### D-003 — Grounding DINO boxes are pseudo-labels
**Status:** Approved project decision  
**Decision:** Retain `IDEA-Research/grounding-dino-tiny` for initial single-category 2D bounding-box proposals. Treat every model output as a pseudo-label requiring human review; a confidence score is not a substitute for visual verification.

**Scope:** Bounding-box detection only. Do not introduce SAM or segmentation masks. This is consistent with the assignment's wording, "bounding boxes and/or segmentation masks."

### D-004 — Preserve source artifacts
**Status:** Approved project decision  
**Decision:** Never overwrite original `annotations/instances.json` or source images during cleaning. Write cleaned datasets and reports to distinct paths.

**Collection safety:** `collect_and_annotate.py --skip-model` must preserve existing `annotations` and `images` in `annotations/instances.json`; it must not reset annotations to an empty list.

### D-005 — Human review status controls cleaning
**Status:** Approved project decision  
**Decision:** Cleaning must use a verified human-review CSV and a separate corrected-box mapping for `CORRECT_BOX` entries. Proposed or unreviewed CSVs are not final human validation.

**Review requirements:**
- Full-resolution visual review is required to resolve `UNCERTAIN` and `CORRECT_BOX` items; contact sheets alone are insufficient.
- Align `audit_dataset.py` CSV output with `clean_coco_dataset.py` using `proposed_status`, `human_verified`, and `reason`.
- Remove `audit_triage_proposal.csv` as the cleaner's default `--review-csv`; do not accept `KEEP_REVIEW` as a verified final status.

### D-006 — Dataset review status and hard-negative policy
**Status:** Approved project decision; visual reconciliation pending  
**Decision:** Target 15–25 verified hard-negative (`NEGATIVE`) industrial/laboratory scenes containing zero robotic arms and zero bounding-box annotations. Use targeted Wikimedia Commons searches if existing candidates are insufficient.

- Every negative must undergo full-resolution human verification (`human_verified=YES`).
- If fewer than 15 valid negatives remain after review, retain the verified available count and document the limitation.
- Never classify `UNCERTAIN` images as `NEGATIVE`.
- Exclude 100% of `UNCERTAIN` and `REMOVE` images from training and validation.
- Full-resolution review of the six `CORRECT_BOX` drafts (images 8, 9, 10, 45, 59 and 61) and resolution of all 16 `UNCERTAIN` images remain pending until executed.

### D-017 — Playwright + MediaWiki hybrid collection and image quality floor
**Status:** Approved project decision  
**Decision:** Use genuine Playwright browser automation for Wikimedia Commons discovery and the MediaWiki API for authoritative metadata and image URLs.

- Use `playwright.sync_api` with headless Chromium to navigate Commons category/search pages, paginate/scroll, and extract canonical `/wiki/File:...` links from the rendered DOM.
- Use the MediaWiki `imageinfo` API to retrieve license, creator, dimensions, MIME type and image URLs. The image-byte download layer may use HTTP requests to the verified URLs; document this division accurately.
- Configure the `User-Agent` contact identifier through `--contact` or `AUGLE_CONTACT` (`--contact` takes precedence). The public repository URL may be used as the contact identifier; never invent or hardcode an email address.
- If neither contact setting is supplied for network collection/API calls, fail fast before making network requests. Offline `--annotate-existing` inference is excepted.
- Support JPEG, PNG and WebP. Prefer the original URL when supported and file size is at most 25 MB (configurable). For oversized originals or unsupported original formats with a supported raster thumbnail, use a verified high-resolution thumbnail fallback. Reject any original/fallback below the engineering resolution floor.
- Engineering resolution floor: longest dimension at least 1024 px and shortest dimension at least 512 px. These are project thresholds, not verbatim PDF requirements.
- Compute `pixel_std` on the EXIF-corrected RGB image (`ImageOps.exif_transpose(...).convert("RGB")`) using original uint8 pixel values (0–255), before normalization. Reject effectively blank images when `pixel_std < 5.0` (configurable); never apply this threshold to normalized tensors.
- Compute SHA-256 before saving and reject exact duplicates. Use polite request pacing and exponential backoff honoring `Retry-After` for HTTP 429 responses.
- Record original/downloaded URLs, dimensions, MIME type, byte size, fallback status and explicit rejection reasons in provenance/collection outputs.
- Preserve existing `annotations` and `images` when `--skip-model` is passed.

### D-018 — Mandatory assignment image count vs. quality target and stretch target
**Status:** Approved project decision  
**Assignment requirement:** The PDF (Page 1, Phase 1, Step 01) requires at least 150 high-resolution images scraped using Playwright.

**Counting rule:** The mandatory `>=150` counter is successfully downloaded images that meet the high-resolution floor (longest dimension >=1024 px and shortest dimension >=512 px). Discovered URLs/file pages do not count as downloaded images.

Report these pipeline outcomes separately:
1. `playwright_discovered_file_pages` — Playwright DOM discovery count; excluded from the 150-image counter.
2. `downloaded_highres_images` — successfully downloaded images meeting the resolution floor; mandatory 150-image counter.
3. `license_eligible_images` — subset passing the accepted license policy.
4. `quality_passed_images` — subset passing supported-format/integrity and EXIF-corrected uint8 `pixel_std` checks.
5. `sha256_unique_images` — unique files retained after exact SHA-256 deduplication.
6. `annotated_human_verified_images` — report counts by `KEEP`, `CORRECT_BOX`, `NEGATIVE`, `UNCERTAIN` and `REMOVE`.

**Engineering quality target:** Maximize unique, human-verified and correctly annotated positive images.

**Stretch target (non-mandatory):** 150 unique verified positive images after cleaning. This is not mandated by the PDF. Never relax licensing, inclusion or annotation-quality rules to reach a count.

### D-019 — Licensing and verifiable provenance policy
**Status:** Approved project decision  
**Decision:** Allow CC0, Public Domain (PD/PDM), CC BY (any version) and CC BY-SA (any version) with required attribution preserved. Reject CC BY-NC variants, unknown/missing licenses and All Rights Reserved images.

Every image in `annotations/instances_cleaned.json` must have a 1:1 verifiable record in `data/sources.json` containing:
`file_name`, `sha256`, `source_platform`, `source_url`, `downloaded_url`, `original_url`, `mime_type`, `file_size_bytes`, `fallback_status`, `width`, `height`, `creator`, `license_name`, `license_url`, `attribution_required`, `attribution_text`, `retrieval_date` (UTC ISO-8601), `source_group_id`, and `download_status`.

Attempt honest API/source-based recovery for existing kept/uncertain images. Never infer or fabricate source URLs, creators or licenses. If creator information is genuinely absent, record "Not specified in source metadata". Exclude images whose source or license cannot be verified.

## 4. Detector architecture and training

### D-007 — Custom detector rather than pretrained backbone
**Status:** Existing implementation / assignment constraint to verify against PDF  
The README describes a custom CNN grid detector built from convolutional blocks rather than a pretrained ResNet. Retain the from-scratch direction if required by the assignment. Verify exact wording in the PDF before labelling it a formal requirement.

### D-008 — Current detector is grid-based
**Status:** Existing implementation  
The current `train.py` implements grid-based objectness and box regression. Each object's center is assigned to a grid cell; objects sharing a cell are treated as collisions.

**Decision:** Do not silently replace this model with FCOS/YOLO/Faster R-CNN or another architecture. First assess current model design and results, document limitations and alternatives, then seek approval before architectural replacement.

### D-009 — Current training configuration is a baseline, not a final prescription
README reports 512×512 inputs, 80/20 split, seed 42, batch size 4 in the CPU example, AdamW, ReduceLROnPlateau and early stopping. These are existing settings, not proven optimal values.

### D-010 — Performance must be reported honestly
The initial precision/recall values are low. Do not hide them, claim production readiness or infer that model architecture alone caused the low performance. Data quality, pseudo-label errors, limited sample count, grid assignment and evaluation implementation all require examination.

---

## 5. Phase 3 dataset auditor

### D-011 — Deterministic computation for exact facts
**Status:** Existing implementation  
Exact statistics, small-box detection and other calculations should use Python tools. The LLM may explain or summarize verified outputs but must not invent numeric findings.

### D-012 — Current retrieval/LLM pipeline is experimental
**Status:** Existing implementation; end-to-end verification outstanding  
The README says Sentence Transformers, ChromaDB and optional Gemini integration are present, but no complete successful end-to-end run is recorded. Code currently describes a transient Chroma collection and a fallback to initial documents if retrieval fails. Do not describe it as a verified persistent RAG system.

### D-013 — Single-class imbalance interpretation
**Status:** Existing code note / methodological constraint  
With one foreground category, inter-class imbalance is not meaningful. Use image-level coverage, empty-image frequency, number of boxes per image and box-size distributions instead.

---

## 6. Environment and reproducibility

### D-014 — Windows development environment
**Status:** Verified locally  
The local `.venv` is confirmed as Python `3.11.0` with `torch==2.5.1+cpu`. `requirements-dev.txt` specifies `pytest==8.3.4`, which is not yet installed in the environment. Install and verify development dependencies before relying on the test baseline.

### D-015 — CPU-safe execution
**Status:** Working environment assumption  
Assume CPU unless a compatible GPU is confirmed. Avoid unconditional CUDA use. Keep experiments small and report runtime/memory expectations.

### D-016 — Group-aware reproducibility
**Status:** Approved project decision  
Use a group-aware 80/20 train/validation split to prevent exact and near-duplicate/source-series leakage. Derive groups from SHA-256 content hashes and verifiable source identifiers recorded in `data/sources.json`; do not infer source-series membership from filename proximity. Use perceptual similarity only if explicitly implemented and validated in code/tests. Persist `runs/split_manifest.json` and use the same manifest in training and prediction visualization. Keep thresholds configurable.

## 7. Important distinction: requirement vs decision

The assignment PDF is the authority for what is required. The README and source code describe what has been built, not necessarily what the evaluator demanded.

When reviewing a proposed change, classify it as:
- **PDF REQUIREMENT:** directly supported by assignment wording.
- **EXISTING IMPLEMENTATION:** present in repository.
- **PROJECT DECISION:** accepted approach recorded here.
- **RECOMMENDATION:** agent's proposal not yet accepted.
- **UNRESOLVED:** needs evidence or user/evaluator clarification.

Never present an inference as a PDF requirement.

---

## 8. Open questions and next actions

| ID | Question / action | Why it matters | Status |
|---|---|---|---|
| Q-001 | Reconcile the PDF's exact image-count requirement with the README's 150-image target. | Prevent false compliance claims. | **Closed** — PDF Page 1 Step 01 requires >=150 high-resolution images scraped via Playwright; 150 cleaned positives is a non-mandatory stretch target (D-018). |
| Q-002 | Inspect current local data and reconcile repository README counts with actual files. | GitHub may not reflect uncommitted local work. | **Closed — baseline snapshot reconciled**: 109 raw files, 105 SHA-256-unique, four exact duplicate pairs, one blank image (0034), 34 unique confirmed positives (38 pre-dedup), 16 uncertain, 55 remove, and 4/109 provenance records. These are baseline figures and will change after collection/cleaning. |
| Q-003 | Visually verify six corrected-box cases and resolve 16 uncertain images. | Prevent noisy labels from contaminating training. | **Open — action item**: policy locked by D-002, D-005 and D-006; full-resolution review execution pending. |
| Q-004 | Generate and validate a separate cleaned COCO export. | Current training baseline used original annotations. | **Open — action item**: blocked on Q-003, Q-010, Q-012 and Phase 1 collection/cleaning execution. |
| Q-005 | Inspect current detector target assignment, grid size, collisions, decoding, NMS and evaluation code. | Understand limitations before choosing whether to improve or replace it. | **Open — Phase 2 action item**: deferred until the Phase 1 cleaned dataset exists; include TensorBoard epoch-image logging gap. |
| Q-006 | Confirm the exact Phase 2 model task and constraints in the PDF. | Avoid implementing a task not requested. | **Closed** — resolved by D-002, D-003 and D-007; PDF confirms custom CNN from scratch for COCO single-class 2D bounding-box detection, with no masks/SAM. |
| Q-007 | Validate Phase 3 retrieval and Gemini flow end-to-end, including fallback behavior. | Distinguish implemented code from verified behavior. | **Open — Phase 3 action item**: includes fixing `llm_auditor.py` default metrics path (`runs/metrics.json` vs `runs/detector_metrics.json`). |
| Q-008 | Confirm local Python version and dependency compatibility. | README says Python 3.11; earlier environment notes mentioned 3.13.3. | **Closed / minor action** — Python 3.11.0 confirmed in `.venv`; install `requirements-dev.txt` (`pytest==8.3.4`). |
| Q-009 | Inspect source metadata, duplicate groups and image licenses/attribution. | Dataset provenance and leakage control. | **Open — policy locked by D-017/D-019; execution pending**: four duplicate pairs and 4/109 metadata records identified; recovery and license filtering remain pending. |
| Q-010 | Reconcile provenance metadata: `data/sources.json` currently has only 4 records while the repository contains 109 image files. | Attribution and traceability are incomplete unless additional provenance exists elsewhere. | **Open — action item**: perform honest API recovery without fabrication and exclude unverifiable images under D-019. |
| Q-011 | Handle four exact duplicate image-file groups detected by identical hashes: 0001/0012, 0002/0020, 0003/0021 and 0004/0024. | Duplicate images can distort counts and cause train/validation leakage. | **Open — policy resolved by D-016/D-017; execution pending**: SHA-256 deduplication and group-aware splitting remain to be executed. |
| Q-012 | Fix or explicitly override the cleaner's default review CSV before using it. | The default triage CSV is unverified and schema-incompatible. | **Open — policy resolved by D-005; code edit pending**: remove `audit_triage_proposal.csv` as default and align audit/cleaner CSV columns. |
| Q-013 | Make the original assignment PDF available in the Antigravity/Codex workspace. | Agents need the source PDF to compare plans to the actual assignment. | **Closed** — `docs/Augle_AI_AI_Intern_Assignment.pdf` is present in the repository and verified.

## 9. Change log

- 2026-12-07: Initial register drafted from inspection of the public GitHub repository's `main` branch, README and selected implementation/data files. Historical runtime claims are explicitly marked as README-reported pending local reproduction.
- 2026-12-07: Verified the two review CSVs (109 rows each): confirmed file has all rows marked YES; triage proposal has all rows marked NO. Verified 109 image files and found four exact duplicate pairs by identical Git blob SHA. Verified only four source metadata records currently exist.
- 2026-12-07: Identified that the cleaner's default CSV is the unverified triage proposal and that its `KEEP_REVIEW` values are not accepted by the cleaner. Also confirmed the assignment PDF is not present in the inspected repository tree.

- 2026-12-07: Approved Phase 1 scope baseline recorded: COCO contract, single-class bbox detection, category rubric, human-review/negative policy, Playwright + MediaWiki collection, 150-image accounting, licensing/provenance schema, and group-aware splitting. Runtime execution and visual verification remain open as listed above.
