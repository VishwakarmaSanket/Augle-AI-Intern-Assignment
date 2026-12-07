# Augle AI Assignment — Decisions and Evidence Register

**Repository:** `VishwakarmaSanket/augle-ai-ml-engineering-assignment` *(initial drafts referenced `augle-ai-intern-assignment`)*  
**Default branch inspected:** `main`  
**Last inspected:** 7 December 2026  
**Behavioural baseline:** `AGENTS.md` (authoritative collaboration and engineering rules; no separate `BEHAVIOUR.md`)  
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

## 2. Repository baseline — legacy historical snapshot, not yet independently rerun

The following status is reported by the repository README dated 4 December 2026 on the **legacy** 109-image dataset (`data/images/` and `annotations/instances.json`) and is preserved strictly as a historical baseline under D-004, separate from the fresh Playwright collection.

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
**Decision:** Retain COCO JSON as the canonical annotation interchange format and Phase 2 dataset contract unless the assignment requires otherwise.

**Coordinate convention:**
- COCO file: `[x, y, width, height]` in original-image pixels.
- Dataset/model boundary: convert to `[x_min, y_min, x_max, y_max]` where required.
- Do not mix these conventions.

**Strict contract & verification:** Validate schema, IDs, categories, image references, finite coordinates, positive dimensions, `iscrowd: 0`, `area == round(width * height, 2)` computed after rounding `bbox`, and strict image bounds `[0, width] x [0, height]`. Exclude Grounding DINO `"score"` fields from verified cleaned ground-truth exports. `dataset.py` will clip minor boundary rounding tolerances rather than silently dropping valid edge boxes.

### D-002 — One foreground category
**Status:** Approved project decision  
**Decision:** Lock single category `industrial_robotic_arm`, category ID `1`, `supercategory: "industrial_equipment"`.

**Inclusion & exclusion rubric:**
- **Include (`KEEP` / `CORRECT_BOX`):** industrial articulated robotic arms, collaborative robotic arms (cobots), genuine laboratory and research robotic manipulators, and tabletop robotic arms that independently meet the same manipulator definition.
- **Exclude (`REMOVE`):** legged and spider robots without a manipulator arm, standalone prosthetic hands, CAD diagrams/technical drawings/illustrations, non-robotic machinery/unrelated images, and surgical robotic systems unless a clearly identifiable manipulator arm independently meets the category definition.

### D-003 — Grounding DINO boxes are pseudo-labels
**Status:** Approved project decision  
**Decision:** Retain Grounding DINO Tiny for initial bounding-box pseudo-label proposals requiring human review. A model confidence score is not a substitute for visual annotation verification. Scope is locked to single-category 2D bounding-box object detection; do **not** introduce SAM or segmentation masks (consistent with PDF Phase 1 Step 02 *"bounding boxes and/or segmentation masks"*).

### D-004 — Preserve legacy and source artifacts (Fresh Dataset Isolation Policy)
**Status:** Agreed project rule / Approved project decision  
**Decision:** Never overwrite, mix, or delete legacy `data/images/`, `data/sources.json`, or `annotations/instances.json`; preserve them untouched as the legacy historical baseline. Write all new Playwright-based collection, provenance, pseudo-labels, review outputs, cleaned exports, and training artifacts to strictly isolated fresh paths:
- `data/fresh_images/` — fresh collected image corpus
- `data/fresh_sources.json` — 1:1 verifiable provenance ledger for the fresh corpus
- `annotations/fresh_instances.json` — fresh Grounding DINO pseudo-label proposals
- `annotations/fresh_instances_cleaned.json` — human-verified fresh COCO dataset
- `audit_output/fresh/` — fresh contact sheets, review CSV, and cleaning report
- `runs/fresh/` — fresh split manifest, checkpoints, metrics, and TensorBoard logs

Additionally, `collect_and_annotate.py --skip-model` must preserve existing `annotations` and `images` rather than resetting `annotations` to `[]`.

### D-005 — Human review status controls cleaning
**Status:** Approved project decision  
**Decision:** The cleaner requires a verified review CSV and separate corrected-box mapping for `CORRECT_BOX` entries. Do not use a proposed or unreviewed CSV as final human validation. Require full-resolution visual review (not contact-sheet thumbnails alone) for `UNCERTAIN` and `CORRECT_BOX` resolution. Align `audit_dataset.py` exported CSV columns (`proposed_status`, `human_verified`, `reason`) with `clean_coco_dataset.py`, and remove `audit_triage_proposal.csv` as the default `--review-csv`.

### D-006 — Dataset review status, hard negatives, and uncertain samples
**Status:** Approved project decision (legacy snapshot frozen; fresh pipeline rules active)  
Legacy baseline note: README reports 32 KEEP, 6 CORRECT_BOX, 16 UNCERTAIN and 55 REMOVE across the legacy 109-image collection, with 123 annotations in `annotations/instances_bbox_corrected_draft.json`. Under D-004, that legacy snapshot is frozen and not treated as final ground truth.

**Fresh pipeline rules:**
- Target **15–25 verified hard-negative** (`NEGATIVE`) industrial or laboratory scenes containing zero robotic arms and zero bounding-box annotations (using targeted searches if needed; if fewer than 15 valid negatives are available, retain the verified available count and document the limitation).
- Strictly exclude **100%** of `UNCERTAIN` and `REMOVE` images from training and validation. Never classify `UNCERTAIN` images as `NEGATIVE`.

### D-017 — Playwright browser collection and image quality floor
**Status:** Approved project decision  
**Decision:** Implement genuine browser-based discovery using Playwright headless Chromium (actual website navigation, search/category interaction, pagination/scrolling, and image/source-page link extraction), cleanly separated from metadata retrieval, byte download, and validation layers.

**Source flexibility (Stage 2 prerequisite):** Do **not** lock Wikimedia Commons / MediaWiki API as the exclusive collection source. Wikimedia may remain one candidate, but suitable source websites (terms, access restrictions, metadata availability) must be evaluated and confirmed before Stage 2 implementation, and metadata/download mechanisms selected per chosen source. The fresh collection must remain independent of the legacy Wikimedia dataset.

**Collection & engineering quality rules (engineering decisions, not verbatim PDF requirements):**
- Configure `User-Agent` contact via `--contact` or `AUGLE_CONTACT` (a public GitHub repo URL is allowed; never invent or hardcode an email); fail fast before network requests if missing during scraping.
- Support JPEG, PNG, and WebP; prefer original image URLs up to a configurable `25 MB` download limit, falling back to a verified high-resolution thumbnail when oversized, and rejecting any original or fallback failing minimum resolution (`max(W, H) >= 1024`, `min(W, H) >= 512`, configurable). Never silently download low-resolution images.
- Compute `pixel_std` on the **EXIF-corrected RGB image (`uint8`, `0–255`) before normalization** (never on normalized tensors); reject corrupt or blank images (`pixel_std < 5.0`, configurable).
- Enforce SHA-256 content deduplication, HTTP `429`/transient retry backoff, and explicit rejection/fallback logging.

### D-018 — Mandatory assignment image count vs. quality target and stretch target
**Status:** Approved project decision  
**Decision:** Distinguish mandatory assignment requirements from engineering quality targets and stretch targets:
- **Mandatory assignment requirement (PDF Page 1 Step 01):** `downloaded_highres_images >= 150` — successfully downloaded images meeting the high-resolution requirement (`max >= 1024`, `min >= 512`) scraped via Playwright in the fresh collection. Never count discovered URLs, search results, or failed/undersized files toward 150.
- **Engineering quality target:** Maximize unique, human-verified, correctly annotated positive images without lowering quality, licensing, or verification standards.
- **Stretch target (non-mandatory):** `150` unique verified positive images after cleaning. Never claim this 150-positive target is mandated by the PDF.
- **Separate pipeline counters:** Report (1) `playwright_discovered_file_pages`, (2) `downloaded_highres_images`, (3) `license_eligible_images`, (4) `quality_passed_images`, (5) `sha256_unique_images`, and (6) `annotated_human_verified_images` separately.

### D-019 — Licensing and verifiable provenance policy
**Status:** Approved project decision  
**Decision:** Enforce open licensing and complete, unfabricated provenance for the fresh dataset:
- **Allowed licenses:** `CC0`, `Public Domain`, `CC BY`, and `CC BY-SA` (with required attribution).
- **Rejected licenses:** `CC BY-NC`, `Unknown`, and `All Rights Reserved` images.
- **1:1 Provenance ledger (`data/fresh_sources.json`):** Every image in the fresh cleaned dataset must record `file_name`, `sha256`, `source_platform`, `source_url`, `downloaded_url`, `original_url`, `mime_type`, `file_size_bytes`, `fallback_status`, `width`, `height`, `creator` (honestly recorded when unavailable; never fabricated), `license_name`, `license_url`, `attribution_required`, `attribution_text`, `retrieval_date`, `source_group_id`, and `download_status`.
- Exclude any image whose source or license cannot be verified; never infer or fabricate source metadata.

---

## 4. Detector architecture and training

### D-007 — Custom detector rather than pretrained backbone
**Status:** Confirmed PDF requirement & project decision  
The assignment PDF (Page 2, Phase 2 Step 02) explicitly mandates defining a custom CNN architecture (*"do NOT use a pre-built ResNet or similar off-the-shelf backbone"*). Retain the custom from-scratch CNN direction.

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
**Status:** Verified locally (`Python 3.11.0`)  
Project setup is documented for Windows and Python 3.11. Earlier environment notes mentioned Python 3.13.3; local inspection verified `.venv` runs `Python 3.11.0` with `requirements.txt` packages (`torch==2.5.1+cpu`, `playwright==1.49.1` with `chromium-1148`). `requirements-dev.txt` (`pytest==8.3.4`) is tracked for Stage 1 installation.

### D-015 — CPU-safe execution
**Status:** Working environment assumption  
Assume CPU unless a compatible GPU is confirmed. Avoid unconditional CUDA use. Keep experiments small and report runtime/memory expectations.

### D-016 — Preserve reproducibility and leakage-free group splitting
**Status:** Approved project decision  
Use fixed seeds where appropriate, record dependency versions, save configuration and metrics, and keep the best checkpoint plus evaluation outputs. Verify actual implementation rather than assuming reproducibility from a seed alone. Partition train/validation (`80/20`) splits using **group-aware splitting** keyed on `sha256` hashes and verifiable source identifiers (never filename proximity; perceptual similarity only when implemented and validated), persisted to `runs/fresh/split_manifest.json`. Keep pipeline thresholds configurable where practical.

---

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
| Q-001 | Reconcile the PDF's exact image-count requirement with the README's 150-image target. | Prevent false compliance claims. | Closed (D-018: `>=150` downloaded high-res Playwright images mandatory; `150` cleaned positives is stretch target) |
| Q-002 | Inspect current local data and reconcile repository README counts with actual files. | GitHub may not reflect uncommitted local work. | Closed — baseline snapshot reconciled (`109` raw files, `105` SHA-256-unique, `4` dup pairs, `1` black image `0034`, `34` unique confirmed positives / `38` pre-dedup, `16` uncertain, `55` remove, `4/109` `sources.json`); baseline figures superseded by fresh collection (D-004) |
| Q-003 | Visually verify six corrected-box cases and resolve 16 uncertain images. | Prevent noisy labels from contaminating training. | Closed for frozen legacy snapshot (D-004); full-res review rule active for fresh collection (D-005, D-006) |
| Q-004 | Generate and validate a separate cleaned COCO export. | Current training baseline used original annotations. | Open (Stage 4 action for `annotations/fresh_instances_cleaned.json`) |
| Q-005 | Inspect current detector target assignment, grid size, collisions, decoding, NMS and evaluation code. | Understand limitations before choosing whether to improve or replace it. | Open (Stage 5 / Phase 2 action item) |
| Q-006 | Confirm the exact Phase 2 model task and constraints in the PDF. | Avoid implementing a task not requested. | Closed (PDF confirms custom CNN from scratch for COCO 2D bounding-box detection; D-002, D-003, D-007) |
| Q-007 | Validate Phase 3 retrieval and Gemini flow end-to-end, including fallback behavior. | Distinguish implemented code from verified behavior. | Open (Stage 6 / Phase 3 action item) |
| Q-008 | Confirm local Python version and dependency compatibility. | README says Python 3.11; earlier environment notes mentioned 3.13.3. | Closed for Python (`3.11.0` verified in `.venv`); `pytest` (`requirements-dev.txt`) installing in Stage 1 |
| Q-009 | Inspect source metadata, duplicate groups and image licenses/attribution. | Dataset provenance and leakage control. | Closed for legacy snapshot — legacy dataset frozen with its existing provenance limitations (`4` dup pairs, unverified missing licenses/sources); fresh collection enforces D-017 and D-019 |
| Q-010 | Reconcile provenance metadata: `data/sources.json` currently has only 4 records while the repository contains 109 image files. | Attribution and traceability are incomplete unless additional provenance exists elsewhere. | Closed for legacy snapshot — legacy `data/sources.json` frozen with its incomplete records (never inferred or fabricated); fresh collection enforces 1:1 `data/fresh_sources.json` per D-019 |
| Q-011 | Handle four exact duplicate image-file groups detected by identical Git blob hashes: 0001/0012, 0002/0020, 0003/0021 and 0004/0024. | Duplicate images can distort counts and cause train/validation leakage. Determine whether these represent accidental duplicate downloads and group/remove only after checking their metadata and review decisions. | Closed for legacy snapshot (`0002`/`0020` baseline leak confirmed); fresh pipeline enforces SHA-256 dedup & group-aware split (D-016, D-017) |
| Q-012 | Fix or explicitly override the cleaner's default review CSV before using it. | `clean_coco_dataset.py` defaults to `audit_triage_proposal.csv`, whose rows are unverified and whose `KEEP_REVIEW` status is not in the cleaner's allowed status set. A default invocation will fail validation. The documented README example explicitly passes `audit_reviewed_confirmed.csv`, but corrected-box mapping is still needed. | Open (Policy resolved by D-005; code update in Stage 4) |
| Q-013 | Make the original assignment PDF available in the Antigravity/Codex workspace (for example, under a local `docs/` folder) or attach it directly to the agent session. | The inspected GitHub repository tree does not contain the assignment PDF. The agents cannot compare plans to a PDF they cannot access. Keep the PDF private/local if it should not be committed. | Closed (`docs/Augle_AI_AI_Intern_Assignment.pdf` present and verified) |

---

## 9. Change log

- 2026-12-07: Initial register drafted from inspection of the public GitHub repository's `main` branch, README and selected implementation/data files. Historical runtime claims are explicitly marked as README-reported pending local reproduction.
- 2026-12-07: Verified the two review CSVs (109 rows each): confirmed file has all rows marked YES; triage proposal has all rows marked NO. Verified 109 image files and found four exact duplicate pairs by identical Git blob SHA. Verified only four source metadata records currently exist.
- 2026-12-07: Identified that the cleaner's default CSV is the unverified triage proposal and that its `KEEP_REVIEW` values are not accepted by the cleaner. Also confirmed the assignment PDF is not present in the inspected repository tree.
- 2026-12-07: Reconciled `DECISIONS.md` with approved Phase 1 baseline (`D-001`–`D-019`, `Q-001`–`Q-013`): aligned repo identity to `VishwakarmaSanket/augle-ai-ml-engineering-assignment`, confirmed `AGENTS.md` as behavioural baseline, recorded fresh dataset isolation (`data/fresh_images/`, `data/fresh_sources.json`, `annotations/fresh_instances.json`, `annotations/fresh_instances_cleaned.json`, `audit_output/fresh/`, `runs/fresh/`), froze legacy 109-image dataset with its existing provenance limitations, preserved Stage 2 source flexibility under Playwright discovery, and codified the `downloaded_highres_images >= 150` counter and `uint8` EXIF-corrected `pixel_std` checks.
