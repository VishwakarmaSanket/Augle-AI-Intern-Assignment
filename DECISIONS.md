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
- Auditing COCO data and training metrics with deterministic Python tools and optional retrieval-backed Groq explanations in the local assistant.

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
| Retrieval/LLM | Persistent evidence index + optional backend-only Groq path exists; live end-to-end run not recorded as verified |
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
**Status:** Existing implementation  
**Decision:** Retain COCO JSON as the canonical annotation interchange format unless the assignment requires otherwise.

**Coordinate convention:**
- COCO file: `[x, y, width, height]` in original-image pixels.
- Dataset/model boundary: convert to `[x_min, y_min, x_max, y_max]` where required.
- Do not mix these conventions.

**Verification:** Validate schema, IDs, categories, image references, finite coordinates, positive dimensions and image bounds.

### D-002 — One foreground category
**Status:** Existing implementation  
**Decision:** Current category is `industrial_robotic_arm`, category ID 1.

**Important:** The README says intended scope includes industrial robotic arms, collaborative robotic arms (cobots), and laboratory robotic arms. Confirm that this broad semantic grouping is acceptable and consistently annotated.

### D-003 — Grounding DINO boxes are pseudo-labels
**Status:** Existing implementation  
**Decision:** Treat Grounding DINO outputs as proposals that require human review. A model confidence score is not a substitute for visual annotation verification.

### D-004 — Preserve source artifacts
**Status:** Agreed project rule  
**Decision:** Never overwrite the original `annotations/instances.json` or source images during cleanup. Write cleaned datasets and reports to new paths.

### D-005 — Human review status controls cleaning
**Status:** Cleaner implementation  
**Decision:** The cleaner requires a verified review CSV and separate corrected-box mapping for `CORRECT_BOX` entries. Do not use a proposed or unreviewed CSV as final human validation.

### D-006 — Dataset review status is not final ground truth until visually reconciled
**Status:** Open validation item  
README reports 32 KEEP, 6 CORRECT_BOX, 16 UNCERTAIN and 55 REMOVE across the reviewed 109-image collection. The corrected-box draft contains 123 annotations across 109 images (compared with 118 in the original), but six images still need visual verification. Do not treat these counts as a final cleaned dataset.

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

### D-012 — Assistant retrieval and provider boundary
**Status:** Implemented foundation; live Groq verification outstanding
`llm_auditor.py` is retained for deterministic/offline evidence tools only. The application owns one LLM-provider path: backend-only Groq, with an OS credential-store boundary, dynamic model discovery, persistent evidence metadata, change/deletion handling and source references. Chroma embeddings remain optional; a query-sensitive lexical fallback is used when embeddings are unavailable. Do not claim a live Groq answer or semantic retrieval run until it is observed with a real configured key.

### D-013 — Single-class imbalance interpretation
**Status:** Existing code note / methodological constraint  
With one foreground category, inter-class imbalance is not meaningful. Use image-level coverage, empty-image frequency, number of boxes per image and box-size distributions instead.

---

## 6. Environment and reproducibility

### D-014 — Windows development environment
**Status:** Reported in README  
Project setup is documented for Windows and Python 3.11. README pins several dependencies. Earlier environment notes mentioned Python 3.13.3; reconcile with the actual local virtual environment before changing dependencies.

### D-015 — CPU-safe execution
**Status:** Working environment assumption  
Assume CPU unless a compatible GPU is confirmed. Avoid unconditional CUDA use. Keep experiments small and report runtime/memory expectations.

### D-016 — Preserve reproducibility
Use fixed seeds where appropriate, record dependency versions, save configuration and metrics, and keep the best checkpoint plus evaluation outputs. Verify actual implementation rather than assuming reproducibility from a seed alone.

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
| Q-001 | Reconcile the PDF's exact image-count requirement with the README's 150-image target. | Prevent false compliance claims. | Open |
| Q-002 | Inspect current local data and reconcile repository README counts with actual files. | GitHub may not reflect uncommitted local work. | Open |
| Q-003 | Visually verify six corrected-box cases and resolve 16 uncertain images. | Prevent noisy labels from contaminating training. | Open |
| Q-004 | Generate and validate a separate cleaned COCO export. | Current training baseline used original annotations. | Open |
| Q-005 | Inspect current detector target assignment, grid size, collisions, decoding, NMS and evaluation code. | Understand limitations before choosing whether to improve or replace it. | Open |
| Q-006 | Confirm the exact Phase 2 model task and constraints in the PDF. | Avoid implementing a task not requested. | Open |
| Q-007 | Validate the Groq assistant with a real locally configured key, including model discovery, source citations and restart persistence. | Distinguish mocked coverage from a live provider run. | Open |
| Q-008 | Confirm local Python version and dependency compatibility. | README says Python 3.11; earlier environment notes mentioned 3.13.3. | Open |
| Q-009 | Inspect source metadata, duplicate groups and image licenses/attribution. | Dataset provenance and leakage control. | Partially inspected |
| Q-010 | Reconcile provenance metadata: `data/sources.json` currently has only 4 records while the repository contains 109 image files. | Attribution and traceability are incomplete unless additional provenance exists elsewhere. | Open |
| Q-011 | Handle four exact duplicate image-file groups detected by identical Git blob hashes: 0001/0012, 0002/0020, 0003/0021 and 0004/0024. | Duplicate images can distort counts and cause train/validation leakage. Determine whether these represent accidental duplicate downloads and group/remove only after checking their metadata and review decisions. | Open |
| Q-012 | Fix or explicitly override the cleaner's default review CSV before using it. | `clean_coco_dataset.py` defaults to `audit_triage_proposal.csv`, whose rows are unverified and whose `KEEP_REVIEW` status is not in the cleaner's allowed status set. A default invocation will fail validation. The documented README example explicitly passes `audit_reviewed_confirmed.csv`, but corrected-box mapping is still needed. | Open |
| Q-013 | Inspect the local original assignment PDF with a reproducible text-extraction tool. | The PDF is now present under `docs/`, but this environment lacked a PDF extractor during the assistant audit. | Open |

---

## 9. Change log

- 2026-12-07: Initial register drafted from inspection of the public GitHub repository's `main` branch, README and selected implementation/data files. Historical runtime claims are explicitly marked as README-reported pending local reproduction.
- 2026-12-07: Verified the two review CSVs (109 rows each): confirmed file has all rows marked YES; triage proposal has all rows marked NO. Verified 109 image files and found four exact duplicate pairs by identical Git blob SHA. Verified only four source metadata records currently exist.
- 2026-12-07: Identified that the cleaner's default CSV is the unverified triage proposal and that its `KEEP_REVIEW` values are not accepted by the cleaner. Also confirmed the assignment PDF is not present in the inspected repository tree.
- 2026-12-07: Added the grounded Groq assistant foundation. Gemini synthesis was removed from the CLI auditor to avoid duplicate, unverified provider paths; live Groq validation remains an open evidence item.
