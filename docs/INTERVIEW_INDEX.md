# Interview Preparation Index — Augle AI Engineering Assignment

> **Purpose:** Complete, evidence-grounded study guide for explaining the architecture, math, trade-offs, verification, and limitations of this project in an AI/ML engineering interview.

---

## Study Map (`docs/`)

| Guide | Focus Area | Primary Code Modules Covered |
|---|---|---|
| [`INTERVIEW_INDEX.md`](INTERVIEW_INDEX.md) *(this file)* | Elevator pitches, end-to-end flow, key numbers cheat sheet | Whole repository |
| [`INTERVIEW_PHASE1_DATA_AND_CURATION.md`](INTERVIEW_PHASE1_DATA_AND_CURATION.md) | Playwright scraping, licenses, Grounding DINO, human review & cleaning | [`collect_and_annotate.py`](../collect_and_annotate.py), [`audit_dataset.py`](../audit_dataset.py), [`clean_coco_dataset.py`](../clean_coco_dataset.py) |
| [`INTERVIEW_GEOMETRY_AND_SPLITTING.md`](INTERVIEW_GEOMETRY_AND_SPLITTING.md) | OpenCV box transforms, affine corner math, DataLoader, Union-Find group split | [`dataset.py`](../dataset.py) |
| [`INTERVIEW_PHASE2_DETECTOR_AND_TRAINING.md`](INTERVIEW_PHASE2_DETECTOR_AND_TRAINING.md) | Custom `GridDetector`, loss design, NMS, AP/mAP eval, TensorBoard, inference | [`train.py`](../train.py), [`predict.py`](../predict.py), [`visualize_predictions.py`](../visualize_predictions.py) |
| [`INTERVIEW_PHASE3_RAG_AND_ASSISTANT.md`](INTERVIEW_PHASE3_RAG_AND_ASSISTANT.md) | Deterministic tools, ChromaDB RAG, ProjectIQ FastAPI + Groq + Markdown UI | [`llm_auditor.py`](../llm_auditor.py), [`backend/`](../backend/main.py), [`frontend/`](../frontend/index.html) |
| [`INTERVIEW_QA_BANK.md`](INTERVIEW_QA_BANK.md) | 25+ high-probability technical & behavioral interview questions with answers | All phases + engineering decisions |

Supporting project references:
- [`README.md`](../README.md) — Setup, commands, architecture justification, and logged demo outputs
- [`DECISIONS.md`](../DECISIONS.md) — Evidence register (`D-001` through `D-016`)
- [`AI_ASSISTANT.md`](AI_ASSISTANT.md) & [`AI_ASSISTANT_GAP_REPORT.md`](AI_ASSISTANT_GAP_REPORT.md) — Assistant architecture and gap audit

---

## 90-Second Elevator Pitch (How to Introduce the Project)

> "I built an end-to-end computer-vision and dataset-auditing pipeline for **industrial robotic-arm detection** across three phases:
>
> 1. **Automated Collection & Grounding DINO Proposals:** I used Playwright headless Chromium and the Wikimedia Commons `imageinfo` API to collect **150 unique, commercially-eligible images** (`109` distinct `source_group_id` series) with full SHA-256 deduplication and license provenance, then generated **159 zero-shot bounding-box proposals** using `IDEA-Research/grounding-dino-tiny`. Because model proposals are pseudo-labels rather than ground truth, I built a full-resolution visual audit & ROI correction workflow and a strict cleaner that only accepts `human_verified=YES` rows and strips proposal confidence scores.
> 2. **Custom From-Scratch PyTorch Detector:** Without using any pretrained backbone, I built `GridDetector`—a 5-stage residual CNN with a top-down FPN neck predicting on a `32x32` stride-16 grid—trained manually with balanced focal-style objectness BCE + SmoothL1 + GIoU loss, group-aware Union-Find splitting (`source_group_id` + SHA-256) to prevent data leakage, TensorBoard logging, and COCO-style `AP@0.50` / `mAP@[0.50:0.95]` evaluation.
> 3. **Deterministic + RAG Data Auditor:** To avoid LLM hallucination on numerical facts, exact statistics (small-box audit, class coverage, license breakdown, and training/eval summaries) are computed deterministically in `llm_auditor.py`, indexed into a persistent ChromaDB vector store (`all-MiniLM-L6-v2`) with a query-sensitive lexical fallback, and surfaced in both an offline CLI and **ProjectIQ**—a FastAPI + SQLite + Groq tool-calling web workbench with a live Markdown renderer/editor."

---

## End-to-End Data Flow

```text
Playwright Chromium (Commons categories + Special:MediaSearch)
  └─► MediaWiki imageinfo API + D-019 license check + EXIF/pixel_std + SHA-256 dedup
        └─► data/fresh_images/ (150 files) + data/fresh_sources.json (150 provenance records)
              └─► Grounding DINO Tiny -> annotations/fresh_instances.json (150 imgs, 159 proposal boxes)
                    └─► audit_dataset.py -> full_res_previews/ + contact_sheets/ + review.csv + corrected_boxes.json
                          └─► clean_coco_dataset.py (human_verified=YES, SHA-256 + license check, strips 'score')
                                └─► annotations/fresh_instances_cleaned.json (12 verified imgs, 27 GT boxes)
                                      ├─► dataset.py (OpenCV transforms + Union-Find 70/15/15 split)
                                      │     └─► train.py -> runs/fresh/best_detector.pt + evaluation.json + TensorBoard
                                      │           └─► predict.py & visualize_predictions.py
                                      └─► llm_auditor.py + backend/ (ChromaDB RAG + 4 deterministic tools + Groq UI)
```

---

## Key Numbers Cheat Sheet (Verified Facts Only)

Memorize these exact figures so you never guess in an interview:

| Category | Exact Verified Numbers |
|---|---|
| **Collection** | `450` file pages discovered -> `150` unique images saved (`148` original, `2` thumbnail fallback), `109` unique `source_group_id` series |
| **Licenses (D-019)** | `11` commercial-safe licenses across `150` images (top: `CC BY-SA 4.0` = `51`, `CC BY-SA 3.0` = `49`, `Public domain` = `13`, `CC0` = `9`) |
| **Proposals** | `159` boxes across `150` images (`130` images with `>=1` box, `20` images with `0` boxes) in `annotations/fresh_instances.json` |
| **Human Verification** | `12` verified positive images (`9` `CORRECT_BOX`, `3` `KEEP`) -> `27` GT boxes (`2.25` boxes/img, `0` `<0.2%` small boxes); `138` unreviewed (`UNCERTAIN`, `human_verified=NO`) |
| **Splitting** | `12` verified images across `11` unique groups -> `8` train / `2` val / `2` test (`0` group/SHA-256 leakage, `0` grid collisions) |
| **Training (`GridDetector`)** | `512x512` input -> `32x32` grid (`stride=16`), `25` epochs (`best_epoch=23`), `train_loss: 5.90738 -> 1.31193`, `best_val_loss: 3.81726` |
| **Evaluation (`conf=0.25`)** | Val: `AP@0.50=0.1588`, `mAP@[.50:.95]=0.0178`, `mean_matched_iou=0.6029`; Test: `AP@0.50=0.0515`, `mAP@[.50:.95]=0.0103`, `mean_matched_iou=0.5823` |
| **Tests** | `51 passed` via `.\.venv\Scripts\python.exe -m pytest -v -rxX` (including mocked Groq, mocked keyring, Chroma telemetry, OpenCV geometry, splits, and end-to-end training) |

---

## Core Engineering Themes to Emphasize

1. **Honesty & Data Hygiene First:** Pseudo-labels are never treated as ground truth (`score` is stripped on clean export; unverified rows are rejected). Low test `AP@0.50` (`0.0515`) is explained transparently via the `8`-image verified training subset rather than hidden.
2. **Mathematical Precision in CV:** Four-corner homogeneous affine box transformation, pixel-boundary clipping with aligned label masks, consistent coordinate scaling (`[x, y, w, h]` COCO vs `[x1, y1, x2, y2]` internal), and original-resolution inverse mapping in both the ROI editor and `predict.py`.
3. **Zero-Leakage Discipline:** Deduplication uses SHA-256 bytes, while splitting uses Union-Find over both `source_group_id` and `sha256` so series photos from the same camera/upload sequence never span train and test.
4. **Deterministic Grounding Over Pure LLM Prose:** Exact calculations come from deterministic Python functions; LLMs synthesize and explain retrieved/tool evidence with file citations.
