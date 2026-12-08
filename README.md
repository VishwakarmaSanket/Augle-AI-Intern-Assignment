# Industrial Robotic-Arm Detection & Grounded RAG Auditor

> End-to-end computer vision and LLM auditing pipeline: Playwright + Wikimedia Commons image collection, Grounding DINO Tiny zero-shot proposals, human-verified COCO ground truth, a custom from-scratch Residual FPN PyTorch detector, and a deterministic + RAG dataset auditor with a local Groq-powered web assistant (**ProjectIQ**).

![Python](https://img.shields.io/badge/Python-3.11.0-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10.0.84-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.23-FF6F00)
![Tests](https://img.shields.io/badge/pytest-51%20passed-16A34A)

---

## Table of Contents

- [Overview & Architecture](#overview--architecture)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started (Windows / PowerShell)](#getting-started-windows--powershell)
- [Usage & Pipeline Walkthrough](#usage--pipeline-walkthrough)
  - [Phase 1: Automated Collection, Proposals & Human Cleaning](#phase-1-automated-collection-proposals--human-cleaning)
  - [Phase 2: Custom From-Scratch Detector & Architecture Rationale](#phase-2-custom-from-scratch-detector--architecture-rationale)
  - [Phase 3: Offline Auditor CLI & ProjectIQ Web Assistant](#phase-3-offline-auditor-cli--projectiq-web-assistant)
- [Dataset Snapshot & Verified Evaluation Results](#dataset-snapshot--verified-evaluation-results)
- [End-to-End Demo Run (Logged Outputs)](#end-to-end-demo-run-logged-outputs)
- [Automated Test Suite](#automated-test-suite)
- [Limitations & Next Steps](#limitations--next-steps)
- [Documentation & Acknowledgments](#documentation--acknowledgments)

---

## Overview & Architecture

This repository implements a reproducible three-phase ML engineering pipeline for **single-class `industrial_robotic_arm` object detection** while strictly separating unverified model proposals from human-verified ground truth:

```mermaid
flowchart TD
    A["Playwright + Wikimedia Commons + MediaWiki imageinfo"] --> B["collect_and_annotate.py<br/>(150 unique SHA-256 images, D-019 licenses)"]
    B --> C["Grounding DINO Tiny proposals<br/>(annotations/fresh_instances.json)"]
    C --> D["audit_dataset.py<br/>(150 full-res previews, 13 contact sheets, review.csv)"]
    D --> E["Interactive full-res ROI editor<br/>(audit_output/fresh/corrected_boxes.json)"]
    E --> F["clean_coco_dataset.py<br/>(strict human_verified=YES + SHA-256 + license checks)"]
    F --> G["annotations/fresh_instances_cleaned.json<br/>(136 verified images: 121 pos, 15 neg, 183 GT boxes)"]
    G --> H["dataset.py<br/>(OpenCV transforms + 70/15/15 group split)"]
    H --> I["train.py<br/>(From-scratch 5-stage Residual FPN GridDetector)"]
    I --> J["runs/fresh/best_detector.pt<br/>+ evaluation.json + TensorBoard"]
    J --> K["predict.py & visualize_predictions.py"]
    G --> L["llm_auditor.py<br/>(4 deterministic tools + ChromaDB RAG)"]
    J -. "metrics & evaluation" .-> L
    L --> M["ProjectIQ Web App (backend/ + frontend/)<br/>FastAPI + SQLite + Groq tool calling + Markdown editor"]
```

All fresh collection, annotation, cleaning, and training artifacts are strictly isolated from the frozen legacy baseline (`data/images/`, `data/sources.json`, `annotations/instances.json`).

---

## Key Features

- **Provenance-Verified Web Scraping:** Playwright Chromium discovery across Wikimedia Commons categories and `Special:MediaSearch`, enforcing commercial-compatible D-019 license allowlists, SHA-256 deduplication, EXIF normalization, and deterministic `source_group_id` clustering.
- **Zero-Shot Foundation Proposals + Human Verification Gate:** Incremental `IDEA-Research/grounding-dino-tiny` COCO proposals (`[x, y, w, h]`), full-resolution annotated previews, contact sheets, interactive OpenCV ROI editing, and strict `human_verified=YES` export that strips proposal scores and verifies disk SHA-256 hashes.
- **Mathematically Verified OpenCV Preprocessing & Leakage-Free Splits:** Resizing, ImageNet normalization, horizontal flipping, and affine warps in [`dataset.py`](dataset.py) with aligned box clipping and group-aware train/val/test splitting (`source_group_id` + SHA-256).
- **Custom From-Scratch PyTorch Detector:** 5-stage residual CNN + top-down FPN neck (`GridDetector` in [`train.py`](train.py)), trained manually with focal-style objectness BCE + SmoothL1 + GIoU loss, `AdamW`, `ReduceLROnPlateau`, `EarlyStopping`, `weights_only=True` checkpoints, and TensorBoard logging.
- **Deterministic Dataset Auditor & ProjectIQ RAG Assistant:**
  - Offline CLI ([`llm_auditor.py`](llm_auditor.py)) with 4 deterministic Python audit tools (`small_box_audit`, `class_coverage_audit`, `provenance_summary`, `training_metrics_summary`) and ChromaDB + `all-MiniLM-L6-v2` retrieval (with query-sensitive lexical fallback).
  - Local web workbench ([`backend/`](backend/main.py) + [`frontend/`](frontend/index.html)) with persistent SQLite conversations, source-attributed retrieval, OS Credential Manager / `.env` key handling, Groq chat models (defaulting to `openai/gpt-oss-120b`), exclusive **System Overview**, capsule theme toggle, and a live **Markdown renderer & editor**.

---

## Tech Stack

| Layer | Technologies (Pinned in [`requirements.txt`](requirements.txt)) |
|---|---|
| **Data Collection & Proposals** | `playwright==1.49.1`, `requests==2.32.3`, `transformers==4.46.3`, `accelerate==1.1.1`, `Pillow==11.0.0` |
| **Geometry & Custom Detector** | `torch==2.5.1` (CPU-compatible), `opencv-python==4.10.0.84`, `numpy==1.26.4`, `safetensors==0.4.5`, `tensorboard==2.18.0` |
| **Offline RAG & Auditor** | `chromadb==0.5.23`, `sentence-transformers==3.3.1` (`all-MiniLM-L6-v2`) |
| **Assistant Backend & UI** | `fastapi==0.115.6`, `uvicorn==0.34.0`, `keyring==25.6.0`, SQLite, vanilla HTML/CSS/JS (`Geist` & `Geist Mono` typography) |
| **Testing** | `pytest==8.3.4` ([`requirements-dev.txt`](requirements-dev.txt)) |

---

## Project Structure

```text
augle_ai_submission/
├── collect_and_annotate.py    # Playwright scraper, D-019 license/SHA-256 filter & Grounding DINO proposals
├── audit_dataset.py           # Full-res previews, contact sheets, review.csv & interactive ROI editor
├── clean_coco_dataset.py      # Strict human_verified=YES cleaner, provenance/hash checks & report export
├── dataset.py                 # OpenCV transforms, CocoDetectionDataset & group_train_val_test_split
├── train.py                   # From-scratch GridDetector, manual training loop, AP/mAP eval & TensorBoard
├── predict.py                 # Standalone inference CLI mapping predictions back to original resolution
├── visualize_predictions.py   # Renders GT (green) vs predicted (red) overlays on val/test splits
├── llm_auditor.py             # 4 deterministic audit tools & offline ChromaDB/lexical RAG CLI
├── backend/                   # FastAPI app, Groq client, OS keyring/.env store, SQLite & evidence index
├── frontend/                  # ProjectIQ static UI (Chat, Markdown editor, System Overview, theme switch)
├── tests/                     # 51 automated unit & integration tests across all pipeline phases
├── annotations/               # Proposals (fresh_instances.json) & verified GT (fresh_instances_cleaned.json)
├── data/                      # Fresh corpus (data/fresh_images/, data/fresh_sources.json) & frozen legacy
├── audit_output/fresh/        # Review CSV, corrected boxes, previews, contact sheets & cleaning report
├── runs/fresh/                # Best checkpoint, splits manifest, metrics, evaluation & TensorBoard logs
└── docs/                      # Assignment PDF, CHANGELOG.md, AI_ASSISTANT.md & AI_ASSISTANT_GAP_REPORT.md
```

---

## Getting Started (Windows / PowerShell)

### 1. Prerequisites
- Python **3.11** (verified on Windows 11 with `Python 3.11.0`, CPU execution)
- Git

### 2. Clone & Install Dependencies

```powershell
git clone <your-private-repo-url>
cd augle_ai_submission

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m playwright install chromium
```

### 3. Optional Environment Configuration

- **Wikimedia scraping contact header** (required by `collect_and_annotate.py` for polite API usage):
  ```powershell
  $env:AUGLE_CONTACT = "https://github.com/<your-username>/<your-repo>"
  ```
- **Groq API key** (only needed for natural-language synthesis in the ProjectIQ web app; never required by tests or `llm_auditor.py`):
  - Option A: Add `GROQ_API_KEY=gsk_...` to `augle_ai_submission/.env` (see [`.env.example`](.env.example)).
  - Option B: Save your key in the **Groq settings** panel in the web UI (stored in Windows Credential Manager via `keyring`, masked in API responses, never written to SQLite).

---

## Usage & Pipeline Walkthrough

### Phase 1: Automated Collection, Proposals & Human Cleaning

```powershell
# 1. Collect 150 unique D-019 license-verified images via Playwright + MediaWiki
.\.venv\Scripts\python.exe collect_and_annotate.py --limit 150 --skip-model --request-delay 0.5

# 2. Generate Grounding DINO Tiny bounding-box proposals (pseudo-labels)
.\.venv\Scripts\python.exe collect_and_annotate.py --annotate-existing --dino-shortest-edge 512

# 3. Build full-resolution previews, contact sheets, and review.csv
.\.venv\Scripts\python.exe audit_dataset.py

# 4. Visually edit bounding boxes in original pixel coordinates (aspect-preserving display <=1200 px)
.\.venv\Scripts\python.exe audit_dataset.py --edit-image-id 1

# 5. Export strictly human_verified=YES ground truth (strips proposal scores, checks SHA-256 & licenses)
.\.venv\Scripts\python.exe clean_coco_dataset.py --corrected-boxes audit_output/fresh/corrected_boxes.json
```

**Preprocessing Contract ([`dataset.py`](dataset.py)):**
- Stored COCO boxes use `[x, y, width, height]` in original image pixels; converted to `[x_min, y_min, x_max, y_max]` at the dataset boundary.
- Resizing, horizontal flips, and `cv2.warpAffine` transforms transform all four box corners, compute tight axis-aligned bounds, clip to image boundaries, and drop degenerate boxes while keeping labels aligned.

### Phase 2: Custom From-Scratch Detector & Architecture Rationale

```powershell
# Train custom GridDetector on CPU and evaluate held-out validation/test splits
.\.venv\Scripts\python.exe train.py --epochs 25 --batch-size 4 --lr 0.001 --patience 20 --conf-threshold 0.25 --cpu

# Launch TensorBoard (scalars + per-epoch validation prediction grids)
tensorboard --logdir runs/fresh/detector_tensorboard

# Inspect validation/test overlays and run standalone inference
.\.venv\Scripts\python.exe visualize_predictions.py --split test --confidence 0.25 --cpu
.\.venv\Scripts\python.exe predict.py --checkpoint runs/fresh/best_detector.pt --input data/fresh_images/fresh_robot_arm_0019.jpg --output-dir runs/fresh/predictions_single --confidence 0.25 --cpu
```

#### Architectural Justification (`GridDetector` in [`train.py`](train.py))
`GridDetector` is written completely from scratch (`nn.Module`, no pre-trained ResNet/YOLO/Faster R-CNN backbones):

1. **Depth (5 downsampling stages: `/2 -> /4 -> /8 -> /16 -> /32`, widths `32 -> 64 -> 128 -> 192 -> 256`):**
   - Five `MaxPool2d(2)` stages expand the receptive field up to `/32` (`16x16` cells on `512x512` inputs) so global robotic-arm context (base, links, end-effector) is captured, while keeping channel widths compact (`<=256`) to avoid severe overfitting on a small verified dataset and keep CPU training practical (~17 s/epoch).
2. **Kernel Sizes (`3x3` spatial convs + `1x1` projections/head):**
   - `3x3` (`padding=1`) kernels in `ConvBlock`, `ResidualConvBlock`, `fpn_fuse`, and the first head layer learn local edge/joint geometry with minimal parameters compared to `5x5`/`7x7` kernels.
   - `1x1` convolutions in `lat4`/`lat5` align `/16` (`192` ch) and `/32` (`256` ch) features into a shared `128`-channel FPN space without spatial blurring, and the final `1x1` conv outputs `[objectness, cx_offset, cy_offset, w_norm, h_norm]` per grid cell.
3. **Skip Connections (Intra-stage Residual + Top-down FPN Fusion):**
   - Each stage pairs a `ConvBlock` with a two-layer `ResidualConvBlock` (`x + conv2(silu(conv1(x)))`) using `BatchNorm2d` + `SiLU`, stabilizing gradient flow when training from random initialization.
   - Top-down FPN fusion upsamples `lat5(c5)` onto `lat4(c4)` (`stride=16`, giving a **`32x32` prediction grid** on `512x512` inputs) rather than predicting at `/32` (`16x16`), preserving finer localization and keeping `train_grid_collisions = 0` and `val_grid_collisions = 0` on multi-arm scenes.
4. **Loss, Initialization & Optimization:**
   - Objectness logit bias is initialized to `-1.5` (~18% prior) and box size biases to `-1.0` (~27% prior).
   - Manual training loop optimizes weighted focal-style BCE (`2.0 * pos_obj + neg_obj`, `gamma=1.5`) + `5.0 * (SmoothL1(beta=0.08) + 0.5 * GIoU)` using `AdamW(weight_decay=1e-4)`, gradient clipping (`2.0`), `ReduceLROnPlateau(factor=0.5, patience=3)`, and `EarlyStopping`.

### Phase 3: Offline Auditor CLI & ProjectIQ Web Assistant

#### Option A: Offline Deterministic Auditor + ChromaDB RAG CLI
```powershell
.\.venv\Scripts\python.exe llm_auditor.py --query "What are the small-box findings, license breakdown, and best detector evaluation metrics?"
```
| Argument | Default | Purpose |
|---|---|---|
| `--annotations` | `annotations/fresh_instances_cleaned.json` | Verified COCO ground truth |
| `--metrics` | `runs/fresh/detector_metrics.json` | Per-epoch training metrics |
| `--eval` | `runs/fresh/evaluation.json` | Held-out val/test evaluation summary |
| `--sources` | `data/fresh_sources.json` | Provenance & license records |
| `--cleaning-report` | `audit_output/fresh/cleaning_report.json` | Cleaner verification report |
| `--query` | `None` | Natural-language evidence query against ChromaDB |

#### Option B: ProjectIQ Web Application (FastAPI + Groq Tool Calling)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser:
- **AI Workspace:** Chat over persistent SQLite conversations (`backend/conversations.py`) with ChromaDB/lexical source retrieval (`backend/retrieval.py`), active-turn citation pills, and up to 4 bounded, read-only Groq function calls (`small_box_audit`, `class_coverage_audit`, `training_metrics_summary`, `provenance_summary`).
- **Model Selector:** Automatically discovers active chat-capable Groq models (filtering out Whisper/TTS/guard models) with `openai/gpt-oss-120b` selected first by default.
- **Markdown Renderer & Live Editor:** Renders headings, GFM tables, fenced code blocks (with copy buttons), nested lists, blockquotes, and `[file]` citations; includes a **Markdown** live-preview editor on each AI response and **Write / Preview** tabs in the composer.
- **System Overview & Theme Switch:** Dedicated full-width deterministic dashboard (`GET /api/overview`) and light/dark capsule theme toggle.

---

## Dataset Snapshot & Verified Evaluation Results

### Fresh Dataset & Cleaning Metrics

| Metric | Observed Value | Artifact |
|---|---:|---|
| Playwright discovered pages | `450` | [`audit_output/fresh/collection_report.json`](audit_output/fresh/collection_report.json) |
| Collected unique high-res images | `150` (`148` original, `2` thumbnail fallback) | [`data/fresh_sources.json`](data/fresh_sources.json) |
| Unique `source_group_id` series | `109` | [`data/fresh_sources.json`](data/fresh_sources.json) |
| Grounding DINO proposals | `159` boxes across `150` images (`130` with `>=1`, `20` empty) | [`annotations/fresh_instances.json`](annotations/fresh_instances.json) |
| Verified images exported | `136` (`121` positive: `63` `CORRECT_BOX`, `58` `KEEP`; `15` `NEGATIVE`) | [`annotations/fresh_instances_cleaned.json`](annotations/fresh_instances_cleaned.json) |
| Excluded / removed images | `14` (`REMOVE`: CAD diagrams, AGVs/quadrupeds, teach pendants) | [`audit_output/fresh/review.csv`](audit_output/fresh/review.csv) |
| Verified GT bounding boxes | `183` (`industrial_robotic_arm`, `1.346`/img, `empty_image_rate = 0.1103`, `0` `<0.2%` small boxes) | [`annotations/fresh_instances_cleaned.json`](annotations/fresh_instances_cleaned.json) |
| Unreviewed remaining images | `0` (`150 / 150` reviewed: `1`–`12` human, `13`–`150` AI-assisted visual review) | [`audit_output/fresh/review.csv`](audit_output/fresh/review.csv) |
| Cleaning verification failures | `0` (provenance `0`, license `0`, SHA-256 `0`, validation `0`) | [`audit_output/fresh/cleaning_report.json`](audit_output/fresh/cleaning_report.json) |

**D-019 License Breakdown (`150` records):** `CC BY-SA 4.0` (`51`), `CC BY-SA 3.0` (`49`), `Public domain` (`13`), `CC0` (`9`), `CC BY 3.0` (`6`), `CC BY 4.0` (`5`), `CC BY-SA 2.0` (`5`), `CC BY 2.5` (`5`), `CC BY-SA 2.1 jp` (`4`), `CC BY 2.0` (`2`), `CC BY-SA 3.0 de` (`1`).

### Detector Training & Held-Out Split Evaluation (Prior `12`-Image Baseline: `8` Train / `2` Val / `2` Test)

> **Note:** The saved checkpoint and metrics below were produced on the initial `12`-image verified subset prior to expanding [`annotations/fresh_instances_cleaned.json`](annotations/fresh_instances_cleaned.json) to `136` verified images (`183` GT boxes). Re-running `train.py` will train on the full `136`-image dataset.

| Metric | Value | Artifact |
|---|---:|---|
| Epochs completed | `25` (`best_epoch = 23`, `0` grid collisions) | [`runs/fresh/detector_metrics.json`](runs/fresh/detector_metrics.json) |
| Train loss (epoch `1 -> 25`) | `5.90738 -> 1.31193` | [`runs/fresh/detector_metrics.json`](runs/fresh/detector_metrics.json) |
| Val loss (epoch `1 -> best 23 -> 25`) | `4.98970 -> 3.81726 -> 4.27165` | [`runs/fresh/detector_metrics.json`](runs/fresh/detector_metrics.json) |
| Validation (`n=2`, `7` GT, `conf=0.25`) | `AP@0.50 = 0.1588`, `mAP@[.50:.95] = 0.0178`, `P=0.0247`, `R=0.2857`, `F1=0.0455` (`TP=2, FP=79, FN=5`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |
| Held-out Test (`n=2`, `4` GT, `conf=0.25`) | `AP@0.50 = 0.0515`, `mAP@[.50:.95] = 0.0103`, `P=0.0172`, `R=0.2500`, `F1=0.0323` (`TP=1, FP=57, FN=3`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |
| Mean matched IoU (Val / Test) | `0.6029` / `0.5823` (`mean_best_gt_iou`: `0.4775` / `0.4071`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |

---

## End-to-End Demo Run (Logged Outputs)

Actual observed output from running [`llm_auditor.py`](llm_auditor.py) against the verified COCO dataset, provenance metadata, cleaning report, and `runs/fresh` artifacts:

```text
PS E:\Augle.ai\AI engineer\augle_ai_submission> .\.venv\Scripts\python.exe llm_auditor.py --query "What are the small-box findings, license breakdown, and best detector evaluation metrics?"
SCENARIO 1 — Small-box audit
{
  "threshold": 0.002,
  "flagged_count": 0,
  "examples": []
}
SCENARIO 2 — Class coverage / imbalance
{
  "class_counts": {
    "industrial_robotic_arm": 183
  },
  "imbalance_ratio": 1.0,
  "images_without_boxes": 15,
  "empty_image_rate": 0.1103,
  "mean_boxes_per_image": 1.346,
  "note": "Single-class datasets cannot establish inter-class balance; evaluate image-level box density and background-only rate instead."
}
SCENARIO 3 — Provenance & cleaning verification
{
  "source_records": 150,
  "unique_source_groups": 109,
  "licenses": {
    "CC BY-SA 3.0": 49,
    "CC0": 9,
    "CC BY-SA 4.0": 51,
    "CC BY 3.0": 6,
    "Public domain": 13,
    "CC BY-SA 3.0 de": 1,
    "CC BY 4.0": 5,
    "CC BY-SA 2.1 jp": 4,
    "CC BY 2.0": 2,
    "CC BY-SA 2.0": 5,
    "CC BY 2.5": 5
  },
  "download_modes": {
    "original": 148,
    "thumbnail_fallback": 2
  },
  "cleaning_report": {
    "source_images": 150,
    "source_annotations": 159,
    "accepted_positive_images": 121,
    "accepted_negative_images": 15,
    "removed_images": 14,
    "uncertain_images": 0,
    "corrected_images": 63,
    "accepted_annotations": 183,
    "rejected_annotations": 80,
    "dropped_false_positive_proposals": 15,
    "provenance_failures": 0,
    "license_failures": 0,
    "sha256_mismatches": 0,
    "validation_errors": 0,
    "decision_counts": {
      "CORRECT_BOX": 63,
      "KEEP": 58,
      "REMOVE": 14,
      "NEGATIVE": 15
    }
  }
}
SCENARIO 4 — Training & evaluation summary
{
  "epochs_completed": 25,
  "best_epoch": 23,
  "best_val_loss": 3.81726,
  "evaluation": {
    "mean_matched_iou": 0.5823,
    "mean_best_gt_iou": 0.4071,
    "precision_iou50": 0.0172,
    "recall_iou50": 0.25,
    "f1_iou50": 0.0323,
    "ap_50": 0.0515,
    "map_50_95": 0.0103,
    "best_val_loss": 3.81726,
    "best_epoch": 23,
    "train_images": 8,
    "validation_images": 2,
    "test_images": 2,
    "dataset_images": 12,
    "unique_groups": 11
  }
}
RAG ANSWER
 Offline retrieved evidence for review:
Evaluation summary: {"mean_matched_iou": 0.5823, "mean_best_gt_iou": 0.4071, "precision_iou50": 0.0172, "recall_iou50": 0.25, "f1_iou50": 0.0323, "ap_50": 0.0515, "map_50_95": 0.0103, ...}
Class coverage audit: {"class_counts": {"industrial_robotic_arm": 183}, "imbalance_ratio": 1.0, "images_without_boxes": 15, "empty_image_rate": 0.1103, "mean_boxes_per_image": 1.346, ...}
Small-box audit: {"threshold": 0.002, "flagged_count": 0, "examples": []}
Dataset summary: {"image_count": 136, "annotation_count": 183, "annotation_stage": "human_verified_ground_truth", "class_counts": {"industrial_robotic_arm": 183}, "images_without_boxes": 15, ...}
License breakdown and provenance summary: {"source_records": 150, "unique_source_groups": 109, "licenses": {"CC BY-SA 3.0": 49, "CC0": 9, "CC BY-SA 4.0": 51, ...}}
Cleaning verification report: {"source_images": 150, "source_annotations": 159, "accepted_positive_images": 121, "accepted_negative_images": 15, "removed_images": 14, "corrected_images": 63, "accepted_annotations": 183, ...}
```

---

## Automated Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v -rxX
```

Latest observed run: **`51 passed`** across [`tests/`](tests/):
- [`tests/test_collector_contracts.py`](tests/test_collector_contracts.py): Playwright discovery contracts, D-019 license normalization, 25 MB fallback, EXIF/pixel checks, SHA-256 deduplication, and COCO validation.
- [`tests/test_coco_cleaner.py`](tests/test_coco_cleaner.py): Review status enforcement, score stripping, ROI coordinate scaling, provenance/hash checks, and legacy path protection.
- [`tests/test_dataset_transforms.py`](tests/test_dataset_transforms.py): OpenCV resize, affine, horizontal flip, boundary clipping, and positive/negative sample handling.
- [`tests/test_splitting.py`](tests/test_splitting.py): Leakage-free `source_group_id` and SHA-256 group splitting.
- [`tests/test_detector_and_inference.py`](tests/test_detector_and_inference.py): `GridDetector` forward/loss/decode/AP roundtrip, training/resume, visualization, and inference.
- [`tests/test_auditor.py`](tests/test_auditor.py): Deterministic audit calculations, query-sensitive fallback, and clean Chroma telemetry configuration.
- [`tests/test_assistant_backend.py`](tests/test_assistant_backend.py): Evidence index sync/deletion, mocked Groq model discovery/tool-calling/error mapping, `.env` credential loading, SQLite persistence, and frontend UI bindings.

---

## Limitations & Next Steps

1. **Checkpoint Pending Retrain on Expanded Dataset (`136` Verified Images):** All `150` images have now been reviewed (`121` positive, `15` negative, `14` removed; `183` verified boxes in [`annotations/fresh_instances_cleaned.json`](annotations/fresh_instances_cleaned.json)), where IDs `1`–`12` were human-verified and IDs `13`–`150` were AI-assisted visual reviews verified via coordinate-ruler overlays and [`audit_output/fresh/corrected_previews/`](audit_output/fresh/corrected_previews). However, `runs/fresh/best_detector.pt` and `runs/fresh/evaluation.json` still reflect the earlier `12`-image (`8` train / `2` val / `2` test) run (`AP@0.50 = 0.0515`), so re-running `train.py` on the `136`-image dataset is the next step.
2. **Single-Class Dataset:** Only `industrial_robotic_arm` is annotated, so inter-class imbalance reduces to `1.0`; dataset balance is evaluated via box density (`1.346` boxes/image) and empty-image rate (`0.1103` across `15` verified negative images).
3. **Live Groq Verification:** Groq API requests are verified in automated tests with mocked HTTP sessions; run `uvicorn backend.main:app --host 127.0.0.1 --port 8000` locally with your `GROQ_API_KEY` to test live end-to-end tool calling in the browser.

---

## Documentation & Acknowledgments

- [`DECISIONS.md`](DECISIONS.md) — Engineering decisions and evidence register (`D-001`–`D-016`)
- [`docs/INTERVIEW_INDEX.md`](docs/INTERVIEW_INDEX.md) — Complete interview study suite across Phases 1–3 & Q&A bank
- [`docs/AI_ASSISTANT.md`](docs/AI_ASSISTANT.md) — ProjectIQ assistant architecture and credential design
- [`docs/AI_ASSISTANT_GAP_REPORT.md`](docs/AI_ASSISTANT_GAP_REPORT.md) — Assistant gap analysis and implementation limits
- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — Assistant foundation changelog

Built with PyTorch, OpenCV, Hugging Face `transformers` (`IDEA-Research/grounding-dino-tiny`), Playwright, ChromaDB, `sentence-transformers`, FastAPI, and Wikimedia Commons open-licensed media.
