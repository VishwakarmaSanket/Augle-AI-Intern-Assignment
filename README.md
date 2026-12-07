# Industrial Robotic-Arm Detection Pipeline (Augle AI Assignment)

An end-to-end, reproducible computer-vision pipeline for collecting commercial-license-verified industrial robotic-arm images via Playwright + Wikimedia Commons, generating Grounding DINO Tiny bounding-box proposals, conducting full-resolution human verification and coordinate correction, training a custom from-scratch residual FPN PyTorch detector with leakage-free group-aware splitting, running standalone inference, and auditing dataset quality with deterministic Python tools + local RAG.

---

## Architecture Overview

```mermaid
flowchart TD
    A["Playwright + Wikimedia Commons + MediaWiki imageinfo"] --> B["collect_and_annotate.py (150 unique SHA-256 images, D-019 licenses)"]
    B --> C["Grounding DINO Tiny proposals (annotations/fresh_instances.json)"]
    C --> D["audit_dataset.py (150 full-res previews, 13 contact sheets, review.csv)"]
    D --> E["Interactive box correction (audit_output/fresh/corrected_boxes.json)"]
    E --> F["clean_coco_dataset.py (strict human_verified=YES + SHA-256 + license verification)"]
    F --> G["annotations/fresh_instances_cleaned.json (12 verified images, 27 GT boxes)"]
    G --> H["dataset.py (OpenCV transforms + group_train_val_test_split 70/15/15)"]
    H --> I["train.py (From-scratch 5-stage Residual FPN GridDetector, 32x32 grid)"]
    I --> J["runs/fresh/best_detector.pt + evaluation.json + TensorBoard"]
    J --> K["predict.py & visualize_predictions.py"]
    G --> L["llm_auditor.py (4 deterministic audit tools + offline evidence retrieval)"]
    J -. "metrics & evaluation" .-> L
```

---

## Implemented Modules

| Script / Module | Purpose |
|---|---|
| [`collect_and_annotate.py`](collect_and_annotate.py) | Playwright Chromium category & `Special:MediaSearch` discovery, MediaWiki `imageinfo` metadata, D-019 license filter, 25 MB limit / thumbnail fallback, EXIF & pixel-std quality check, SHA-256 dedup, deterministic `source_group_id`, incremental Grounding DINO proposals |
| [`audit_dataset.py`](audit_dataset.py) | Renders full-res annotated previews, contact sheets, and `review.csv` (preserving prior `human_verified=YES` rows); provides CLI & aspect-preserving interactive OpenCV ROI editor (`max_display_dim=1200`) writing original pixel coordinates to `corrected_boxes.json` |
| [`clean_coco_dataset.py`](clean_coco_dataset.py) | Refuses unverified rows (`human_verified != YES`), validates boxes & categories, strips `"score"`, verifies 1:1 provenance, disk SHA-256, duplicate hashes, and D-019 licenses; exports verified COCO ground truth & `cleaning_report.json` |
| [`dataset.py`](dataset.py) | OpenCV geometry transforms (`coco_xywh_to_xyxy`, `clip_boxes`, `resize_image_and_boxes`, `affine_image_and_boxes`, horizontal flip), `CocoDetectionDataset`, `group_train_val_split`, `group_train_val_test_split`, `save_split_manifest` |
| [`train.py`](train.py) | From-scratch `GridDetector` (5-stage `ConvBlock` + `ResidualConvBlock` + FPN stride-16 fusion -> `32x32` grid on `512x512`), focal-weighted BCE + SmoothL1 + GIoU loss, AdamW, `ReduceLROnPlateau`, `EarlyStopping`, checkpoint resume (`weights_only=True`), TensorBoard scalars & epoch image grids, `AP@0.50` / `mAP@[0.50:0.95]` / `F1` |
| [`predict.py`](predict.py) | Standalone inference CLI loading `best_detector.pt` (`weights_only=True`) on single images or directories, mapping boxes back to original image pixel dimensions and saving annotated images + `predictions.json` |
| [`visualize_predictions.py`](visualize_predictions.py) | Visualizes GT (green) vs predicted (red) boxes on group-aware `val` / `test` splits (`runs/fresh/splits.json`) |
| [`llm_auditor.py`](llm_auditor.py) | Four offline deterministic tools (`tool_small_boxes`, `tool_class_imbalance`, `tool_provenance_summary`, `tool_training_summary`) and offline evidence retrieval; Groq synthesis belongs only to the assistant backend |
| [`preview_annotations.py`](preview_annotations.py) / [`create_contact_sheet.py`](create_contact_sheet.py) | Clean CLI utilities with `__main__` guards for quick visual inspection |

---

## Installation (Windows / Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m playwright install chromium
```

- Verified environment: `Python 3.11.0`, `torch 2.5.1+cpu`, `transformers 4.46.3`, `playwright 1.49.1`, `opencv-python 4.10.0.84`, `Pillow 11.0.0`, `chromadb 0.5.23`, `sentence-transformers 3.3.1`, `tensorboard 2.18.0`, `pytest 8.3.4`.
- Groq is optional and configured through the local assistant settings or deployment-owned `GROQ_API_KEY`; the CLI auditor never sends evidence to an LLM.

---

## Dataset Statistics & Workflow

All fresh pipeline outputs are strictly isolated from the frozen legacy baseline (`data/images/`, `data/sources.json`, `annotations/instances.json`, which contain 109 legacy images and remain untouched).

### Fresh Dataset Snapshot

| Metric | Count / Value | Artifact |
|---|---:|---|
| Playwright discovered file pages | `450` | [`audit_output/fresh/collection_report.json`](audit_output/fresh/collection_report.json) |
| Collected unique high-resolution images | `150` | `data/fresh_images/` |
| Verified D-019 provenance records | `150` (`148` original, `2` high-res thumb fallback) | [`data/fresh_sources.json`](data/fresh_sources.json) |
| Unique `source_group_id` series | `109` | [`data/fresh_sources.json`](data/fresh_sources.json) |
| Proposal annotations generated | `159` boxes across `150` images (`130` with `>=1` box, `20` with `0` boxes) | [`annotations/fresh_instances.json`](annotations/fresh_instances.json) |
| Human-verified images in cleaned ground truth | `12` verified positive (`3 KEEP`, `9 CORRECT_BOX`), `0` verified negative | [`annotations/fresh_instances_cleaned.json`](annotations/fresh_instances_cleaned.json) |
| Human-verified bounding boxes (`industrial_robotic_arm`) | `27` (`2.25` boxes/image, `0` tiny `<0.2%` boxes) | [`annotations/fresh_instances_cleaned.json`](annotations/fresh_instances_cleaned.json) |
| Unreviewed newly collected images | `138` (`proposed_status=UNCERTAIN`, `human_verified=NO`) | [`audit_output/fresh/review.csv`](audit_output/fresh/review.csv) |
| Cleaning verification failures | `0` (provenance `0`, license `0`, SHA-256 `0`, validation `0`) | [`audit_output/fresh/cleaning_report.json`](audit_output/fresh/cleaning_report.json) |

License distribution across the 150 fresh provenance records: `CC BY-SA 4.0` (`51`), `CC BY-SA 3.0` (`49`), `Public domain` (`13`), `CC0` (`9`), `CC BY 3.0` (`6`), `CC BY 4.0` (`5`), `CC BY-SA 2.0` (`5`), `CC BY 2.5` (`5`), `CC BY-SA 2.1 jp` (`4`), `CC BY 2.0` (`2`), `CC BY-SA 3.0 de` (`1`).

---

## Reproducible Pipeline Commands

### 1. Collect Fresh Images & Generate Proposals

```powershell
$env:AUGLE_CONTACT = "https://github.com/VishwakarmaSanket/augle-ai-ml-engineering-assignment"
.\.venv\Scripts\python.exe collect_and_annotate.py --limit 150 --skip-model --request-delay 0.5
.\.venv\Scripts\python.exe collect_and_annotate.py --annotate-existing --dino-shortest-edge 512
```

### 2. Generate Review Package, Edit Boxes, and Clean Verified Ground Truth

```powershell
.\.venv\Scripts\python.exe audit_dataset.py
# Interactive full-resolution box correction (scaled to max 1200 px display, saved in original coords):
.\.venv\Scripts\python.exe audit_dataset.py --edit-image-id 1
# Export verified ground truth (auto-detects audit_output/fresh/corrected_boxes.json):
.\.venv\Scripts\python.exe clean_coco_dataset.py --corrected-boxes audit_output/fresh/corrected_boxes.json
```

### 3. Train & Evaluate Custom From-Scratch FPN Detector

```powershell
.\.venv\Scripts\python.exe train.py --epochs 25 --batch-size 4 --lr 0.001 --patience 20 --conf-threshold 0.25 --cpu
tensorboard --logdir runs/fresh/detector_tensorboard
```

#### Custom Model Architecture (`GridDetector`, built from scratch)
- **Backbone:** 5 downsampling stages (`ConvBlock` + `ResidualConvBlock`, channel widths `32 -> 64 -> 128 -> 192 -> 256` with `SiLU` + `BatchNorm2d`), reaching `/16` and `/32` spatial strides.
- **FPN Neck & Head:** Lateral `1x1` projections (`128` ch) fusing upsampled `/32` context onto `/16` spatial features (`32x32` grid on `512x512` inputs) with `Dropout2d(0.1)`. Objectness bias is `-1.5` (~18% prior) and box-size biases are `-1.0` (~27% prior).
- **Loss & Optimization:** Balanced positive/negative focal BCE (`2.0 * pos_obj + neg_obj`, `gamma=1.5`) + `5.0 * (SmoothL1(beta=0.08) + 0.5 * GIoU)` box loss, `AdamW(weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, gradient clipping (`2.0`), `EarlyStopping`.

#### Actual Verified Training & Evaluation Results (CPU)
Trained strictly on the **12 human-verified images** (`27` verified bounding boxes across `11` unique source groups; zero-leakage group split `8 train / 2 val / 2 test`, `0` grid-cell collisions):

| Metric | Value | Artifact |
|---|---:|---|
| Epochs executed | `25` (`best_epoch = 23`) | [`runs/fresh/detector_metrics.json`](runs/fresh/detector_metrics.json) |
| Initial -> final `train_loss` | `5.90738` -> `1.31193` | [`runs/fresh/detector_metrics.json`](runs/fresh/detector_metrics.json) |
| Initial -> best `val_loss` | `4.98970` -> `3.81726` (ep 23) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |
| Validation `AP@0.50` / `mAP@[0.50:0.95]` (`n=2`, `7` GT, `conf=0.25`) | `0.1588` / `0.0178` (`mean_matched_iou=0.6029`, `mean_best_gt_iou=0.4775`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |
| Validation P / R / F1 (`conf=0.25, IoU=0.50`) | `0.0247` / `0.2857` / `0.0455` (`TP=2, FP=79, FN=5`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |
| Held-out Test `AP@0.50` / `mAP@[0.50:0.95]` (`n=2`, `4` GT) | `0.0515` / `0.0103` (`mean_matched_iou=0.5823`, `mean_best_gt_iou=0.4071`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |
| Held-out Test P / R / F1 (`conf=0.25, IoU=0.50`) | `0.0172` / `0.2500` / `0.0323` (`TP=1, FP=57, FN=3`) | [`runs/fresh/evaluation.json`](runs/fresh/evaluation.json) |

### 4. Inference & Split Visualizations

```powershell
.\.venv\Scripts\python.exe visualize_predictions.py --split test --confidence 0.25 --cpu
.\.venv\Scripts\python.exe visualize_predictions.py --split val --confidence 0.25 --cpu
.\.venv\Scripts\python.exe predict.py --checkpoint runs/fresh/best_detector.pt --input <image_or_dir> --output-dir runs/fresh/predictions --confidence 0.25 --cpu
```

Verified outputs generated across all four inference scenarios (`conf=0.25`):
- **Single unseen image (`fresh_robot_arm_0019.jpg`):** `12` detections mapped to `1200x600` (`runs/fresh/predictions_single/predictions.json`).
- **Directory of 6 unseen images (`0013`–`0018.jpg`):** `70` total detections (`runs/fresh/predictions/predictions.json`).
- **Multi-arm image (`fresh_robot_arm_0009.jpg`):** `81` detections (`runs/fresh/predictions_multi_arm/predictions.json`).
- **Negative / zero-arm image (`empty_background.jpg`):** `0` detections (`runs/fresh/predictions_negative/predictions.json`).
- **Group-split validation/test overlays:** Saved in `runs/fresh/diagnostics/` (`test_01_id_4.jpg`: `1` GT / `11` pred; `test_02_id_5.jpg`: `3` GT / `47` pred; `val_01_id_7.jpg`: `3` GT / `29` pred; `val_02_id_10.jpg`: `4` GT / `52` pred).

### 5. Dataset Quality Auditor (Offline Tools & RAG)

```powershell
.\.venv\Scripts\python.exe llm_auditor.py --query "What are the small-box findings, license breakdown, and best detector evaluation metrics?"
```

### 6. Grounded Project Assistant (Groq, optional)

The repository now includes a local FastAPI application with a real browser chat interface, persistent SQLite conversation history, source-attributed evidence retrieval, optional backend-only Groq synthesis, and read-only Groq function calls to the deterministic COCO/metrics/provenance auditor tools. It does not modify datasets or model artifacts.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`, save a Groq key in **Groq settings**, and select a model fetched from Groq's live model-list endpoint. The key is stored by the operating-system credential manager, is masked in the interface, and is never returned by the API or stored in conversation data. Without a key, the assistant remains usable for evidence retrieval and clearly reports that it did not generate a model answer. See [`docs/AI_ASSISTANT.md`](docs/AI_ASSISTANT.md) and [`docs/AI_ASSISTANT_GAP_REPORT.md`](docs/AI_ASSISTANT_GAP_REPORT.md).

---

## Automated Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v -rxX
```

Covers COCO contracts, D-019 license/provenance/SHA-256 enforcement, OpenCV geometry transforms, leakage-free group splitting, `GridDetector` forward/loss/calibration/AP/resume end-to-end training & inference, `audit_dataset.py` review preservation & coordinate scaling, `llm_auditor.py` deterministic checks, and mocked assistant provider/retrieval/persistence/UI bindings. Run the command above for the current observed count.

---

## Limitations & Next Steps Requiring Human Action

1. **Human Annotation Remaining (`138 / 150` images):** Grounding DINO Tiny proposals are now complete for all `150` images (`159` proposals total; `20` images have `0` proposals and `118` unverified images have `>=1` proposal). All `138` unreviewed rows (`0013`–`0150`) remain strictly marked `UNCERTAIN` / `human_verified=NO` in `audit_output/fresh/review.csv` and await full-resolution visual review + `audit_dataset.py --edit-image-id <id>` correction before `clean_coco_dataset.py` can add them to `fresh_instances_cleaned.json`.
2. **Small Verified Training Subset (`8` train / `2` val / `2` test):** Because unverified proposals are strictly excluded from ground truth, the custom from-scratch CNN trains on only 8 verified images. Quantitative test `AP@0.50` (`0.0515`) and `Precision` (`0.0172`) at `conf=0.25` reflect training from scratch on 8 images rather than an evaluation bug (`encode->decode` roundtrip IoU = `1.0000`, `mean_matched_iou = 0.5823` test / `0.6029` val).
3. **Single-Class Dataset & CPU Runtime:** Only one category (`industrial_robotic_arm`) is annotated, so cross-class imbalance metrics degenerate to `1.0`. CPU training runs ~17s/epoch at `512x512`; GPU acceleration is automatically used when CUDA is available.
4. **Assistant provider:** `llm_auditor.py` is offline evidence tooling. Optional model synthesis is provided only by the backend Groq assistant, so project evidence has one provider path.
