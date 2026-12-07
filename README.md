# Robotic Arm Dataset Curation and Detection

A Python computer-vision project for collecting robotic-arm images, generating COCO-format pseudo-labels with Grounding DINO Tiny, reviewing annotations, training a custom PyTorch detector, and inspecting dataset quality with Python audit utilities.

> **Implementation status — 4 December 2026:** The initial collection contains 109 images and 118 Grounding DINO pseudo-annotations. The COCO Dataset/DataLoader, OpenCV transformations, custom CNN training loop, evaluation, and TensorBoard logging have been implemented and run on this initial dataset. A human-reviewed decision CSV and a separate corrected-annotation draft have been prepared. The final cleaned COCO export and a retraining run on that cleaned data have not yet been completed. The optional Gemini response path is present in the auditor code, but an end-to-end run has not been recorded as verified.

## Project workflow

```mermaid
flowchart TD
    A[Wikimedia Commons] --> B[Image collection with MediaWiki API]
    B --> C[Grounding DINO Tiny pseudo-labeling]
    C --> D[COCO annotations and source metadata]
    D --> E[Contact sheets and review CSV]
    E --> F[Reviewed decisions and corrected-box draft]
    F --> G[COCO cleaning utility]
    D --> H[PyTorch Dataset and DataLoader]
    H --> I[OpenCV resize and augmentation]
    I --> J[Custom CNN grid detector]
    J --> K[Evaluation and TensorBoard logs]
    D --> L[Python dataset-audit tools]
    K -. optional metrics input .-> L
    L --> M[Optional embedding retrieval and Gemini answer]
```

## Implemented components

| Component | What is implemented |
|---|---|
| Image collection | `collect_and_annotate.py` searches Wikimedia Commons using the MediaWiki API, downloads image files, and records source metadata. |
| Pseudo-label generation | Grounding DINO Tiny produces single-class COCO bounding-box proposals for `industrial_robotic_arm`. |
| Annotation review package | `audit_dataset.py` creates contact sheets, a review CSV template, and an audit summary without modifying the source images or COCO file. |
| Reviewed decisions | `audit_reviewed_confirmed.csv` records the decisions reviewed across the initial 109-image collection. |
| Corrected-box draft | `annotations/instances_bbox_corrected_draft.json` contains proposed annotation changes for six images. It remains a draft pending visual verification. |
| COCO cleaning utility | `clean_coco_dataset.py` validates a reviewed CSV and optional corrected-box mapping, then writes a separate cleaned COCO file and report. |
| Dataset pipeline | `dataset.py` implements COCO loading, image resizing, normalization, horizontal flips, affine transforms, and corresponding bounding-box updates. |
| Detector training | `train.py` implements a custom CNN grid detector, target assignment, objectness and box-regression losses, AdamW optimization, learning-rate scheduling, and early stopping. |
| Evaluation and logging | Training writes epoch metrics, a best checkpoint, precision/recall evaluation at IoU 0.50, and TensorBoard scalars. |
| Dataset audit tools | `llm_auditor.py` implements dataset statistics, small-box checks, class-count/imbalance analysis, and an optional embedding-retrieval/Gemini response path. |

## Dataset snapshot

The original COCO file, `annotations/instances.json`, contains:

| Property | Value |
|---|---:|
| Images | 109 |
| Bounding-box annotations | 118 |
| Categories | 1 |
| Category name | `industrial_robotic_arm` |
| Annotation format | COCO JSON |
| Assignment collection target | 150 images |

The current collection is below the 150-image target. Grounding DINO outputs are pseudo-labels, not human-verified ground truth. The intended target scope includes industrial robotic arms, collaborative robotic arms (cobots), and laboratory robotic arms.

### Reviewed image decisions

The reviewed CSV records these decisions for the 109 images:

| Decision | Images |
|---|---:|
| `KEEP` | 32 |
| `CORRECT_BOX` | 6 |
| `UNCERTAIN` | 16 |
| `REMOVE` | 55 |
| **Total** | **109** |

Images marked `CORRECT_BOX` are **8, 9, 10, 45, 59, and 61**. The current corrected COCO file is a draft and must be checked visually before it is used for training. The 16 `UNCERTAIN` images have not been resolved and should not be treated as accepted positive examples.

### COCO bounding-box convention

Bounding boxes use pixel coordinates in `[x, y, width, height]` format:

```json
{
  "image_id": 8,
  "category_id": 1,
  "bbox": [x, y, width, height],
  "area": 12345.0,
  "iscrowd": 0
}
```

## Repository layout

```text
.
├── annotations/
│   ├── instances.json
│   └── instances_bbox_corrected_draft.json
├── data/
│   ├── images/
│   └── sources.json
├── audit_output/
│   ├── contact_sheets/
│   ├── audit_summary.json
│   └── review.csv
├── tests/
│   └── test_auditor.py
├── collect_and_annotate.py
├── audit_dataset.py
├── clean_coco_dataset.py
├── dataset.py
├── train.py
├── visualize_predictions.py
├── preview_annotations.py
├── llm_auditor.py
├── audit_reviewed_confirmed.csv
├── requirements.txt
└── requirements-dev.txt
```

## Technology stack

- **Collection:** Python, Requests, Wikimedia Commons MediaWiki API.
- **Pseudo-labeling:** PyTorch, Hugging Face Transformers, Grounding DINO Tiny.
- **Image processing:** OpenCV, Pillow, NumPy.
- **Detection:** Custom PyTorch CNN, grid-based box prediction, weighted binary cross-entropy objectness loss, SmoothL1 box regression.
- **Optimization:** AdamW, ReduceLROnPlateau, early stopping.
- **Experiment logging:** TensorBoard.
- **Dataset auditing:** Python COCO statistics, Sentence Transformers, ChromaDB, optional Google Gemini API.

## Setup

The project was developed in a Python 3.11 virtual environment on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Keep API keys and local environment files out of version control. `GEMINI_API_KEY` is only needed for the optional Gemini-generated answer path.

## Run the implemented scripts

### 1. Collect images

The collector treats `--limit` as the desired total image count and preserves existing image records:

```powershell
python collect_and_annotate.py --limit 150 --query "industrial robotic arm" --skip-model
```

To annotate the images already listed in the COCO file:

```powershell
python collect_and_annotate.py --annotate-existing
```

The script records source information in `data/sources.json`. Retain source attribution and check the applicable source licenses when reusing downloaded images.

### 2. Generate contact sheets for annotation review

```powershell
python audit_dataset.py
```

This creates contact sheets under `audit_output/contact_sheets/`, a review template at `audit_output/review.csv`, and `audit_output/audit_summary.json`. The script does not change the original COCO file or image files.

### 3. Train the custom detector

```powershell
python train.py --epochs 12 --batch-size 4 --cpu
```

The training script defaults to 512 × 512 inputs, an 80/20 train/validation split, and seed 42. It uses a custom grid detector built from convolutional blocks rather than a pretrained ResNet. Each object's center is assigned to a grid cell; multiple objects assigned to the same cell are counted as collisions.

The training run writes the following runtime artifacts under `runs/`:

| Output | Description |
|---|---|
| `runs/best_detector.pt` | Checkpoint with the best validation loss |
| `runs/detector_metrics.json` | Per-epoch training/validation losses, learning rate, and grid-collision counts |
| `runs/evaluation.json` | Precision and recall evaluation at IoU 0.50 |
| `runs/detector_tensorboard/` | TensorBoard event files |

Visualize validation predictions:

```powershell
python visualize_predictions.py
```

Ground-truth boxes are drawn in green and predictions in red. To view training scalars:

```powershell
tensorboard --logdir runs/detector_tensorboard
```

### Initial detector baseline

The recorded CPU run used the original 109-image dataset, with 87 training images and 22 validation images. Early stopping ended training at epoch 10.

| Metric | Result |
|---|---:|
| Best validation loss | 1.0788 |
| Precision @ IoU 0.50 | 0.1818 |
| Recall @ IoU 0.50 | 0.0909 |
| True positives | 2 |
| False positives | 9 |
| False negatives | 20 |
| Grid-cell collisions | 0 |

This is a weak baseline, not a final performance claim. Visual inspection exposed false-positive labels and inaccurate bounding boxes in the original dataset. The model should be evaluated again after the final cleaned annotations are prepared.

### 4. Run dataset audit utilities

Run the two deterministic analysis scenarios in `llm_auditor.py`:

```powershell
python llm_auditor.py
```

The implemented tools report dataset-level counts and statistics, flag boxes whose area is small relative to the image, and calculate category counts and an imbalance ratio. Because this dataset currently has one category, inter-class balance is not meaningful; the tool includes a note about that limitation.

The script also contains an optional embedding-retrieval and Gemini answer path. For a generated answer, set the key in the current PowerShell session and pass the metrics file explicitly when needed:

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
python llm_auditor.py --annotations annotations/instances.json --metrics runs/detector_metrics.json --query "Which images have unusually small bounding boxes?"
```

The code attempts to retrieve relevant text using Sentence Transformers and ChromaDB, then sends the retrieved context to Gemini when a key is configured. The Chroma collection is recreated for each query; it is not a persistent vector database. If the embedding/vector dependencies are unavailable, the current fallback uses the first document records rather than a semantic retrieval result. This path is experimental and should not be described as a verified production RAG system.

### 5. Build a cleaned COCO export

`clean_coco_dataset.py` is implemented to validate a reviewed CSV and optional corrected-box mapping, preserve the original COCO file, and write a separate cleaned COCO JSON plus a report. The final cleaned export has not yet been recorded as generated.

The cleaner expects a CSV containing `image_id`, `proposed_status`, and `human_verified`. Every row must have a verified decision. Each `CORRECT_BOX` image also needs replacement boxes in a separate mapping file:

```json
{
  "8": [
    { "category_id": 1, "bbox": [x, y, width, height] },
    { "category_id": 1, "bbox": [x, y, width, height] }
  ]
}
```

Coordinates must use the original image's COCO pixel coordinate system. The full `instances_bbox_corrected_draft.json` is a COCO export and is **not** the compact mapping format expected by `--corrected-boxes`.

After preparing and visually checking the mapping, the cleaner can be run with:

```powershell
python clean_coco_dataset.py `
  --annotations annotations/instances.json `
  --review-csv audit_reviewed_confirmed.csv `
  --corrected-boxes corrected_boxes.json `
  --output annotations/instances_cleaned.json `
  --report audit_output/cleaning_report.json
```

The example box coordinates above are placeholders, not annotation values. Do not run the cleaner with placeholder coordinates.

## Tests

Two lightweight tests are included in `tests/test_auditor.py` for dataset statistics and small-box detection:

```powershell
python -m pytest
```

## Current limitations

- The collection contains 109 images, below the 150-image target.
- Grounding DINO boxes are pseudo-labels and can contain false positives or poor localization.
- The initial detector baseline has low precision and recall and was trained before dataset cleanup.
- Six images have corrected-box drafts that still require visual verification; 16 images remain uncertain.
- The final cleaned COCO export and a subsequent training run on it have not yet been completed.
- The Gemini retrieval path is implemented in code, but no end-to-end verified LLM audit result is recorded here.

---

**Project:** Augle AI — AI/ML Engineering Assignment  
**Author:** Sanket Vishwakarma
