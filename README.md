# Robotic Arm Data Curation, Detection & Dataset Auditing

An end-to-end AI/ML engineering project for building a robotic-arm object-detection dataset, generating COCO pseudo-labels, training a custom PyTorch detector from scratch, and auditing dataset quality with deterministic Python tools and an optional Gemini-powered retrieval workflow.

> **Project status (4 December 2026):** Phase 1 collection and initial pseudo-label generation are implemented. The dataset loader, geometry-aware OpenCV transforms, custom CNN training loop, evaluation, and TensorBoard logging have been implemented and run on the initial 109-image dataset. That initial run is a baseline only: visual review found false positives and weak boxes, so the reviewed/cleaned dataset is not yet the training source of record. The LLM auditor has deterministic statistics tools and an optional Gemini response path, but its end-to-end RAG behavior still needs a verified demo run.

## Project flow

```mermaid
flowchart LR
    A[Wikimedia Commons] --> B[Image collection<br/>Requests / MediaWiki API]
    B --> C[Grounding DINO Tiny<br/>zero-shot pseudo-labels]
    C --> D[COCO JSON + source metadata]
    D --> E[Human review<br/>contact sheets + review CSV]
    E --> F[Clean COCO dataset<br/>pending final review]
    F --> G[PyTorch Dataset + OpenCV transforms]
    G --> H[Custom CNN grid detector]
    H --> I[Evaluation + TensorBoard]
    D --> J[Dataset auditor]
    I -. training metrics .-> J
    J --> K[Python audit tools<br/>optional Gemini RAG response]
```

## Current implementation status

| Component | Status | Evidence / notes |
| --- | --- | --- |
| Image collection | Implemented | `collect_and_annotate.py` queries Wikimedia Commons and downloads image files with source metadata. |
| Pseudo-label generation | Implemented | Grounding DINO Tiny creates single-class COCO bounding-box annotations. These are model-generated proposals, not ground truth. |
| Human annotation review | In progress | `audit_dataset.py` generates contact sheets and a review CSV. A review process has been carried out for the initial 109 images; six images were flagged for box correction and 16 were marked uncertain. |
| Corrected-box draft | Prepared separately | A draft JSON for six reviewed images was generated during the review workflow. Treat it as a draft requiring visual verification before training. |
| COCO Dataset / DataLoader | Implemented and smoke-tested | `dataset.py` loads COCO boxes, resizes images, and keeps box geometry aligned during augmentation. |
| Custom CNN and training loop | Implemented and run | `train.py` implements a from-scratch single-class grid detector, weighted objectness loss, SmoothL1 box loss, AdamW, ReduceLROnPlateau, and early stopping. |
| Evaluation and experiment logging | Implemented and run | Precision/recall at IoU 0.50, JSON epoch/evaluation outputs, and TensorBoard scalar logging are implemented. |
| LLM dataset auditor | Partially implemented | `llm_auditor.py` provides deterministic dataset-statistics tools and an optional Gemini answer path with local embedding/vector retrieval when dependencies are available. End-to-end RAG behavior has not yet been recorded as verified. |
| Final cleaned dataset | Pending | Resolve uncertain rows, finalize corrected boxes, run the cleaner, and validate the exported COCO file before retraining. |

## Dataset

The initial collection contains **109 images**, **118 pseudo-annotations**, and one category:

| Category ID | Category | Initial annotations |
| ---: | --- | ---: |
| 1 | `industrial_robotic_arm` | 118 |

The target collection size for the assignment is 150 images. The current 109-image dataset is below that target.

### Annotation format

Annotations use the COCO bounding-box convention:

```json
{
  "image_id": 8,
  "category_id": 1,
  "bbox": [x, y, width, height],
  "area": 12345.0,
  "iscrowd": 0
}
```

Coordinates are pixel-based `[x, y, width, height]`. The single-class scope includes industrial robotic arms, collaborative robotic arms (cobots), and laboratory robotic arms.

### Annotation quality and review

Grounding DINO outputs are pseudo-labels. Confidence filtering and structural validation do not guarantee that a box encloses the correct object. Contact-sheet review exposed irrelevant images and boxes that were too broad or inaccurate. The review CSV distinguishes `KEEP`, `CORRECT_BOX`, `REMOVE`, `NEGATIVE`, and `UNCERTAIN`.

Do not treat the current review proposal or corrected-box draft as the final dataset. The final cleaning script requires every image row to be human-verified and requires explicit replacement coordinates for every `CORRECT_BOX` image.

## Repository structure

```text
.
├── annotations/
│   └── instances.json             # Original COCO annotations
├── data/
│   ├── images/                    # Downloaded image dataset
│   └── sources.json               # Source URLs / attribution metadata
├── audit_output/
│   ├── contact_sheets/            # Human-review contact sheets
│   └── review.csv                 # Review template
├── tests/
│   └── test_auditor.py            # Deterministic auditor-tool tests
├── audit_dataset.py               # Generate contact sheets and review CSV
├── clean_coco_dataset.py           # Build cleaned COCO from verified review
├── collect_and_annotate.py         # Wikimedia collection + Grounding DINO
├── dataset.py                      # COCO Dataset and geometry-safe transforms
├── train.py                        # Custom CNN detector and training loop
├── visualize_predictions.py        # Visualize predictions vs. ground truth
├── preview_annotations.py          # Preview original annotations
├── llm_auditor.py                  # Dataset statistics + optional RAG/LLM
├── requirements.txt
└── requirements-dev.txt
```

## Technology stack

- **Data collection:** Python, Requests, Wikimedia Commons MediaWiki API.
- **Pseudo-labeling:** PyTorch, Hugging Face Transformers, Grounding DINO Tiny.
- **Image processing:** OpenCV, Pillow, NumPy.
- **Detection training:** PyTorch custom CNN, AdamW, weighted BCE objectness loss, SmoothL1 box regression, learning-rate scheduling, early stopping.
- **Experiment tracking:** TensorBoard.
- **Dataset auditing:** Python COCO parsing/statistics, Sentence Transformers, ChromaDB (when installed), Google Gemini API (optional).

## Setup — Windows / Power shell

Use Python 3.10 or 3.11. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Keep API keys and local environment files out of Git. Set `GEMINI_API_KEY` only when using the optional Gemini response path.

## Phase 1 — Collect and annotate images

Collect toward the 150-image target while retaining existing image records:

```powershell
python collect_and_annotate.py --limit 150 --query "industrial robotic arm" --skip-model
```

Annotate images already listed in the COCO file:

```powershell
python collect_and_annotate.py --annotate-existing
```

The collection script records source metadata in `data/sources.json`. Preserve source attribution and review the applicable licenses and usage conditions.

Generate human-review contact sheets:

```powershell
python audit_dataset.py
```

This creates `audit_output/contact_sheets/` and `audit_output/review.csv`. The script does not modify the original images or COCO JSON.

## Phase 2 — Dataset and detector

The dataset loader reads COCO annotations and returns image tensors and detection targets. It converts boxes between COCO `xywh` and `xyxy` formats, resizes images, and applies flips / affine transforms while updating box coordinates and filtering invalid boxes.

Run the baseline detector on CPU:

```powershell
python train.py --epochs 12 --batch-size 4 --cpu
```

Common outputs (created at runtime and normally excluded from Git):

| Output | Purpose |
| --- | --- |
| `runs/best_detector.pt` | Best validation-loss checkpoint |
| `runs/detector_metrics.json` | Per-epoch train/validation losses and learning rate |
| `runs/evaluation.json` | Precision / recall evaluation at IoU 0.50 |
| `runs/detector_tensorboard/` | TensorBoard event files |

Visualize predictions against validation ground truth:

```powershell
python visualize_predictions.py
```

Launch TensorBoard:

```powershell
tensorboard --logdir runs/detector_tensorboard
```

### Baseline run recorded

The initial run used the uncleaned 109-image collection, an 80/20 train/validation split, batch size 4, 512 × 512 input, CPU execution, and up to 12 epochs. Early stopping ended training at epoch 10. The recorded best validation loss was approximately **1.0788**.

| Metric | Initial baseline |
| --- | ---: |
| Training images | 87 |
| Validation images | 22 |
| Best validation loss | 1.0788 |
| Precision @ IoU 0.50 | 0.1818 |
| Recall @ IoU 0.50 | 0.0909 |
| True positives | 2 |
| False positives | 9 |
| False negatives | 20 |
| Grid-cell collisions | 0 |

These metrics are intentionally reported as a weak baseline, not as evidence of a production-ready detector. Visual inspection found false-positive labels in the dataset, including non-robot objects. The next meaningful experiment is to retrain after dataset cleanup and compare the same evaluation protocol.

## Phase 3 — Dataset auditing

The current auditor exposes deterministic Python functions for dataset statistics, small-box inspection, and class-count analysis. It can also build text documents from COCO image/annotation records and optional training metrics, retrieve relevant content using Sentence Transformers and ChromaDB when available, and use Gemini when `GEMINI_API_KEY` is configured.

Run the auditor's two deterministic tool scenarios:

```powershell
python llm_auditor.py
```

Ask an evidence-grounded question (requires a configured Gemini API key for generated answers):

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
python llm_auditor.py --query "Which images have unusually small bounding boxes?"
```

The auditor must report when evidence or metrics are unavailable. Do not infer training performance from missing logs or assume that retrieved chunks prove an answer.

## Tests and validation

Run the lightweight auditor tests:

```powershell
python -m pytest
```

Validate imports and syntax:

```powershell
python -m py_compile collect_and_annotate.py audit_dataset.py clean_coco_dataset.py dataset.py train.py llm_auditor.py
```

## Final dataset cleaning workflow

After reviewing every image, prepare a CSV with the columns expected by `clean_coco_dataset.py`:

- `image_id`
- `proposed_status`
- `human_verified`
- `reason`

Set `human_verified=YES` only after the corresponding image and decision have been checked. For each `CORRECT_BOX` row, create a separate `corrected_boxes.json` mapping image IDs to one or more replacement COCO boxes in original image pixel coordinates. This is the compact input expected by `--corrected-boxes`; it is not the complete `instances_bbox_corrected_draft.json` COCO export. Example:

```json
{
  "8": [
    { "category_id": 1, "bbox": [100, 120, 540, 680] },
    { "category_id": 1, "bbox": [700, 100, 500, 720] }
  ]
}
```

Then run:

```powershell
python clean_coco_dataset.py `
  --annotations annotations/instances.json `
  --review-csv audit_reviewed_confirmed.csv `
  --corrected-boxes corrected_boxes.json `
  --output annotations/instances_cleaned.json `
  --report audit_output/cleaning_report.json
```

The example coordinates above are illustrative only; replace them with reviewed measurements. The cleaner preserves the source COCO file and writes a separate cleaned annotation file. Re-run dataset validation and training against `instances_cleaned.json` only after all review decisions and corrected boxes are finalized.

## Known limitations and next steps

1. The current image count is 109, below the 150-image target.
2. Grounding DINO annotations are pseudo-labels and still require human verification.
3. The first detector baseline is weak and was trained on an uncleaned dataset; it should not be used as a final performance claim.
4. Final uncertain-image decisions, corrected coordinates, and cleaned COCO export remain to be completed and revalidated.
5. The LLM/RAG path needs an end-to-end demo with a configured Gemini key and verified retrieval/tool-call scenarios.
6. Dependency installation should be tested from a fresh environment before submission.

## Reproducibility notes

- The training script uses seed 42 by default.
- Default input size is 512 × 512; default validation fraction is 0.20.
- Default CPU training command is shown above; CUDA is used automatically when available unless `--cpu` is supplied.
- Training artifacts are written under `runs/` and excluded from version control by the current `.gitignore`.

---

**Author:** Sanket Vishwakarma  
**Project:** Augle AI — AI/ML Engineering Assignment  
