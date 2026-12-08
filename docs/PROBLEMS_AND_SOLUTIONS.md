# Problems Identified & Solutions Implemented

A chronological engineering log of the concrete issues discovered across data curation, computer-vision modeling, RAG retrieval, and the ProjectIQ web assistant—along with the implemented fixes and verification evidence.

---

## 1. Dataset Provenance, Isolation & Pseudo-Label Hygiene

### Problem
- The frozen legacy dataset (`data/images/`, `annotations/instances.json`) had incomplete source provenance (`data/sources.json` had only `4` records) and duplicate image bytes across filenames (`DECISIONS.md` `Q-010`, `Q-011`).
- `clean_coco_dataset.py` initially risked pointing at an unverified triage proposal CSV (`Q-012`), and Grounding DINO confidence scores alone did not guarantee valid bounding boxes (`D-003`).

### Solution
- Enforced strict fresh-corpus isolation (`data/fresh_images/`, `data/fresh_sources.json`, `annotations/fresh_instances.json`) with `assert_not_legacy_path` guards in [`collect_and_annotate.py`](../collect_and_annotate.py) and [`clean_coco_dataset.py`](../clean_coco_dataset.py).
- Added D-019 commercial-license normalization (`normalize_license`), EXIF orientation normalization (`ImageOps.exif_transpose`), `uint8` RGB `pixel_std` checks, SHA-256 deduplication, and `source_group_id` tracking.
- Enforced strict human-verification gates in [`clean_coco_dataset.py`](../clean_coco_dataset.py): refuses `audit_triage_proposal.csv` and any row with `human_verified != YES`, validates finite/bounded boxes, strips proposal `"score"` fields, and verifies 1:1 provenance, disk SHA-256 hashes, and D-019 licenses.

---

## 2. Grounding DINO Zero-Shot Annotation Errors (`150` Fresh Images)

### Problem
Visual inspection of the `150` collected images (`annotations/fresh_instances.json`, `159` proposals) revealed widespread proposal defects:
- **Missed arms (`boxes: 0`):** Valid robotic arms had zero detections (e.g., `0019`, `0055`, `0061`, `0069`, `0081`, `0087`, `0101`, `0105`, `0114`, `0123`, `0124`, `0127`, `0128`, `0136`, `0138`).
- **Merged multi-arm boxes:** Single oversized boxes spanned 2–4 distinct robotic arms (`0044`, `0072`, `0076`, `0110`, `0132`–`0134`, `0137`, `0139`).
- **False positives & mislocalized boxes:** Proposals boxed screw bowls (`0021`), wind-turbine blades (`0036`), 3D-printer stages (`0018`), glass suction frames (`0034`), welding helmets (`0092`), human inspectors (`0095`), cables (`0126`), electrical cabinets (`0143`, `0147`, `0150`), and CNC Robodrill enclosures (`0144`, `0146`, `0148`, `0149`).
- **Off-domain subjects:** Mobile UGVs/quadrupeds (`0015`, `0030`–`0032`, `0040`, `0045`, `0066`), CAD/line diagrams (`0016`, `0039`, `0068`, `0086`, `0099`), and teach pendants (`0112`).

### Solution
- Reviewed all `150` images visually (IDs `1`–`12` human-verified; IDs `13`–`150` AI-assisted visual inspection using `0`–`100%` coordinate-ruler overlays and rendered preview verification in `audit_output/fresh/corrected_previews/`).
- Recorded verdicts in [`audit_output/fresh/review.csv`](../audit_output/fresh/review.csv) and [`audit_output/fresh/corrected_boxes.json`](../audit_output/fresh/corrected_boxes.json):
  - `CORRECT_BOX`: `63` | `KEEP`: `58` | `NEGATIVE`: `15` | `REMOVE`: `14`.
- Re-ran `clean_coco_dataset.py`, producing **`136` verified images** (`121` positive, `15` negative) and **`183` verified bounding boxes** in [`annotations/fresh_instances_cleaned.json`](../annotations/fresh_instances_cleaned.json) with **`0` provenance, license, SHA-256, or validation failures** ([`cleaning_report.json`](../audit_output/fresh/cleaning_report.json)).

---

## 3. Data Leakage & Geometric Box Drift in Preprocessing

### Problem
- Random train/val/test splitting leaks near-duplicate camera-series photos or identical re-uploaded bytes across splits.
- Transforming images (flip, affine rotation/translation/scale, resize) without transforming all four box corners or synchronizing class labels creates misaligned or degenerate boxes.

### Solution
- Implemented Union-Find (`build_image_groups` and `group_train_val_test_split`) in [`dataset.py`](../dataset.py) to merge any images sharing either `source_group_id` or `sha256` into the same split, persisting membership in `runs/fresh/splits.json`.
- Implemented exact 4-corner homogeneous affine box transforms (`affine_image_and_boxes`), `1.0 px` boundary tolerance + clipping (`clip_boxes`) with aligned boolean `keep` masks for `labels`, and consistent inverse scaling back to original resolution in [`audit_dataset.py`](../audit_dataset.py) and [`predict.py`](../predict.py).

---

## 4. Grid Collisions & Foreground/Background Imbalance in `GridDetector`

### Problem
- Training a detector from scratch on a dense spatial grid causes negative background cells (~1,022 cells on `32×32`) to overwhelm ~2 positive cells under unweighted BCE, while coarse grids cause center collisions in multi-arm scenes.

### Solution
- Built [`GridDetector`](../train.py#L83-L138) with 5 residual stages (`/2 -> /32`) fused via top-down FPN onto a **`32×32` stride-16 grid** (`0` train/val grid collisions).
- Initialized objectness logit bias to `-1.5` (~18% prior) and box size biases to `-1.0` (~27% prior).
- Implemented balanced focal-style objectness BCE (`2.0 * pos_obj + neg_obj`, `gamma=1.5`) combined with `5.0 * (SmoothL1(beta=0.08) + 0.5 * GIoU)` in [`detector_loss`](../train.py#L235-L269).

---

## 5. ChromaDB Telemetry Crash & Missing License Breakdown in RAG

### Problem
- Running [`llm_auditor.py`](../llm_auditor.py) printed five `Failed to send telemetry event ...: capture() takes 1 positional argument but 3 were given` errors because `chromadb==0.5.23` still invoked `posthog.capture()` with 3 positional arguments against `posthog==8.11.1`, even with `Settings(anonymized_telemetry=False)`.
- Querying `"What are the small-box findings, license breakdown, and best detector evaluation metrics?"` omitted `Provenance summary` because `licenses` was diluted inside a large combined `cleaning_report` chunk, `n_results=4` was too small, `Training summary` was missing, and the exception fallback blindly returned `docs[:4]`.

### Solution
- Added [`build_chroma_settings()`](../llm_auditor.py#L20-L38) to inject a no-op `ProductTelemetryClient` (`_NoOpTelemetry`) satisfying Chroma's `EnforceOverridesMeta`, eliminating all telemetry errors in both `llm_auditor.py` and [`backend/retrieval.py`](../backend/retrieval.py).
- Split `"License breakdown and provenance summary"` from `"Cleaning verification report"`, added `"Training summary"`, increased `top_k` to `min(6, len(docs))`, added query-sensitive `_lexical_rank()` fallback in `llm_auditor.py`, and indexed deterministic provenance/training summaries in `backend/retrieval.py`.

---

## 6. ProjectIQ Chatbot Reliability, `.env` Loading & Model Selection

### Problem
- `GROQ_API_KEY` placed in `augle_ai_submission/.env` was not read by `backend/key_store.py`, leaving the UI unconfigured.
- Windows Credential Manager access errors (e.g., `WinError 5: Access is denied`) crashed `/api/settings/groq` instead of mapping to `KeyStoreError`.
- `GroqClient.list_models()` included non-chat models (Whisper/TTS/guard), and `complete_with_tools()` echoed Groq-specific `"reasoning"` fields and re-passed `tools` on the final synthesis turn (risking `400` errors or `content: null`).
- `SentenceTransformer` was reloaded from disk twice per chat turn, and conversations lacked multi-turn history and automatic titles.

### Solution
- Updated [`backend/key_store.py`](../backend/key_store.py) to read `paths.root / ".env"` cleanly (preserving `tmp_path` test isolation) and wrap keyring exceptions in `KeyStoreError`.
- Updated [`backend/groq_client.py`](../backend/groq_client.py) to filter out non-chat models (`whisper`, `tts`, `orpheus`, `guard`, `safeguard`), sort `openai/gpt-oss-120b` first, sanitize tool-call assistant messages, run final synthesis without `tools` (with `tool_use_failed` fallback), and raise timeout to `45s`.
- Cached the `SentenceTransformer` embedder in [`backend/retrieval.py`](../backend/retrieval.py), passed recent conversation history to [`AssistantService.answer`](../backend/assistant_service.py), and updated conversation titles from the first user prompt in [`backend/conversations.py`](../backend/conversations.py).

---

## 7. Frontend Layout, Theme Capsule, Geist Font & Markdown Rendering

### Problem
- Clicking **System Overview** left both the chat panel (`.workspace-view { display: flex; }` overriding HTML `hidden`) and the **Evidence Context** sidebar visible.
- The theme toggle was a square icon button rather than a capsule, display headings used `Space Grotesk` instead of `Geist`, and AI responses could not render Markdown tables, fenced code blocks, blockquotes, or nested lists.

### Solution
- Added `[hidden] { display: none !important; }` and full-width `.overview-container` rules in [`frontend/styles.css`](../frontend/styles.css), and updated `setView()` in [`frontend/app.js`](../frontend/app.js) to hide `#workspaceView`, `#inspector`, and `#toggleInspector` when **System Overview** is active.
- Replaced the theme button with a `.theme-capsule` pill switch (`aria-checked`, sliding thumb) and unified `--font-display` / `--font-sans` on `"Geist"` ([`frontend/index.html`](../frontend/index.html), [`frontend/styles.css`](../frontend/styles.css)).
- Built an XSS-safe GFM Markdown renderer (`formatMessageBody`, `renderMarkdownBlocks`, `formatInline`) supporting tables, fenced code blocks with copy buttons, nested lists, blockquotes, safe links, `[file]` citation pills, and word-boundary-safe italics—plus a live **Markdown Editor** per AI card and **Write / Preview** tabs in the composer.

---

## Verification Summary
- **`llm_auditor.py` CLI:** Exited `0` with zero telemetry errors; confirmed `136` cleaned images, `183` boxes, `0` small boxes (`<0.2%`), and `0` cleaning verification failures.
- **Automated Tests (`pytest -v -rxX`):** **`51 passed`** across collector contracts, COCO cleaning, OpenCV geometry, leakage-free splitting, `GridDetector` training/evaluation/inference, auditor RAG/telemetry, and mocked assistant backend/UI bindings (`13 passed` in targeted assistant/auditor rerun after the final `README.md` update).
