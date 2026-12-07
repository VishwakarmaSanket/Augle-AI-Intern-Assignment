# Interview Q&A Bank — High-Probability Technical & Behavioral Questions

Concise, evidence-grounded answers covering every phase of the project.

---

## Section A — System Architecture & Data Engineering

**1. Why use Playwright + MediaWiki `imageinfo` API instead of scraping image search thumbnails with `requests`?**
- Wikimedia `Special:MediaSearch` relies on client-side JS rendering and infinite scroll, which Playwright handles reliably. Rather than downloading low-res thumbnails, resolving each discovered file page through MediaWiki's `imageinfo` API gives exact original dimensions, byte size, MIME type, creator, and structured license `extmetadata`, allowing us to enforce D-019 commercial-safe licenses before saving pixels.

**2. How do you prevent duplicate images and data leakage between train, validation, and test sets?**
- Two levels: (1) Exact byte deduplication during collection via SHA-256 (`data/fresh_sources.json`); (2) Group-aware splitting in [`dataset.py`](../dataset.py) using **Union-Find** over both `source_group_id` (same upload/camera series) and `sha256`. Any images from the same series or identical bytes are merged into one component and assigned together to `train`, `val`, or `test`, persisted in `runs/fresh/splits.json`.

**3. Why did you keep `138` images unverified instead of training on all `150` Grounding DINO outputs?**
- Grounding DINO outputs are zero-shot pseudo-labels, not verified ground truth (D-003). Training or evaluating on unverified proposals contaminates metrics with model hallucinations. `clean_coco_dataset.py` enforces `human_verified=YES`, strips `"score"` fields, and verifies SHA-256 + D-019 licenses so `fresh_instances_cleaned.json` (`12` images, `27` GT boxes) is 100% trustworthy.

**4. Why isolate `data/fresh_*` from `data/images/` and `annotations/instances.json`?**
- Preserving the legacy 109-image baseline untouched (D-004) ensures reproducibility and prevents accidental silent overwrites (`assert_not_legacy_path` explicitly raises `ValueError` if any script targets legacy paths).

---

## Section B — Computer Vision Math & OpenCV Preprocessing

**5. Why do you store `[x, y, w, h]` on disk but convert to `[x1, y1, x2, y2]` in `dataset.py`?**
- `[x, y, width, height]` is the canonical COCO JSON schema. `[x1, y1, x2, y2]` makes horizontal flips, scaling, clipping (`np.clip`), area/IoU vectorized computation, and GIoU simpler and less bug-prone at the training boundary.

**6. Walk through how your affine augmentation transforms bounding boxes.**
- `affine_image_and_boxes()` computes the `2×3` OpenCV rotation+scale+translation matrix `M`, warps the image with `INTER_LINEAR` and `BORDER_REFLECT_101`, then transforms **all 4 corners** of each `[x1, y1, x2, y2]` box in homogeneous coordinates (`points = homogeneous @ M.T`), takes the new axis-aligned `[min_x, min_y, max_x, max_y]`, clips to image bounds, and returns a boolean `keep` mask so `labels = labels[keep]` stays aligned if any box becomes degenerate.

**7. Why rotate only `±6°` during augmentation?**
- Axis-aligned bounding boxes expand area when rotated (the tight AABB around a rotated diagonal robotic arm adds background corners). Modest `±6°` rotation adds viewpoint diversity without introducing loose ground-truth boxes.

**8. How did you handle rotated smartphone photos (EXIF orientation) and screen scaling in the ROI editor?**
- During collection, `ImageOps.exif_transpose` normalizes pixel orientation before measuring `width`/`height` and saving JPEG bytes. In `audit_dataset.py`, high-res images are downscaled to `max_display_dim=1200` for display, and user-drawn ROI coordinates are multiplied back by `(orig_w / disp_w, orig_h / disp_h)` so `corrected_boxes.json` always stores exact original-resolution coordinates.

---

## Section C — Custom PyTorch Detector & Training

**9. Explain `GridDetector` and justify its depth, kernel sizes, and skip connections.**
- It is a from-scratch 5-stage residual CNN (`32 -> 64 -> 128 -> 192 -> 256` channels) reaching `/16` and `/32`, fused via `1×1` lateral projections into a `128`-channel top-down FPN at stride `16` (`32×32` grid on `512×512` inputs).
  - *Depth (5 stages):* Gives `/32` global receptive field for whole-arm context while keeping parameters modest for `8`–`150` images and fast CPU training (~17 s/epoch).
  - *Kernel sizes:* `3×3` convs capture local edges/joints efficiently; `1×1` convs project channel dimensions in the FPN lateral connections and final 5-channel head `[obj, dx, dy, w, h]`.
  - *Skip connections:* `ResidualConvBlock` shortcuts aid gradient flow from random initialization without ImageNet weights, while the FPN skip from `/16` (`c4`) restores spatial resolution for accurate multi-arm separation (`0` grid collisions).

**10. How did you solve extreme foreground-background imbalance across the `32×32` (`1,024`-cell) grid?**
- Two mechanisms: (1) Objectness logit bias initialized to `-1.5` (~18% prior); (2) In `detector_loss`, positive and negative cells are averaged **independently** with focal weighting $(1 - p_t)^{1.5}$ and combined as `2.0 * pos_obj + neg_obj`, preventing `1,022` negative cells from drowning out `2` positive cells.

**11. Why combine SmoothL1 and GIoU for box regression?**
- `SmoothL1(beta=0.08)` gives stable smooth gradients on `(dx, dy, w, h)` offsets, while `0.5 * (1 - GIoU)` directly optimizes 2D spatial overlap and remains informative even when predicted and target boxes do not yet overlap.

**12. Your test `AP@0.50` is `0.0515` (`FP=57, TP=1, FN=3`). Does that mean your detector code is broken?**
- No—verified unit tests confirm `encode -> decode` roundtrip IoU is `1.0000` and loss convergence raises positive cell confidence (`test_balanced_detector_loss_raises_positive_confidence`), with `mean_matched_iou = 0.5823` on test and `0.6029` on val. The low precision (`0.0172`) at `conf=0.25` is an expected data-scale limitation of training a detector **from scratch** on only **`8` verified training images** (`2` val / `2` test). Verifying more of the `138` unreviewed images directly addresses this.

---

## Section D — Agentic RAG, Tool Calling & Software Engineering

**13. Why separate deterministic Python tools (`llm_auditor.py`) from the LLM?**
- LLMs are unreliable at arithmetic, counting JSON records, or computing area ratios across 150 provenance records. Deterministic Python tools guarantee 100% reproducible exact numbers, while the LLM acts strictly as an explainer grounded in tool outputs and cited chunks.

**14. How does your RAG pipeline update when files change or get deleted, and what happens if ChromaDB fails?**
- `ProjectEvidenceIndex.sync()` SHA-256-hashes every chunk and stores a manifest in `.augle/assistant_index/manifest.json`. On subsequent syncs, obsolete chunk IDs are deleted from ChromaDB and only new/modified chunks are re-embedded. If ChromaDB/embeddings are unavailable, both `llm_auditor.py` and `backend/retrieval.py` fall back to **query-sensitive lexical ranking** (never an arbitrary first-4-documents slice).

**15. What security and safety controls did you put around the Groq assistant?**
- API keys live in OS environment / `.env` or Windows Credential Manager (`keyring`)—never in SQLite, API responses (masked to last 4 chars), or logs.
- Tool calling is strictly allowlisted (`auditor_tool_definitions` / `execute_auditor_tool`) with zero arbitrary path arguments and zero file write capability.
- The frontend Markdown renderer escapes HTML before inline formatting and restricts links to `http://`/`https://` to prevent XSS.

**16. What bugs did you diagnose and fix during integration?**
1. **ChromaDB telemetry crash:** `chromadb 0.5.23` + `posthog 8.11.1` threw `capture() takes 1 positional argument but 3 were given` even with `anonymized_telemetry=False`; fixed with a custom `_NoOpTelemetry` `ProductTelemetryClient`.
2. **RAG missing license breakdown:** `Provenance summary` was diluted by `cleaning_report` JSON and pushed past `n_results=4`; fixed by splitting focused chunks and raising `top_k=6`.
3. **Groq reasoning-model tool calls:** Sanitized non-OpenAI `reasoning` fields from assistant tool messages and removed `tools` on the final synthesis turn so `content` isn't `None`.
4. **CSS `[hidden]` vs `display: flex`:** Explicit `[hidden] { display: none !important; }` fixed System Overview overlapping with chat/inspector.
