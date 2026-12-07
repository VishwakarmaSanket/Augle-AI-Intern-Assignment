# Agent Instructions — Augle AI Assignment

## Project context
This repository contains an implementation of the Augle AI engineering assignment. The current codebase includes image collection, Grounding DINO Tiny pseudo-labeling, COCO annotation review/cleaning utilities, a custom PyTorch CNN grid detector, and dataset-auditing utilities.

The repository's README is the current implementation-status summary. Always inspect the actual code and artifacts before asserting that a feature works. Historical notes and earlier chat summaries may be stale.

## Authority and evidence
Use these sources in this order:
1. The original assignment PDF supplied by the user: authoritative for assignment requirements.
2. `DECISIONS.md`: current engineering decisions and explicitly recorded assumptions.
3. Existing code, tests, data and runtime outputs: evidence of what has actually been implemented or verified.
4. Agent recommendations: proposals only; they do not become requirements or decisions automatically.

Clearly label statements as:
- ASSIGNMENT REQUIREMENT — explicitly present in the PDF.
- PROJECT DECISION — agreed and recorded in DECISIONS.md.
- OBSERVED IMPLEMENTATION — confirmed from repository files or execution.
- RECOMMENDATION — proposed by the agent.
- UNRESOLVED — insufficient evidence or a decision not yet made.

Never invent or silently infer assignment requirements. When the PDF is unavailable or ambiguous, state that limitation.

## How to work
- Explain technical terms in straightforward English, then give the precise technical meaning.
- Be critical. Correct technically incorrect assumptions with reasons; do not agree merely to be agreeable.
- Inspect before editing. Prefer small, targeted changes over rewrites.
- Do not delete, overwrite, regenerate or bulk-migrate data unless the user explicitly approves it.
- Do not modify the source COCO JSON or image corpus as a side effect of an audit.
- Keep generated, reviewed and source artifacts separate. Preserve source files and write derived outputs to distinct paths.
- Do not start a later phase until the required outputs of the previous phase have been verified.
- Before a task, state the files expected to change and the verification to be performed. If the requested task is audit/planning/review, do not edit files.
- Do not add dependencies without explaining their purpose, alternatives, install impact and CPU/Windows compatibility.
- Do not claim a command or test passed unless it was actually run and its result observed.
- After edits, summarize changed files, commands run, test results, remaining risks and any DECISIONS.md updates needed.
- Do not commit, push, create branches, or modify remote GitHub state unless explicitly asked.

## Windows and compute constraints
- The primary development environment is Windows.
- Assume CPU-only execution unless the user confirms an available compatible GPU.
- Prefer reproducible PowerShell commands and explain activation/path syntax for Windows.
- Avoid assuming CUDA is installed. Detect the actual PyTorch device at runtime.
- Keep training experiments modest and report expected compute/memory implications before expensive runs.

## Computer-vision and dataset correctness
- Preserve the distinction between image classification, object detection and segmentation.
- The current repository implements a single-category robotic-arm object-detection direction; do not silently change task scope.
- COCO bounding boxes on disk use `[x, y, width, height]`. Convert to `[x_min, y_min, x_max, y_max]` only at the appropriate dataset/model boundary.
- Keep image IDs, annotation IDs, category IDs, source metadata and filenames consistent.
- Validate positive box width/height, finite coordinates, image bounds, valid image/category references, and annotation/image relationships.
- Any geometric image transform must apply the mathematically corresponding transform to every bounding box. Clip boxes and remove degenerate boxes while keeping labels aligned.
- Grounding DINO outputs are pseudo-label proposals, not human-verified ground truth. Do not describe them as ground truth until reviewed.
- Visual review is required for annotation quality. Confidence scores alone do not prove box correctness.
- Deduplication must distinguish exact duplicates from similar but legitimate viewpoints. Preserve provenance.
- Avoid data leakage: group identical or near-duplicate/source-related images when splitting data.
- Do not claim strong model performance from a small or noisy dataset. Report dataset size, split, metrics, thresholds and limitations.

## Detector development
- The existing custom detector is grid-based. Do not replace it with FCOS, YOLO, Faster R-CNN, FPN or another architecture without a documented proposal, comparison and user approval.
- Explain target assignment, collision behavior, objectness, box regression, decoding, NMS and evaluation in the context of the actual implementation.
- Ensure training and inference use consistent coordinate systems, image dimensions, normalization and thresholds.
- Evaluate with appropriate detection metrics and visual prediction inspection; a loss value alone is insufficient.

## Phase 3 auditor
- Exact counts, ratios, geometry checks and dataset statistics must come from deterministic Python functions, not an LLM's unsupported calculation.
- Treat embeddings/vector retrieval as retrieval, not proof that an answer is correct.
- State clearly when Gemini is optional, unavailable, or not end-to-end verified.
- Never describe a transient in-memory collection or fallback-to-first-documents path as persistent semantic RAG.

## Safety and secrets
- Never print, commit or expose API keys, tokens, credentials or private environment values.
- Keep secrets in environment variables or ignored local configuration.
- Respect image-source licensing and attribution requirements.

## Interview-learning requirement
For non-trivial components, explain:
1. What it does.
2. Why it exists.
3. Inputs and exact formats.
4. Outputs and exact formats.
5. Which component consumes the output.
6. Key technical decisions and alternatives.
7. How correctness is verified.
8. Known limitations and likely interview questions.
