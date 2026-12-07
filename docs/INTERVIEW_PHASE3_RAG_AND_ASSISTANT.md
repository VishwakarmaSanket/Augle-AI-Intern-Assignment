# Phase 3 Deep Dive — Deterministic Auditor, ChromaDB RAG & ProjectIQ Assistant

Covers [`llm_auditor.py`](../llm_auditor.py), [`backend/`](../backend/main.py), [`frontend/`](../frontend/index.html), and [`tests/test_auditor.py`](../tests/test_auditor.py) / [`tests/test_assistant_backend.py`](../tests/test_assistant_backend.py).

---

## 1. Core Design Principle: Deterministic Facts + Grounded LLM Synthesis

> **Golden Rule (D-011 / D-012):** Never ask an LLM to count JSON records, compute pixel areas, or guess metrics. Exact numbers come from deterministic Python tools; vector search retrieves evidence chunks; the LLM only synthesizes and explains verified tool outputs and cited chunks.

---

## 2. Offline Auditor & RAG CLI (`llm_auditor.py`)

### 1) What it does
Provides four deterministic read-only audit tools and an offline ChromaDB + `SentenceTransformer("all-MiniLM-L6-v2")` evidence retriever.

### 2) Four Deterministic Audit Tools (`execute_auditor_tool`)
1. `small_box_audit` (`tool_small_boxes`): Finds verified COCO boxes whose area ratio `(w * h) / (img_w * img_h)` is `< 0.002` (`0.2%`). Currently `flagged_count = 0`.
2. `class_coverage_audit` (`tool_class_imbalance`): Reports class counts (`industrial_robotic_arm: 27`), `imbalance_ratio: 1.0`, `images_without_boxes: 0`, `empty_image_rate: 0.0`, and `mean_boxes_per_image: 2.25`, with a methodological note that single-class datasets cannot measure inter-class imbalance.
3. `provenance_summary` (`tool_provenance_summary`): Aggregates `source_records` (`150`), `unique_source_groups` (`109`), D-019 license counts (`11` licenses), download fallback modes (`148` original, `2` `thumbnail_fallback`), and `cleaning_report.json`.
4. `training_metrics_summary` (`tool_training_summary`): Reports `epochs_completed` (`25`), `best_epoch` (`23`), `best_val_loss` (`3.81726`), `last_epoch`, and stripped `evaluation.json` (without long `pr_curve_iou50` arrays).

### 3) Engineering bugs we fixed in `llm_auditor.py`
1. **ChromaDB / PostHog telemetry signature mismatch:** `chromadb==0.5.23` + `posthog==8.11.1` raised `TypeError: capture() takes 1 positional argument but 3 were given` even when `anonymized_telemetry=False`. Fixed cleanly via `build_chroma_settings()` injecting a no-op `ProductTelemetryClient` subclass (`_NoOpTelemetry`) via `chroma_product_telemetry_impl`.
2. **RAG chunk granularity & fallback:** Split the oversized `Provenance summary` blob into focused `"License breakdown and provenance summary"` and `"Cleaning verification report"` chunks, added `"Training summary"`, increased `n_results` from `4` to `min(6, len(docs))`, and replaced the query-ignoring `docs[:4]` fallback with `_lexical_rank()` (query-token overlap).

---

## 3. ProjectIQ Web Workbench (`backend/` & `frontend/`)

### 1) Architecture & Data Flow
```text
Browser UI (frontend/index.html + app.js + styles.css)
  │  HTTP JSON (/api/settings/groq, /api/models, /api/conversations, /api/overview)
  ▼
FastAPI (backend/main.py)
  ├─► Credential Boundary (backend/key_store.py): OS env / .env / Windows Credential Manager (keyring)
  ├─► Evidence Index (backend/retrieval.py): SHA-256 manifest + persistent ChromaDB + lexical fallback
  ├─► SQLite Store (backend/conversations.py): conversations & messages (never stores API keys)
  └─► AssistantService (backend/assistant_service.py) -> GroqClient (backend/groq_client.py)
        └─► Bounded tool calling (<= 4 allowlisted read-only tools from llm_auditor.py)
```

### 2) Key Backend Decisions
- **Allowlisted read-only tools (`auditor_tool_definitions`):** Groq cannot specify file paths or mutate disk state; `execute_auditor_tool(name, root, arguments)` maps tool names strictly to fixed project paths.
- **Persistent incremental RAG (`ProjectEvidenceIndex`):** Hashes whitelisted Markdown docs (`README.md`, `DECISIONS.md`, `docs/*.md`) + deterministic artifact summaries (excluding binaries, images, `.pt` checkpoints, and raw unverified proposals). On `sync()`, stale chunk IDs are deleted and only new/changed chunks are embedded, caching the `SentenceTransformer` instance in memory.
- **Groq compatibility (`GroqClient`):**
  - `list_models()` filters out audio/TTS/guard models (`whisper`, `tts`, `orpheus`, `guard`, `safeguard`) and orders `openai/gpt-oss-120b` first.
  - `complete_with_tools()` sanitizes returned assistant messages (stripping non-OpenAI fields like `reasoning`), runs final synthesis without `tools` so `content` is never `None`, and falls back to `complete()` if Groq raises `tool_use_failed`.
- **Secret isolation (`key_store.py`):** Reads `GROQ_API_KEY` from process environment or project `.env` (scoped to `paths.root / ".env"` so `tmp_path` tests stay isolated), or Windows Credential Manager (`keyring`), returning only masked last-4-character previews to the browser.

### 3) Key Frontend Decisions
- **XSS-safe GFM Markdown Renderer & Live Editor:** Built a dependency-free Markdown parser supporting headings, GFM tables, fenced code blocks with copy buttons, nested lists, blockquotes, safe `http(s)` links, `[file]` citation pills, and word-boundary-safe italics (so `snake_case` filenames like `fresh_instances_cleaned.json` never break). Includes a live **Markdown Editor** per AI card and **Write / Preview** tabs in the composer.
- **Exclusive System Overview & Capsule Theme Switch:** Explicit `[hidden] { display: none !important; }` ensures switching to **System Overview** hides both chat and the right **Evidence Context** panel so overview cards fill the main workspace.

---

## 4. Verification & Known Limitations
- **Verified:** `13` unit & integration tests in `tests/test_auditor.py` and `tests/test_assistant_backend.py` (with mocked `FakeGroq` / `FakeSession` / `FakeKeyStore`), Node verification of the Markdown XSS/table parser, and in-process FastAPI `TestClient` smoke checks (`/`, `/api/settings/groq`, `/api/overview` with `313` indexed chunks).
- **Honest Limitation:** Live HTTPS calls to `api.groq.com` were not executed inside the offline sandbox; live provider synthesis should be run locally with `uvicorn` and a valid `GROQ_API_KEY`.
