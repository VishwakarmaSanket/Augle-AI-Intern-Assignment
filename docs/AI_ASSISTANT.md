# Augle AI Project Assistant

## What it does

The Project Assistant is a read-only, project-aware chat application. It retrieves current repository documentation and deterministic summaries of the verified COCO, cleaning, split, metrics and evaluation artifacts. If a Groq credential is configured, it asks Groq to synthesize an answer strictly from those retrieved chunks. Every response stores source references with the conversation.

It is not an annotation editor, trainer, checkpoint manager, or action agent. It never writes source COCO, images, model files, training configuration, or audit artifacts.

## Architecture and formats

```text
Whitelisted Markdown + deterministic JSON summaries
  -> chunked evidence records {id, text, path, type, section, modified_at, content_hash}
  -> persistent Chroma vectors (when available) or query-sensitive lexical retrieval
  -> retrieved context + source references
  -> backend-only Groq chat completion
  -> SQLite message record {conversation_id, role, content, status, error_code, sources, created_at}
  -> browser chat UI
```

- `backend/retrieval.py` accepts project paths and produces `EvidenceChunk` values. It only indexes Markdown and selected JSON summaries. Images, PDFs, checkpoints, raw binary data, and unverified proposal data are not embedded as text.
- `backend/groq_client.py` accepts a key, selected model ID, and OpenAI-style message array. It calls Groq's `GET /openai/v1/models` endpoint for live model discovery and `POST /openai/v1/chat/completions` for answers. Its result is text or a safe error category.
- `backend/assistant_service.py` consumes retrieved evidence and returns `{content, status, error_code, sources}`. Its prompt requires **VERIFIED FACTS**, **MISSING INFORMATION**, and **RECOMMENDATIONS**, preventing evidence-free numerical claims.
- When Groq requests a tool, the backend executes at most four calls from the allowlisted `small_box_audit`, `class_coverage_audit`, `training_metrics_summary`, and `provenance_summary` functions in `llm_auditor.py`. Tool inputs cannot choose paths and have no write capability. Tool name/status are persisted as message activity.
- `backend/conversations.py` consumes those values and persists them in `.augle/assistant.sqlite3`. No API key field exists in that schema.
- `frontend/` consumes only `/api/*` responses. It provides new and persisted conversations, loading/error states, suggested questions, source display, model selection and Groq settings.

## Evidence lifecycle

`ProjectEvidenceIndex.sync()` hashes every allowed source. New/changed source chunks receive new IDs; obsolete IDs are removed from the Chroma collection and manifest. The manifest is retained in `.augle/assistant_index/` for a query-sensitive lexical fallback when embeddings cannot run. This is persistent retrieval, not an in-memory collection or a first-document fallback.

Deterministic facts are intentionally derived through `llm_auditor.py` helpers or persisted JSON artifacts; the language model only explains retrieved evidence. Grounding DINO proposals remain proposals unless a retrieved source explicitly says they were human verified.

## Credential handling

The browser submits a key only to the local backend `PUT /api/settings/groq`. The backend tests it with model discovery and writes it to the operating system credential manager through `keyring`; it is never returned, written to SQLite, placed in a conversation, or logged. API responses expose only a final-four-character mask. `DELETE /api/settings/groq` removes a locally stored credential. A deployment may instead provide `GROQ_API_KEY`; that environment-owned key is read only and is never overridden or revealed.

`keyring` uses Windows Credential Manager in the primary Windows environment. It is a small cross-platform abstraction, preferable to custom encryption or plaintext files; it adds no GPU requirement and works on CPU-only Windows. `FastAPI`/`uvicorn` supply the local HTTP server and do not affect the ML pipeline.

## Run on Windows

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. In **Groq settings**, paste a Groq API key and save it. The app validates the key, fetches available models dynamically, and populates the selector. Without a key, project evidence retrieval and conversation persistence still work; the interface clearly marks that no model-generated response was produced.

## Verification and limitations

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The assistant tests mock Groq and the OS key store, so they require no personal credential. They cover key masking/add/update/removal, model discovery, invalid-key/rate-limit/network/unavailable-model errors, evidence updates/deletions, grounded source references, unavailable-provider persistence, persisted tool activity, conversation restart retrieval, and UI bindings.

Live Groq calls and Windows Credential Manager behavior are not claimed as verified until a user supplies a real key locally. PDF text is also excluded until a reproducible extractor is installed; it is not silently treated as indexed project evidence.

## Interview guide

**Why RAG rather than a generic chatbot?** The project has factual, changing artifacts such as metrics and review status. Retrieval passes only relevant evidence to the model and makes its sources inspectable. An alternative is a manually maintained knowledge base, which is easier initially but drifts from JSON artifacts.

**Why SQLite?** It is built into Python, survives restarts, needs no service process and is appropriate for this single-user local workbench. A multi-user deployment would replace it with a managed database and authenticated ownership.

**How is correctness checked?** Tests assert changed/deleted evidence behavior, source references, provider failures, credential masking and persisted conversations. Model prose itself is constrained and must be reviewed; retrieval is not proof of a claim.

**Known limitation:** semantic Chroma retrieval depends on the already-pinned local SentenceTransformer model. When it is unavailable, the application uses a query-sensitive lexical fallback and does not claim semantic retrieval.
