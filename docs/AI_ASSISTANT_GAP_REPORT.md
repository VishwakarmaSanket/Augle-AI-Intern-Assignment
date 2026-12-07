# AI Assistant Requirements Gap Report

**Audit date:** 7 December 2026  
**Scope:** the existing repository and the AI Assistant requirements supplied for this change.

## Evidence labels

- **ASSIGNMENT REQUIREMENT:** The inspected assignment PDF requires an LLM-driven RAG auditor that ingests COCO plus training metrics, chunks/embeds vector-store documents, grounds natural-language responses, and exposes custom Python tool calls for at least two audit scenarios. The assistant implementation addresses that requirement with Groq as its single provider.
- **PROJECT DECISION:** `DECISIONS.md` D-012 classifies the existing retrieval/LLM path as experimental.
- **OBSERVED IMPLEMENTATION:** Confirmed from current files.
- **RECOMMENDATION:** The implementation direction adopted here.

## Current components

| Component | Observed behaviour | Inputs / outputs / consumer | Status and gap |
|---|---|---|---|
| `llm_auditor.py` deterministic tools | Computes COCO, provenance and training summaries. | COCO/JSON artifacts in; dictionaries and CLI JSON out; used by its own CLI. | **OBSERVED IMPLEMENTATION:** useful and reusable evidence functions. It has no HTTP API or source-level citations. |
| `build_documents` | Serializes per-image and artifact summaries into strings. | Paths in; `list[str]` out; passed to `answer_query`. | **OBSERVED IMPLEMENTATION:** documents have no durable IDs, source path/section metadata, or chunk boundaries. |
| Chroma/SentenceTransformer path | Creates/gets one collection, deletes every existing ID, and indexes all documents on each query. | Strings/query in; top four strings out. | **PROJECT DECISION:** not a verified persistent RAG system. It cannot detect changed/deleted sources and loses provenance metadata. |
| Fallback retrieval | Returns the first four documents after any retrieval exception. | Query ignored; strings out. | **OBSERVED IMPLEMENTATION:** unsuitable as semantic retrieval and can produce unrelated evidence. |
| Gemini path | Reads `GEMINI_API_KEY` and sends a fixed prompt to Gemini. | Env key/context/query in; text out. | **OBSERVED IMPLEMENTATION:** optional, untested end-to-end, no model discovery or settings management. It is not retained as a duplicate provider. |
| Tests | `tests/test_auditor.py` covers deterministic functions and the no-Gemini fallback. | Fixture files in; assertions out. | **OBSERVED IMPLEMENTATION:** no provider, persistence, RAG-update, API, or UI coverage. |
| Application UI/API | No frontend or backend package exists. | N/A | **OBSERVED IMPLEMENTATION:** chat, settings, persistence, loading/error states and an integration boundary are all missing. |

## Gap resolution

**RECOMMENDATION implemented in this change:** retain `llm_auditor` as deterministic evidence production and Groq tool definitions; add a backend-owned persistent evidence index, a Groq REST client with bounded function calling, an OS credential-store boundary, SQLite conversations/activity, a FastAPI API, and a functional static web client. The index excludes images, checkpoints and other binary/generated artifacts; it indexes whitelisted project documentation plus deterministic artifact summaries. The assistant returns source references and labels unavailable provider state instead of inventing an answer.

## Known limits after this foundation

- A real Groq key is intentionally not available in this repository, so live Groq authentication and generated answers cannot be claimed as verified.
- The assignment PDF was inspected for requirements but remains excluded from the index until a durable text-extraction policy is added.
- The UI is a dependency-free static client served by FastAPI rather than a separate TypeScript application, which keeps this CPU/Windows project launchable without a Node toolchain.
