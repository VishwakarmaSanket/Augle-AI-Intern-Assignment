# Changelog

## 2026-12-07 - Grounded Groq Assistant foundation

- Added a FastAPI backend and served browser chat interface with persisted conversations, source references, loading/error states, suggested questions, model selection, and settings.
- Replaced the assistant direction's optional Gemini generation path with a backend-only Groq client using dynamic model discovery and safe provider error mapping.
- Added OS credential-store integration, masked settings responses, and no-key operation without storing credentials in SQLite or chat activity.
- Added a persistent, metadata-bearing project evidence index with source hashing and stale-document deletion. It reuses `llm_auditor` deterministic summaries and avoids indexing binary/model artifacts.
- Added mocked provider, retrieval lifecycle, persistence, settings, and UI binding tests. No COCO source, images, checkpoints, or training configuration were changed.
- Recorded the audit and implementation limits in `AI_ASSISTANT_GAP_REPORT.md` and `AI_ASSISTANT.md`.
