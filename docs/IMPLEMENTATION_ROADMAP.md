# Augle AI Implementation Roadmap

Audit basis: repository source, tests, README, decisions register, artifacts, and Git status inspected 7 December 2026. No source modifications were present at audit start. The supplied project rules make `AGENTS.md` authoritative for safety and require the assignment PDF for assignment claims.

## Phase 1 — Repository safety and correctness
- Objective: correct known data-loss hazards and establish verified baseline.
- Existing functionality: collector, COCO cleaning, geometry transforms, group splits, detector, inference, audit tools, and 41 tests are present.
- Required changes: preserve annotations during `--skip-model`; validate persistence behavior; verify fresh corpus and tracked artifacts. No cleanup deletions without reference analysis.
- Files involved: `collect_and_annotate.py`, `tests/test_collector_contracts.py`, this roadmap, `docs/CHANGELOG.md`.
- Dependencies: none.
- Acceptance: existing COCO annotations survive skip-model collection; tests pass; no source data rewritten by tests.
- Tests required: collector regression and complete pytest suite.
- Status: In progress.

## Phase 2 — Annotation and verified data workflow
- Objective: resolve review status integrity and make review-to-cleaning workflow coherent.
- Existing functionality: CSV review, OpenCV box editor, COCO cleaner, fresh set of 150 unique images and cleaned subset of 12 images / 27 boxes.
- Required changes: inspect current schemas/defaults; improve interfaces or documentation where safe; human-review remaining images remains manual.
- Files involved: `audit_dataset.py`, `clean_coco_dataset.py`, `annotations/`, `audit_output/`, tests, docs.
- Dependencies: Phase 1; human decisions for labels.
- Acceptance: only explicitly verified records enter cleaned ground truth; source artifacts preserved; cleaner produces deterministic validation report.
- Tests required: annotation review/cleaner tests and schema checks.
- Status: Not started.

## Phase 3 — ML evaluation and reproducibility
- Objective: verify current detector pipeline and evaluation from actual artifacts.
- Existing functionality: custom GridDetector, training, group-aware split helpers, inference and metrics.
- Required changes: reconcile actual training configuration/results, leaks/collisions, checkpoint metadata; do not tune on held-out test.
- Files involved: `train.py`, `dataset.py`, `predict.py`, `visualize_predictions.py`, `runs/`, tests, model card.
- Dependencies: Phase 2 verified labels.
- Acceptance: documented metrics trace to persisted output; split groups remain isolated; inference verified.
- Tests required: detector, split, inference tests.
- Status: Not started.

## Phase 4 — Backend and persistent activity
- Objective: expose real project state through API and persist actual runtime events.
- Existing functionality: command-line Python pipeline only; no application API observed.
- Required changes: FastAPI schemas/endpoints, SQLite event/job records, safe file access, structured errors, integration with real pipeline services.
- Files involved: new `backend/` package, backend tests, dependencies/configuration.
- Dependencies: audited data/service contracts.
- Acceptance: state is sourced from repository artifacts; events survive restart; failures are explicit.
- Tests required: endpoint, persistence, validation, and job failure tests.
- Status: Not started.

## Phase 5 — Frontend workbench
- Objective: responsive dashboard, dataset/review, models, experiments, inference, reports, timeline, settings.
- Existing functionality: no frontend observed.
- Required changes: TypeScript application communicating with backend; annotation UI must preserve human verification semantics.
- Files involved: new `frontend/` app and UI tests.
- Dependencies: Phase 4 API contracts.
- Acceptance: values load from API; loading/empty/error states work; annotation edits persist through API.
- Tests required: frontend unit/component tests and production build.
- Status: Not started.

## Phase 6 — Groq assistant and secure settings
- Objective: provide optional grounded language assistance and dynamic model discovery.
- Existing functionality at audit start: optional Gemini path in `llm_auditor.py`; no Groq integration observed. The delivered foundation replaces that provider path with Groq.
- Required changes: backend-only credential handling, keyring/session policy, model listing, connection test, grounded assistant citations, mocked errors.
- Files involved: backend Groq service/settings, frontend settings/assistant, `.env.example`, tests/docs.
- Dependencies: backend and frontend.
- Acceptance: key never returned to frontend or logged; core app functions without Groq; model list fetched dynamically.
- Tests required: mocked missing/invalid/rate-limit/network/model errors.
- Status: Foundation implemented and mocked-unit-tested on 7 December 2026. The delivered scope is a local assistant slice: backend-only Groq REST client, Windows credential-manager boundary, dynamic models, persistent evidence index/conversations, source-attributed chat UI, and mocked failure coverage. Live credential-manager/Groq verification remains user-dependent; broader workbench features remain separate Phase 4/5 work.

## Phase 7 — Documentation and release verification
- Objective: document reproducible setup and honestly report limitations.
- Existing functionality: README and decisions register; no full-stack docs.
- Required changes: architecture, data workflow, model card, API, development, changelog; verify startup, tests, Git hygiene.
- Files involved: `README.md`, `docs/`, `.gitignore`, configs.
- Dependencies: prior phases.
- Acceptance: documented commands run; all completion claims tied to observed evidence.
- Tests required: complete backend/frontend suites, build/lint, dataset integrity and smoke checks.
- Status: Not started.

## Audit observations
- Fresh images: 150 files and 150 unique SHA-256 hashes; cleaned fresh COCO: 12 images and 27 annotations (observed locally).
- README describes CLI-first Python pipeline; no frontend/backend application files were found in tracked source listing.
- Test files cover collector, cleaner/reviewer, transforms, splitting, detector/inference, auditor.
- Git working tree was clean at audit start; origin is `augle-ai-ml-engineering-assignment`.
- `DECISIONS.md` records unresolved historical issues for legacy data. These are not silently treated as current fresh-data facts.
- Assignment PDF exists under `docs/`; its requirements must be consulted before claiming compliance.
