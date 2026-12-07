"""FastAPI application exposing the real project-aware assistant and its static UI."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import llm_auditor
from .assistant_service import AssistantService
from .config import ProjectPaths
from .conversations import ConversationStore
from .groq_client import DEFAULT_GROQ_MODEL, GroqClient, GroqError
from .key_store import KeyStore, KeyStoreError, SystemKeyStore, environment_key, mask_key
from .retrieval import ProjectEvidenceIndex


class KeyRequest(BaseModel):
    api_key: Annotated[str, Field(min_length=8)]


class ChatRequest(BaseModel):
    content: Annotated[str, Field(min_length=1, max_length=8_000)]
    model: str | None = None


def create_app(root: Path | None = None, key_store: KeyStore | None = None, client_factory=GroqClient, vector_enabled: bool = True) -> FastAPI:
    paths = ProjectPaths((root or Path(__file__).resolve().parents[1]).resolve())
    store = ConversationStore(paths.database)
    credential_store = key_store or SystemKeyStore()
    index = ProjectEvidenceIndex(paths.root, paths.index_dir, vector_enabled=vector_enabled)
    assistant = AssistantService(index, client_factory)
    app = FastAPI(title="Augle AI Assistant", version="0.1.0")

    env_path = paths.root / ".env"

    def configured_key() -> tuple[str | None, str]:
        env = environment_key(env_path)
        if env:
            return env, "environment"
        try:
            return credential_store.get(), "credential_manager"
        except KeyStoreError:
            return None, "unavailable"

    @app.get("/api/settings/groq")
    def groq_settings() -> dict:
        key, source = configured_key()
        return {"configured": bool(key), "key_masked": mask_key(key), "source": source}

    @app.put("/api/settings/groq")
    def put_groq_key(request: KeyRequest) -> dict:
        try:
            # Validate before persistence and dynamically discover models.
            models = client_factory(request.api_key).list_models()
            credential_store.set(request.api_key)
        except GroqError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": str(exc)}) from exc
        except KeyStoreError as exc:
            raise HTTPException(status_code=503, detail={"code": "credential_store_unavailable", "message": str(exc)}) from exc
        return {"configured": True, "key_masked": mask_key(request.api_key), "models": [model.__dict__ for model in models]}

    @app.delete("/api/settings/groq")
    def delete_groq_key() -> dict:
        try:
            credential_store.delete()
        except KeyStoreError as exc:
            raise HTTPException(status_code=503, detail={"code": "credential_store_unavailable", "message": str(exc)}) from exc
        env = environment_key(env_path)
        return {"configured": bool(env), "key_masked": mask_key(env), "source": "environment" if env else "none"}

    @app.get("/api/models")
    def models() -> dict:
        key, _ = configured_key()
        try:
            return {"models": [model.__dict__ for model in client_factory(key).list_models()]}
        except GroqError as exc:
            raise HTTPException(status_code=503 if exc.code == "provider_not_configured" else 502, detail={"code": exc.code, "message": str(exc)}) from exc

    @app.post("/api/conversations")
    def new_conversation() -> dict:
        return store.create()

    @app.get("/api/conversations")
    def conversations() -> list[dict]:
        return store.list()

    @app.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: str) -> dict:
        result = store.get(conversation_id)
        if not result:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return result

    @app.post("/api/conversations/{conversation_id}/messages")
    def send_message(conversation_id: str, request: ChatRequest) -> dict:
        existing = store.get(conversation_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        key, _ = configured_key()
        prior_messages = existing.get("messages", [])
        if existing.get("title") == "New conversation":
            store.update_title(conversation_id, request.content)
        store.add_message(conversation_id, "user", request.content)
        selected_model = request.model or DEFAULT_GROQ_MODEL
        answer = assistant.answer(request.content, selected_model, key, history=prior_messages)
        message = store.add_message(conversation_id, "assistant", answer.content, answer.status, answer.error_code, answer.sources, answer.activity)
        return message

    @app.get("/api/overview")
    def overview() -> dict:
        index.sync()
        chunks = index._load_chunks()
        sources = sorted({chunk.source_path for chunk in chunks})

        def safe_tool(name: str, required_file: Path) -> dict:
            if not required_file.is_file():
                return {"available": False}
            result = llm_auditor.execute_auditor_tool(name, paths.root, {})
            return {"available": "error" not in result, **result}

        return {
            "index": {
                "chunk_count": len(chunks),
                "source_count": len(sources),
                "sources": sources,
            },
            "dataset": safe_tool("class_coverage_audit", paths.root / "annotations/fresh_instances_cleaned.json"),
            "small_boxes": safe_tool("small_box_audit", paths.root / "annotations/fresh_instances_cleaned.json"),
            "provenance": safe_tool("provenance_summary", paths.root / "data/fresh_sources.json"),
            "training": safe_tool("training_metrics_summary", paths.root / "runs/fresh/detector_metrics.json"),
        }

    @app.get("/")
    def frontend() -> FileResponse:
        return FileResponse(paths.frontend_dir / "index.html")

    @app.get("/{asset_path:path}")
    def frontend_assets(asset_path: str):
        target = (paths.frontend_dir / asset_path).resolve()
        if paths.frontend_dir.resolve() not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(target)

    return app


app = create_app()
