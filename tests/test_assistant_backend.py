"""Tests for the grounded assistant without external Groq or keyring access."""
from __future__ import annotations

import json
from pathlib import Path

import requests

from backend.groq_client import (
    GroqAuthenticationError,
    GroqClient,
    GroqModel,
    GroqModelUnavailableError,
    GroqNetworkError,
    GroqRateLimitError,
)
from backend.main import ChatRequest, KeyRequest, create_app
from backend.retrieval import ProjectEvidenceIndex


class FakeKeyStore:
    def __init__(self, key: str | None = None) -> None:
        self.key = key

    def get(self) -> str | None:
        return self.key

    def set(self, value: str) -> None:
        self.key = value

    def delete(self) -> None:
        self.key = None


class FakeGroq:
    def __init__(self, key: str | None) -> None:
        self.key = key

    def list_models(self) -> list[GroqModel]:
        if self.key == "invalid-key":
            raise GroqAuthenticationError("Groq rejected the configured API key.")
        return [GroqModel("test-model", "test")]

    def complete(self, model: str, messages: list[dict[str, str]]) -> str:
        assert model == "test-model"
        assert "README.md" in messages[-1]["content"]
        return "VERIFIED FACTS\n- The repository contains the supplied test evidence. [README.md]"


class ToolCallingFake(FakeGroq):
    def complete_with_tools(self, model, messages, tools, execute_tool):
        assert any(item["function"]["name"] == "class_coverage_audit" for item in tools)
        result = execute_tool("class_coverage_audit", {})
        assert "class_counts" in result
        return "VERIFIED FACTS\n- Tool output was computed from COCO. [annotations/fresh_instances_cleaned.json]", [{"tool": "class_coverage_audit", "status": "complete"}]


def write_project(root: Path) -> None:
    (root / "docs").mkdir()
    (root / "annotations").mkdir()
    (root / "README.md").write_text("# Augle\n\nThe verified dataset is deliberately small.", encoding="utf-8")
    (root / "DECISIONS.md").write_text("# Decisions\n\nPseudo-labels require review.", encoding="utf-8")
    (root / "annotations" / "fresh_instances_cleaned.json").write_text(
        json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8"
    )


def endpoint(app, path: str, method: str):
    """Call the route handler directly; HTTP transport is validated by the browser smoke check."""
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"Route not found: {method} {path}")


def test_index_updates_changed_and_deleted_documents(tmp_path: Path) -> None:
    write_project(tmp_path)
    index = ProjectEvidenceIndex(tmp_path, tmp_path / ".state", vector_enabled=False)
    assert index.sync() >= 3
    assert index.search("pseudo labels")
    (tmp_path / "DECISIONS.md").write_text("# Decisions\n\nThe new policy is source attribution.", encoding="utf-8")
    index.sync()
    assert index.search("source attribution")[0].source_path == "DECISIONS.md"
    (tmp_path / "DECISIONS.md").unlink()
    index.sync()
    assert all(chunk.source_path != "DECISIONS.md" for chunk in index._load_chunks())


def test_settings_chat_sources_and_persistent_conversation(tmp_path: Path) -> None:
    write_project(tmp_path)
    keys = FakeKeyStore()
    app = create_app(tmp_path, key_store=keys, client_factory=FakeGroq, vector_enabled=False)
    initial = endpoint(app, "/api/settings/groq", "GET")()
    assert initial == {"configured": False, "key_masked": None, "source": "credential_manager"}
    configured = endpoint(app, "/api/settings/groq", "PUT")(KeyRequest(api_key="test-secret-1234"))
    assert "test-secret-1234" not in json.dumps(configured)
    assert configured["key_masked"].endswith("1234")
    assert endpoint(app, "/api/models", "GET")()["models"][0]["id"] == "test-model"
    conversation = endpoint(app, "/api/conversations", "POST")()
    reply = endpoint(app, "/api/conversations/{conversation_id}/messages", "POST")(
        conversation["id"], ChatRequest(content="What is verified?", model="test-model")
    )
    assert reply["sources"]
    recovered = endpoint(app, "/api/conversations/{conversation_id}", "GET")(conversation["id"])
    assert [message["role"] for message in recovered["messages"]] == ["user", "assistant"]
    assert "test-secret-1234" not in recovered["messages"][1]["content"]
    endpoint(app, "/api/settings/groq", "PUT")(KeyRequest(api_key="replacement-key-5678"))
    removed = endpoint(app, "/api/settings/groq", "DELETE")()
    assert removed["configured"] is False
    assert keys.get() is None


def test_missing_provider_persists_a_grounded_unavailable_message(tmp_path: Path) -> None:
    write_project(tmp_path)
    app = create_app(tmp_path, key_store=FakeKeyStore(), client_factory=FakeGroq, vector_enabled=False)
    conversation = endpoint(app, "/api/conversations", "POST")()
    reply = endpoint(app, "/api/conversations/{conversation_id}/messages", "POST")(
        conversation["id"], ChatRequest(content="What is verified?")
    )
    assert reply["status"] == "provider_unavailable"
    assert reply["error_code"] == "provider_not_configured"
    assert reply["sources"]


def test_tool_calling_is_allowlisted_and_activity_is_persisted(tmp_path: Path) -> None:
    write_project(tmp_path)
    app = create_app(tmp_path, key_store=FakeKeyStore("test-key"), client_factory=ToolCallingFake, vector_enabled=False)
    conversation = endpoint(app, "/api/conversations", "POST")()
    reply = endpoint(app, "/api/conversations/{conversation_id}/messages", "POST")(
        conversation["id"], ChatRequest(content="Check class coverage", model="test-model")
    )
    assert reply["activity"] == [{"tool": "class_coverage_audit", "status": "complete"}]
    persisted = endpoint(app, "/api/conversations/{conversation_id}", "GET")(conversation["id"])
    assert persisted["messages"][-1]["activity"] == reply["activity"]


class FakeResponse:
    def __init__(self, status_code: int, text: str = "error") -> None:
        self.status_code, self.text = status_code, text


class FakeSession:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code

    def request(self, *args, **kwargs):
        return FakeResponse(self.status_code)


class NetworkFailureSession:
    def request(self, *args, **kwargs):
        raise requests.ConnectionError("offline")


def test_groq_client_maps_invalid_key_and_rate_limit() -> None:
    try:
        GroqClient("key", session=FakeSession(401)).list_models()
    except GroqAuthenticationError:
        pass
    else:
        raise AssertionError("Expected authentication error")
    try:
        GroqClient("key", session=FakeSession(429)).list_models()
    except GroqRateLimitError:
        pass
    else:
        raise AssertionError("Expected rate-limit error")
    try:
        GroqClient("key", session=FakeSession(404)).list_models()
    except GroqModelUnavailableError:
        pass
    else:
        raise AssertionError("Expected unavailable-model error")
    try:
        GroqClient("key", session=NetworkFailureSession()).list_models()
    except GroqNetworkError:
        pass
    else:
        raise AssertionError("Expected network error")


def test_overview_endpoint_returns_deterministic_summary_and_handles_missing_files(tmp_path: Path) -> None:
    write_project(tmp_path)
    app = create_app(tmp_path, key_store=FakeKeyStore(), client_factory=FakeGroq, vector_enabled=False)
    overview = endpoint(app, "/api/overview", "GET")()
    assert overview["index"]["chunk_count"] >= 3
    assert "README.md" in overview["index"]["sources"]
    assert overview["dataset"]["available"] is True
    assert overview["small_boxes"]["available"] is True
    assert overview["provenance"]["available"] is False
    assert overview["training"]["available"] is False


def test_frontend_has_real_loading_error_and_source_bindings() -> None:
    script = (Path(__file__).parents[1] / "frontend" / "app.js").read_text(encoding="utf-8")
    page = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    styles = (Path(__file__).parents[1] / "frontend" / "styles.css").read_text(encoding="utf-8")
    assert "/api/conversations" in script
    assert "/api/overview" in script
    assert "Retrieving current project evidence" in script
    assert "Sources:" in script
    assert "$('#inspector').hidden = !isWorkspace" in script
    assert "md-editor-panel" in script
    assert "renderMarkdownBlocks" in script
    assert "setComposerMode" in script
    assert "Groq settings" in page
    assert "ProjectIQ" in page
    assert "openai/gpt-oss-120b" in page
    assert "theme-capsule" in page
    assert "composerTabPreview" in page
    assert "Space Grotesk" not in page
    assert "#FAFAF8" in styles
    assert "#2563EB" in styles
    assert "Geist" in styles
    assert "Space Grotesk" not in styles
    assert ".theme-capsule" in styles
    assert ".md-table" in styles
    assert ".md-editor-panel" in styles


def test_groq_client_filters_to_single_model_and_sanitizes_tool_history() -> None:
    class MultiModelSession:
        def __init__(self) -> None:
            self.calls = []

        def request(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs.get("json")))

            class Resp:
                def __init__(self, status_code, payload):
                    self.status_code = status_code
                    self._payload = payload
                    self.text = json.dumps(payload)

                def json(self):
                    return self._payload

            if method == "GET":
                return Resp(200, {
                    "data": [
                        {"id": "whisper-large-v3"},
                        {"id": "playai-tts"},
                        {"id": "llama-3.3-70b-versatile"},
                        {"id": "openai/gpt-oss-120b", "owned_by": "OpenAI"},
                    ]
                })
            payload = kwargs["json"]
            if len(payload["messages"]) == 1:
                return Resp(200, {"choices": [{"message": {"role": "assistant", "content": None, "reasoning": "internal", "tool_calls": [{"id": "c1", "function": {"name": "small_box_audit", "arguments": "{}"}}]}}]})
            assert "tools" not in payload
            assert "reasoning" not in payload["messages"][1]
            return Resp(200, {"choices": [{"message": {"role": "assistant", "content": "Done."}}]})

    session = MultiModelSession()
    client = GroqClient("key", session=session)
    models = client.list_models()
    assert [m.id for m in models] == ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    text, activity = client.complete_with_tools(
        "openai/gpt-oss-120b",
        [{"role": "user", "content": "Check small boxes"}],
        [],
        lambda name, args: {"flagged_count": 0},
    )
    assert text == "Done."
    assert activity == [{"tool": "small_box_audit", "status": "complete"}]


def test_dotenv_key_loading_and_conversation_title(tmp_path: Path) -> None:
    write_project(tmp_path)
    (tmp_path / ".env").write_text('GROQ_API_KEY="gsk_dotenv_test_9876"\n', encoding="utf-8")
    app = create_app(tmp_path, key_store=FakeKeyStore(), client_factory=FakeGroq, vector_enabled=False)
    settings = endpoint(app, "/api/settings/groq", "GET")()
    assert settings["configured"] is True
    assert settings["source"] == "environment"
    assert settings["key_masked"].endswith("9876")
    conv = endpoint(app, "/api/conversations", "POST")()
    endpoint(app, "/api/conversations/{conversation_id}/messages", "POST")(
        conv["id"], ChatRequest(content="What is verified in this project?", model="test-model")
    )
    listed = endpoint(app, "/api/conversations", "GET")()
    assert listed[0]["title"] == "What is verified in this project?"
