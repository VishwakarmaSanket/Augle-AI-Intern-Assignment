"""Small, mockable Groq REST client using documented OpenAI-compatible endpoints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_NON_CHAT_MODEL_MARKERS = ("whisper", "tts", "orpheus", "guard", "safeguard")


class GroqError(RuntimeError):
    code = "provider_error"


class GroqConfigurationError(GroqError):
    code = "provider_not_configured"


class GroqAuthenticationError(GroqError):
    code = "invalid_api_key"


class GroqRateLimitError(GroqError):
    code = "rate_limited"


class GroqNetworkError(GroqError):
    code = "network_error"


class GroqModelUnavailableError(GroqError):
    code = "model_unavailable"


@dataclass(frozen=True)
class GroqModel:
    id: str
    owned_by: str | None = None


class GroqClient:
    """Calls Groq only from the backend and translates safe, user-facing errors."""

    def __init__(self, api_key: str | None, session: requests.Session | None = None) -> None:
        self.api_key = api_key
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise GroqConfigurationError("A Groq API key has not been configured.")
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        try:
            response = self.session.request(
                method, f"{BASE_URL}{path}", headers=self._headers(), timeout=45, **kwargs
            )
        except requests.RequestException as exc:
            raise GroqNetworkError("Unable to reach Groq. Check the network and try again.") from exc
        if response.status_code in (401, 403):
            raise GroqAuthenticationError("Groq rejected the configured API key.")
        if response.status_code == 429:
            raise GroqRateLimitError("Groq rate limit reached. Wait and retry the request.")
        if response.status_code == 404:
            raise GroqModelUnavailableError("The selected Groq model is unavailable.")
        if response.status_code >= 400:
            detail = response.text[:300]
            raise GroqError(f"Groq request failed ({response.status_code}): {detail}")
        return response

    def list_models(self) -> list[GroqModel]:
        payload = self._request("GET", "/models").json()
        models = [
            GroqModel(id=str(item["id"]), owned_by=item.get("owned_by"))
            for item in payload.get("data", [])
            if item.get("id")
            and item.get("active", True)
            and not any(marker in str(item["id"]).lower() for marker in _NON_CHAT_MODEL_MARKERS)
        ]
        if not models:
            return [GroqModel(id=DEFAULT_GROQ_MODEL, owned_by="OpenAI")]
        return sorted(
            models,
            key=lambda model: (0 if model.id == DEFAULT_GROQ_MODEL else 1, model.id),
        )

    def complete(self, model: str, messages: list[dict[str, str]]) -> str:
        response = self._completion(model, messages)
        try:
            return str(response["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise GroqError("Groq returned an unexpected completion response.") from exc

    def _completion(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.2}
        if tools:
            payload.update({"tools": tools, "tool_choice": "auto"})
        return self._request("POST", "/chat/completions", json=payload).json()

    def complete_with_tools(self, model: str, messages: list[dict[str, str]], tools: list[dict[str, Any]], execute_tool) -> tuple[str, list[dict[str, Any]]]:
        """Run one bounded, backend-validated tool-call turn before the final answer."""
        try:
            first = self._completion(model, messages, tools)
        except GroqError as exc:
            if "tool_use_failed" in str(exc):
                return self.complete(model, messages), []
            raise
        try:
            assistant_message = first["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GroqError("Groq returned an unexpected completion response.") from exc
        calls = assistant_message.get("tool_calls") or []
        if not calls:
            content = assistant_message.get("content")
            if content is None:
                raise GroqError("Groq returned an empty completion response.")
            return str(content).strip(), []
        sanitized_assistant = {
            "role": "assistant",
            "content": assistant_message.get("content") or "",
            "tool_calls": calls,
        }
        continued: list[dict[str, Any]] = [*messages, sanitized_assistant]
        activity: list[dict[str, Any]] = []
        for call in calls[:4]:
            function = call.get("function", {})
            name = str(function.get("name", ""))
            try:
                arguments = __import__("json").loads(function.get("arguments") or "{}")
            except ValueError:
                arguments = {}
            result = execute_tool(name, arguments)
            activity.append({"tool": name, "status": "complete"})
            continued.append({"role": "tool", "tool_call_id": call.get("id"), "content": __import__("json").dumps(result)})
        final = self._completion(model, continued)
        try:
            final_content = final["choices"][0]["message"].get("content")
            if final_content is None:
                raise GroqError("Groq returned an empty completion response.")
            return str(final_content).strip(), activity
        except (KeyError, IndexError, TypeError) as exc:
            raise GroqError("Groq returned an unexpected completion response.") from exc
