"""Backend-only Groq credential access using the operating system keyring."""
from __future__ import annotations

import os
from typing import Protocol


SERVICE_NAME = "augle-ai-assistant"
ACCOUNT_NAME = "groq-api-key"


class KeyStoreError(RuntimeError):
    """Raised when the local credential store cannot be used safely."""


class KeyStore(Protocol):
    def get(self) -> str | None: ...
    def set(self, value: str) -> None: ...
    def delete(self) -> None: ...


class SystemKeyStore:
    """Stores a user-supplied key in the OS credential manager, never SQLite."""

    def _keyring(self):
        try:
            import keyring
        except ImportError as exc:  # pragma: no cover - depends on deployment
            raise KeyStoreError(
                "The optional keyring package is unavailable. Configure GROQ_API_KEY "
                "as an environment variable or install project dependencies."
            ) from exc
        return keyring

    def get(self) -> str | None:
        return self._keyring().get_password(SERVICE_NAME, ACCOUNT_NAME)

    def set(self, value: str) -> None:
        self._keyring().set_password(SERVICE_NAME, ACCOUNT_NAME, value)

    def delete(self) -> None:
        if self.get() is None:
            return
        try:
            self._keyring().delete_password(SERVICE_NAME, ACCOUNT_NAME)
        except Exception as exc:  # Keyring has no portable missing-entry exception.
            if "not found" not in str(exc).lower():
                raise KeyStoreError("Could not remove the stored Groq credential.") from exc


def environment_key() -> str | None:
    """Read a deployment-owned key without ever exposing it in API responses."""
    return os.environ.get("GROQ_API_KEY") or None


def mask_key(value: str | None) -> str | None:
    if not value:
        return None
    suffix = value[-4:] if len(value) >= 4 else "*" * len(value)
    return f"••••••••{suffix}"
