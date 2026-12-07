"""Paths and constants for the assistant; no secrets are stored here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def state_dir(self) -> Path:
        return self.root / ".augle"

    @property
    def database(self) -> Path:
        return self.state_dir / "assistant.sqlite3"

    @property
    def index_dir(self) -> Path:
        return self.state_dir / "assistant_index"

    @property
    def frontend_dir(self) -> Path:
        return self.root / "frontend"
