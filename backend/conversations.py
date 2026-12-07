"""SQLite persistence for assistant conversations and activity, excluding credentials."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, database: Path) -> None:
        database.parent.mkdir(parents=True, exist_ok=True)
        self.database = database
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, selected_model TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, status TEXT NOT NULL, error_code TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]', activity_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                );
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(messages)")}
            if "activity_json" not in columns:
                connection.execute("ALTER TABLE messages ADD COLUMN activity_json TEXT NOT NULL DEFAULT '[]'")

    def create(self, title: str = "New conversation", selected_model: str | None = None) -> dict[str, Any]:
        conversation = {"id": str(uuid.uuid4()), "title": title, "selected_model": selected_model, "created_at": now()}
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                (conversation["id"], title, selected_model, conversation["created_at"], conversation["created_at"]),
            )
        return conversation

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
        return [dict(row) for row in rows]

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            conversation = connection.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if not conversation:
                return None
            messages = connection.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at", (conversation_id,)).fetchall()
        result = dict(conversation)
        result["messages"] = [{**dict(message), "sources": json.loads(message["sources_json"]), "activity": json.loads(message["activity_json"])} for message in messages]
        for message in result["messages"]:
            message.pop("sources_json")
            message.pop("activity_json")
        return result

    def update_title(self, conversation_id: str, title: str) -> None:
        cleaned = " ".join(title.split())[:60] or "New conversation"
        with self._connect() as connection:
            connection.execute("UPDATE conversations SET title = ? WHERE id = ?", (cleaned, conversation_id))

    def add_message(self, conversation_id: str, role: str, content: str, status: str = "complete", error_code: str | None = None, sources: list[dict[str, Any]] | None = None, activity: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        message = {"id": str(uuid.uuid4()), "conversation_id": conversation_id, "role": role, "content": content, "status": status, "error_code": error_code, "sources": sources or [], "activity": activity or [], "created_at": now()}
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages (id, conversation_id, role, content, status, error_code, sources_json, activity_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (message["id"], conversation_id, role, content, status, error_code, json.dumps(message["sources"]), json.dumps(message["activity"]), message["created_at"]),
            )
            connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (message["created_at"], conversation_id))
        return message
