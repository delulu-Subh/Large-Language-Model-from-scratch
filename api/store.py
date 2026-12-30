"""SQLite persistence for local MiniGPT conversations."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteConversationStore:
    """Small, file-backed conversation store for a single local user."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = (
            str(database_path)
            if str(database_path) == ":memory:"
            else str(Path(database_path).expanduser())
        )
        self._uri = self.database_path == ":memory:"
        self._connect_target = (
            f"file:minigpt-{uuid.uuid4().hex}?mode=memory&cache=shared"
            if self._uri else self.database_path
        )
        self._anchor = (
            sqlite3.connect(self._connect_target, uri=True, check_same_thread=False)
            if self._uri else None
        )
        if not self._uri:
            Path(self.database_path).expanduser().parent.mkdir(
                parents=True, exist_ok=True
            )
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._connect_target,
            timeout=30,
            uri=self._uri,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _session(self):
        """Yield a connection and always commit/rollback and close it."""
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._session() as connection:
            if self.database_path != ":memory:":
                connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    is_archived INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                    ON messages(conversation_id, created_at, id);

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON conversations(updated_at DESC);
                """
            )
            conversation_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(conversations)"
                ).fetchall()
            }
            if "is_archived" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN "
                    "is_archived INTEGER NOT NULL DEFAULT 0"
                )

    @staticmethod
    def _conversation_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "is_archived": bool(row["is_archived"]),
        }

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }

    def create_conversation(self, title: str = "New chat") -> dict[str, Any]:
        conversation_id = str(uuid.uuid4())
        timestamp = _now()
        with self._session() as connection:
            connection.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, title.strip() or "New chat", timestamp, timestamp),
            )
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return self._conversation_dict(row)

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._session() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return self._conversation_dict(row) if row else None

    def list_conversations(
        self,
        limit: int = 100,
        archived: bool = False,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        """List active/archived chats, optionally matching title or message text."""
        query = (search or "").strip()
        escaped = query.replace("\\", "\\\\")
        escaped = escaped.replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        with self._session() as connection:
            rows = connection.execute(
                """
                SELECT conversations.*
                FROM conversations
                WHERE is_archived = ?
                  AND (
                    ? = ''
                    OR title COLLATE NOCASE LIKE ? ESCAPE '\\'
                    OR EXISTS (
                      SELECT 1 FROM messages
                      WHERE messages.conversation_id = conversations.id
                        AND messages.content COLLATE NOCASE LIKE ? ESCAPE '\\'
                    )
                  )
                ORDER BY updated_at DESC, created_at DESC
                LIMIT ?
                """,
                (
                    int(archived),
                    query,
                    pattern,
                    pattern,
                    max(1, min(limit, 500)),
                ),
            ).fetchall()
        return [self._conversation_dict(row) for row in rows]

    def set_archived(
        self, conversation_id: str, archived: bool
    ) -> dict[str, Any] | None:
        with self._session() as connection:
            connection.execute(
                "UPDATE conversations SET is_archived = ?, updated_at = ? WHERE id = ?",
                (int(archived), _now(), conversation_id),
            )
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return self._conversation_dict(row) if row else None

    def update_title(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        timestamp = _now()
        with self._session() as connection:
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip(), timestamp, conversation_id),
            )
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return self._conversation_dict(row) if row else None

    def update_title_from_first_message(
        self, conversation_id: str, content: str
    ) -> None:
        title = " ".join(content.split())[:60] or "New chat"
        with self._session() as connection:
            connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ? AND title = 'New chat'
                """,
                (title, _now(), conversation_id),
            )

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._session() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )
            deleted = cursor.rowcount > 0
        return deleted

    def add_message(
        self, conversation_id: str, role: str, content: str
    ) -> dict[str, Any]:
        if role not in {"user", "assistant"}:
            raise ValueError("Only user and assistant messages can be persisted")
        message_id = str(uuid.uuid4())
        timestamp = _now()
        with self._session() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not exists:
                raise KeyError(f"Conversation not found: {conversation_id}")
            connection.execute(
                """
                INSERT INTO messages
                    (id, conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content, timestamp),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )
            row = connection.execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return self._message_dict(row)


    def edit_user_message(
        self, conversation_id: str, message_id: str, content: str
    ) -> dict[str, Any] | None:
        """Edit a user message and delete all later turns in that conversation."""
        with self._session() as connection:
            row = connection.execute(
                """
                SELECT rowid, * FROM messages
                WHERE conversation_id = ? AND id = ?
                """,
                (conversation_id, message_id),
            ).fetchone()
            if row is None or row["role"] != "user":
                return None

            first_message = connection.execute(
                """
                SELECT id FROM messages
                WHERE conversation_id = ?
                ORDER BY rowid ASC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            is_first_message = (
                first_message is not None and first_message["id"] == message_id
            )

            connection.execute(
                """
                DELETE FROM messages
                WHERE conversation_id = ? AND rowid > ?
                """,
                (conversation_id, row["rowid"]),
            )
            conversation = connection.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            old_auto_title = " ".join(row["content"].split())[:60] or "New chat"
            new_auto_title = " ".join(content.split())[:60] or "New chat"

            connection.execute(
                "UPDATE messages SET content = ? WHERE id = ? AND conversation_id = ?",
                (content, message_id, conversation_id),
            )
            if (
                is_first_message
                and conversation
                and conversation["title"] == old_auto_title
            ):
                connection.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (new_auto_title, _now(), conversation_id),
                )
            else:
                connection.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (_now(), conversation_id),
                )
            updated = connection.execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return self._message_dict(updated)

    def delete_message(self, conversation_id: str, message_id: str) -> bool:
        """Delete a message only from the conversation that owns it."""
        with self._session() as connection:
            cursor = connection.execute(
                "DELETE FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                connection.execute(
                    """
                    UPDATE conversations
                    SET title = 'New chat', updated_at = ?
                    WHERE id = ?
                      AND NOT EXISTS (
                          SELECT 1 FROM messages WHERE conversation_id = ?
                      )
                    """,
                    (_now(), conversation_id, conversation_id),
                )
        return deleted

    def close(self) -> None:
        """Release the in-memory anchor connection, if one was created."""
        if self._anchor is not None:
            self._anchor.close()
            self._anchor = None

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._session() as connection:
            rows = connection.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [self._message_dict(row) for row in rows]
