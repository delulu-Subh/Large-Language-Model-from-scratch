import json

from fastapi.testclient import TestClient

from api.main import create_app


class FakeRuntime:
    system_prompt = "You are a test assistant."

    def model_info(self):
        return {
            "name": "MiniGPT",
            "status": "ready",
            "parameters": 1234,
            "context_length": 128,
            "device": "cpu",
            "external_llm": False,
        }

    def stream_reply(self, messages, **settings):
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"
        assert settings["temperature"] == 0.7
        yield "Hello"
        yield " from MiniGPT."


def parse_sse_frames(body):
    frames = []
    for raw_frame in body.strip().split("\n\n"):
        if not raw_frame:
            continue
        event = "message"
        data_lines = []
        for line in raw_frame.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frames.append((event, json.loads("\n".join(data_lines))))
    return frames


def test_conversation_crud_and_streaming_chat(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "minigpt-test.sqlite3",
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert client.get("/api/model").json()["external_llm"] is False

        created = client.post("/api/conversations")
        assert created.status_code == 201
        conversation_id = created.json()["id"]

        response = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={
                "content": "Hello MiniGPT",
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.9,
                "max_new_tokens": 32,
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")

        frames = parse_sse_frames(response.text)
        assert [event for event, _ in frames] == ["token", "token", "done"]
        assert "".join(
            payload["text"]
            for event, payload in frames
            if event == "token"
        ) == "Hello from MiniGPT."

        messages = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert messages[1]["content"] == "Hello from MiniGPT."

        conversation = client.get(
            f"/api/conversations/{conversation_id}"
        ).json()
        assert conversation["title"] == "Hello MiniGPT"

        renamed = client.patch(
            f"/api/conversations/{conversation_id}",
            json={"title": "A renamed chat"},
        )
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "A renamed chat"

        listed = client.get("/api/conversations")
        assert listed.status_code == 200
        assert listed.json()[0]["id"] == conversation_id

        deleted = client.delete(f"/api/conversations/{conversation_id}")
        assert deleted.status_code == 204
        assert client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).status_code == 404


def test_api_reports_missing_model_without_crashing_server(tmp_path):
    app = create_app(
        db_path=tmp_path / "missing-model.sqlite3",
        checkpoint_path=tmp_path / "missing-checkpoint.pt",
        tokenizer_path=tmp_path / "missing-tokenizer.json",
    )
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "model_unavailable"
        assert client.get("/api/model").json()["status"] == "unavailable"

        created = client.post("/api/conversations")
        conversation_id = created.json()["id"]
        response = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "This must not be sent to a hosted LLM."},
        )
        assert response.status_code == 503


def test_api_rejects_blank_message_and_unknown_conversation(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "validation.sqlite3",
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/conversations/not-a-real-id/messages",
            json={"content": "   "},
        )
        assert response.status_code == 404

        created = client.post("/api/conversations").json()
        response = client.post(
            f"/api/conversations/{created['id']}/messages",
            json={"content": "   "},
        )
        assert response.status_code == 422



class FailingRuntime(FakeRuntime):
    def stream_reply(self, messages, **settings):
        yield "partial"
        raise RuntimeError("simulated generation fault")


def test_failed_generation_keeps_unanswered_user_turn_for_retry(tmp_path):
    app = create_app(
        runtime=FailingRuntime(),
        db_path=tmp_path / "failed-generation.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        response = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "This generation will fail."},
        )
        frames = parse_sse_frames(response.text)
        assert [event for event, _ in frames] == ["token", "error"]

        persisted = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert len(persisted) == 1
        assert persisted[0]["role"] == "user"
        assert persisted[0]["content"] == "This generation will fail."

        blocked = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "Do not append a second unanswered user message."},
        )
        assert blocked.status_code == 409
        conversation = client.get(
            f"/api/conversations/{conversation_id}"
        ).json()
        assert conversation["title"] == "This generation will fail."


def test_message_history_uses_insertion_order_when_timestamps_move_backwards(
    tmp_path,
):
    from api.store import SQLiteConversationStore

    store = SQLiteConversationStore(tmp_path / "message-order.sqlite3")
    try:
        conversation = store.create_conversation()
        conversation_id = conversation["id"]
        inserted = [
            store.add_message(conversation_id, "user", "First question"),
            store.add_message(conversation_id, "assistant", "First answer"),
            store.add_message(conversation_id, "user", "Second question"),
            store.add_message(conversation_id, "assistant", "Second answer"),
        ]

        # Wall-clock timestamps can move backwards after clock correction.
        with store._session() as connection:
            for message, timestamp in zip(
                inserted,
                [
                    "2030-01-01T00:00:00+00:00",
                    "2020-01-01T00:00:00+00:00",
                    "2040-01-01T00:00:00+00:00",
                    "2010-01-01T00:00:00+00:00",
                ],
            ):
                connection.execute(
                    "UPDATE messages SET created_at = ? WHERE id = ?",
                    (timestamp, message["id"]),
                )

        history = store.list_messages(conversation_id)
        assert [message["id"] for message in history] == [
            message["id"] for message in inserted
        ]
        assert [message["content"] for message in history] == [
            "First question",
            "First answer",
            "Second question",
            "Second answer",
        ]
    finally:
        store.close()


def test_in_memory_store_keeps_schema_between_connections(tmp_path):
    from api.store import SQLiteConversationStore

    store = SQLiteConversationStore(":memory:")
    try:
        conversation = store.create_conversation()
        saved = store.add_message(conversation["id"], "user", "Hello")
        assert store.get_conversation(conversation["id"])["id"] == conversation["id"]
        assert store.list_messages(conversation["id"])[0]["id"] == saved["id"]
        assert store.delete_message(conversation["id"], saved["id"])
        assert store.list_messages(conversation["id"]) == []
    finally:
        store.close()



def test_edit_user_message_truncates_later_turns_and_regenerates(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "edit-regenerate.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]

        first = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "Original question"},
        )
        assert [event for event, _ in parse_sse_frames(first.text)] == [
            "token", "token", "done"
        ]
        first_user_id = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()[0]["id"]

        client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "A later question"},
        )
        before_edit = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert len(before_edit) == 4

        edited = client.patch(
            f"/api/conversations/{conversation_id}/messages/{first_user_id}",
            json={"content": "Corrected question"},
        )
        assert [event for event, _ in parse_sse_frames(edited.text)] == [
            "token", "token", "done"
        ]
        after_edit = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in after_edit] == ["user", "assistant"]
        assert after_edit[0]["content"] == "Corrected question"
        updated_conversation = client.get(
            f"/api/conversations/{conversation_id}"
        ).json()
        assert updated_conversation["title"] == "Corrected question"

        regenerated = client.post(
            f"/api/conversations/{conversation_id}/regenerate",
            json={"temperature": 0.7, "top_k": 20, "top_p": 0.9, "max_new_tokens": 32},
        )
        assert [event for event, _ in parse_sse_frames(regenerated.text)] == [
            "token", "token", "done"
        ]
        after_regenerate = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in after_regenerate] == ["user", "assistant"]
        assert after_regenerate[0]["content"] == "Corrected question"
        assert after_regenerate[1]["content"] == "Hello from MiniGPT."


def test_regenerate_requires_completed_assistant_turn(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "empty-regenerate.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        response = client.post(
            f"/api/conversations/{conversation_id}/regenerate",
            json={},
        )
        assert response.status_code == 409



class FailOnceRuntime(FakeRuntime):
    def __init__(self):
        self.calls = 0

    def stream_reply(self, messages, **settings):
        self.calls += 1
        if self.calls == 1:
            yield "partial"
            raise RuntimeError("first request fails")
        yield "recovered"


def test_failed_generation_releases_conversation_for_next_request(tmp_path):
    app = create_app(
        runtime=FailOnceRuntime(),
        db_path=tmp_path / "release-lock.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]

        first = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "First attempt"},
        )
        assert [event for event, _ in parse_sse_frames(first.text)] == [
            "token", "error"
        ]

        second = client.post(
            f"/api/conversations/{conversation_id}/regenerate",
            json={},
        )
        assert second.status_code == 200
        assert [event for event, _ in parse_sse_frames(second.text)] == [
            "token", "done"
        ]
        persisted = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in persisted] == ["user", "assistant"]
        assert persisted[0]["content"] == "First attempt"
        assert persisted[-1]["content"] == "recovered"



def test_editing_later_duplicate_message_does_not_change_auto_title(tmp_path):
    from api.store import SQLiteConversationStore

    store = SQLiteConversationStore(tmp_path / "duplicate-title.sqlite3")
    try:
        conversation = store.create_conversation()
        conversation_id = conversation["id"]
        store.add_message(
            conversation_id, "user", "Explain transformer attention."
        )
        store.update_title_from_first_message(
            conversation_id, "Explain transformer attention."
        )
        store.add_message(conversation_id, "assistant", "Attention compares tokens.")
        second_user = store.add_message(
            conversation_id, "user", "Explain transformer attention."
        )
        store.add_message(conversation_id, "assistant", "It is a useful mechanism.")

        edited = store.edit_user_message(
            conversation_id, second_user["id"], "Explain positional embeddings."
        )

        assert edited is not None
        assert store.get_conversation(conversation_id)["title"] == (
            "Explain transformer attention."
        )
        messages = store.list_messages(conversation_id)
        assert [message["role"] for message in messages] == ["user", "assistant", "user"]
        assert messages[-1]["content"] == "Explain positional embeddings."
    finally:
        store.close()


def test_editing_first_user_message_updates_its_auto_title(tmp_path):
    from api.store import SQLiteConversationStore

    store = SQLiteConversationStore(tmp_path / "first-title.sqlite3")
    try:
        conversation = store.create_conversation()
        conversation_id = conversation["id"]
        first_user = store.add_message(
            conversation_id, "user", "Explain transformer attention."
        )
        store.update_title_from_first_message(
            conversation_id, "Explain transformer attention."
        )
        store.add_message(conversation_id, "assistant", "Attention compares tokens.")

        store.edit_user_message(
            conversation_id, first_user["id"], "Explain positional embeddings."
        )

        assert store.get_conversation(conversation_id)["title"] == (
            "Explain positional embeddings."
        )
        assert [message["role"] for message in store.list_messages(conversation_id)] == [
            "user"
        ]
    finally:
        store.close()


def test_rename_and_delete_reject_active_conversation_generation(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "busy-conversation.sqlite3",
    )
    with TestClient(app) as client:
        conversation = client.post("/api/conversations").json()
        conversation_id = conversation["id"]
        app.state.busy_conversations.add(conversation_id)

        renamed = client.patch(
            f"/api/conversations/{conversation_id}",
            json={"title": "Do not rename during generation"},
        )
        archived = client.patch(
            f"/api/conversations/{conversation_id}/archive",
            json={"archived": True},
        )
        deleted = client.delete(f"/api/conversations/{conversation_id}")

        assert renamed.status_code == 409
        assert archived.status_code == 409
        assert deleted.status_code == 409
        assert client.get(f"/api/conversations/{conversation_id}").status_code == 200

        app.state.busy_conversations.remove(conversation_id)


def test_per_request_system_prompt_overrides_runtime_default(tmp_path):
    class CapturingRuntime(FakeRuntime):
        def __init__(self):
            self.last_messages = None

        def stream_reply(self, messages, **settings):
            self.last_messages = messages
            yield "Local response."

    runtime = CapturingRuntime()
    app = create_app(
        runtime=runtime,
        db_path=tmp_path / "custom-system-prompt.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        response = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={
                "content": "Explain recursion.",
                "system_prompt": "Answer as a concise programming tutor.",
            },
        )
        assert response.status_code == 200
        assert runtime.last_messages[0] == {
            "role": "system",
            "content": "Answer as a concise programming tutor.",
        }


def test_system_prompt_length_is_bounded(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "long-system-prompt.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        response = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={
                "content": "Hello",
                "system_prompt": "x" * 4001,
            },
        )
        assert response.status_code == 422


def test_archive_restore_and_legacy_database_migration(tmp_path):
    import sqlite3

    legacy_path = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(legacy_path)
    connection.executescript(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id)
                REFERENCES conversations(id) ON DELETE CASCADE
        );
        """
    )
    connection.execute(
        "INSERT INTO conversations VALUES (?, ?, ?, ?)",
        ("legacy-id", "Legacy chat", "2026-01-01", "2026-01-01"),
    )
    connection.commit()
    connection.close()

    app = create_app(runtime=FakeRuntime(), db_path=legacy_path)
    with TestClient(app) as client:
        migrated = client.get("/api/conversations").json()
        assert migrated[0]["is_archived"] is False

        archived = client.patch(
            "/api/conversations/legacy-id/archive",
            json={"archived": True},
        )
        assert archived.status_code == 200
        assert archived.json()["is_archived"] is True
        assert client.get("/api/conversations").json() == []
        archived_rows = client.get("/api/conversations?archived=true").json()
        assert [item["id"] for item in archived_rows] == ["legacy-id"]

        archived_message = client.post(
            "/api/conversations/legacy-id/messages",
            json={"content": "Continue this archived chat."},
        )
        assert archived_message.status_code == 200
        assert [item["id"] for item in client.get(
            "/api/conversations?archived=true"
        ).json()] == ["legacy-id"]
        assert client.get("/api/conversations").json() == []

        restored = client.patch(
            "/api/conversations/legacy-id/archive",
            json={"archived": False},
        )
        assert restored.status_code == 200
        assert restored.json()["is_archived"] is False
        assert [item["id"] for item in client.get("/api/conversations").json()] == [
            "legacy-id"
        ]


def test_conversation_search_matches_titles_and_message_content(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "conversation-search.sqlite3",
    )
    with TestClient(app) as client:
        first = client.post("/api/conversations").json()
        second = client.post("/api/conversations").json()

        sent_first = client.post(
            f"/api/conversations/{first['id']}/messages",
            json={"content": "Explain the backpropagation algorithm."},
        )
        sent_second = client.post(
            f"/api/conversations/{second['id']}/messages",
            json={"content": "How do Python generators work?"},
        )
        assert sent_first.status_code == sent_second.status_code == 200

        renamed = client.patch(
            f"/api/conversations/{second['id']}",
            json={"title": "Python runtime notes"},
        )
        assert renamed.status_code == 200
        by_title = client.get(
            "/api/conversations",
            params={"search": "runtime notes"},
        ).json()
        assert [row["id"] for row in by_title] == [second["id"]]

        by_message = client.get(
            "/api/conversations",
            params={"search": "backpropagation"},
        ).json()
        assert [row["id"] for row in by_message] == [first["id"]]

        archived = client.patch(
            f"/api/conversations/{first['id']}/archive",
            json={"archived": True},
        )
        assert archived.status_code == 200
        assert client.get(
            "/api/conversations",
            params={"search": "backpropagation"},
        ).json() == []
        archived_results = client.get(
            "/api/conversations",
            params={"archived": True, "search": "backpropagation"},
        ).json()
        assert [row["id"] for row in archived_results] == [first["id"]]


def test_conversation_search_treats_sql_wildcards_as_literal_text(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "conversation-search-wildcards.sqlite3",
    )
    with TestClient(app) as client:
        first = client.post("/api/conversations").json()
        second = client.post("/api/conversations").json()

        client.patch(
            f"/api/conversations/{first['id']}",
            json={"title": "100% complete"},
        )
        client.patch(
            f"/api/conversations/{second['id']}",
            json={"title": "100 percent complete"},
        )
        results = client.get(
            "/api/conversations",
            params={"search": "100%"},
        ).json()
        assert [row["id"] for row in results] == [first["id"]]



def test_conversation_search_rejects_queries_over_200_characters(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "conversation-search-length.sqlite3",
    )
    with TestClient(app) as client:
        response = client.get(
            "/api/conversations",
            params={"search": "x" * 201},
        )
        assert response.status_code == 422


def test_failed_regeneration_preserves_question_and_can_be_retried(tmp_path):
    class FailRegenerationOnceRuntime(FakeRuntime):
        def __init__(self):
            self.calls = 0
            self.histories = []

        def stream_reply(self, messages, **settings):
            self.calls += 1
            self.histories.append(messages)
            if self.calls == 2:
                yield "partial"
                raise RuntimeError("simulated regeneration fault")
            yield "Initial answer." if self.calls == 1 else "Recovered answer."

    runtime = FailRegenerationOnceRuntime()
    app = create_app(
        runtime=runtime,
        db_path=tmp_path / "regeneration-retry.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        sent = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "Keep this question."},
        )
        assert [event for event, _ in parse_sse_frames(sent.text)] == [
            "token", "done"
        ]

        failed = client.post(
            f"/api/conversations/{conversation_id}/regenerate",
            json={},
        )
        assert [event for event, _ in parse_sse_frames(failed.text)] == [
            "token", "error"
        ]
        after_failure = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in after_failure] == ["user"]
        assert after_failure[0]["content"] == "Keep this question."

        retried = client.post(
            f"/api/conversations/{conversation_id}/regenerate",
            json={},
        )
        assert [event for event, _ in parse_sse_frames(retried.text)] == [
            "token", "done"
        ]
        after_retry = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in after_retry] == ["user", "assistant"]
        assert after_retry[-1]["content"] == "Recovered answer."


def test_failed_edit_preserves_the_edited_prompt_for_retry(tmp_path):
    class FailEditOnceRuntime(FakeRuntime):
        def __init__(self):
            self.calls = 0

        def stream_reply(self, messages, **settings):
            self.calls += 1
            if self.calls == 2:
                yield "partial"
                raise RuntimeError("simulated edit fault")
            yield "Original answer." if self.calls == 1 else "Edited answer."

    app = create_app(
        runtime=FailEditOnceRuntime(),
        db_path=tmp_path / "edit-retry.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "Original question"},
        )
        original_user = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()[0]

        failed = client.patch(
            f"/api/conversations/{conversation_id}/messages/{original_user['id']}",
            json={"content": "Edited question"},
        )
        assert [event for event, _ in parse_sse_frames(failed.text)] == [
            "token", "error"
        ]
        after_failure = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert [message["role"] for message in after_failure] == ["user"]
        assert after_failure[0]["content"] == "Edited question"

        retried = client.post(
            f"/api/conversations/{conversation_id}/regenerate",
            json={},
        )
        assert [event for event, _ in parse_sse_frames(retried.text)] == [
            "token", "done"
        ]
        after_retry = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert after_retry[-1]["content"] == "Edited answer."


def test_generation_returns_actionable_context_error_and_keeps_prompt(tmp_path):
    class ContextRejectingRuntime(FakeRuntime):
        def stream_reply(self, messages, **settings):
            raise ValueError(
                "The system instructions and latest user message leave no room "
                "for generation in the 64-token context window. Shorten the prompt."
            )
            yield "unreachable"

    app = create_app(
        runtime=ContextRejectingRuntime(),
        db_path=tmp_path / "context-error.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        response = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "A long prompt"},
        )
        frames = parse_sse_frames(response.text)
        assert [event for event, _ in frames] == ["error"]
        assert "Shorten the prompt" in frames[0][1]["message"]

        messages = client.get(
            f"/api/conversations/{conversation_id}/messages"
        ).json()
        assert len(messages) == 1
        assert messages[0]["role"] == "user"


def test_api_rejects_non_finite_sampling_parameters(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "non-finite-sampling.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        for field in ("temperature", "top_p"):
            for value in (float("nan"), float("inf"), float("-inf")):
                response = client.post(
                    f"/api/conversations/{conversation_id}/messages",
                    content=json.dumps(
                        {"content": "Hello", field: value},
                        allow_nan=True,
                    ),
                    headers={"Content-Type": "application/json"},
                )
                assert response.status_code == 422
                payload = response.json()
                assert isinstance(payload.get("detail"), list)
                assert any(
                    error.get("loc", [])[-1:] == [field]
                    for error in payload["detail"]
                )
                # The response must remain strict JSON after reflecting the
                # rejected non-finite value in its validation details.
                json.dumps(payload, allow_nan=False)



def test_conversation_export_returns_portable_json_attachment(tmp_path):
    app = create_app(
        runtime=FakeRuntime(),
        db_path=tmp_path / "conversation-export.sqlite3",
    )
    with TestClient(app) as client:
        conversation_id = client.post("/api/conversations").json()["id"]
        sent = client.post(
            f"/api/conversations/{conversation_id}/messages",
            json={"content": "Export this conversation."},
        )
        assert [event for event, _ in parse_sse_frames(sent.text)] == [
            "token", "token", "done"
        ]

        exported = client.get(
            f"/api/conversations/{conversation_id}/export"
        )
        assert exported.status_code == 200
        assert exported.headers["content-type"].startswith("application/json")
        assert "attachment;" in exported.headers["content-disposition"]
        payload = exported.json()
        assert payload["format"] == "minigpt-conversation"
        assert payload["format_version"] == 1
        assert payload["conversation"]["id"] == conversation_id
        assert [message["role"] for message in payload["messages"]] == [
            "user", "assistant"
        ]
        assert payload["messages"][0]["content"] == "Export this conversation."

        missing = client.get(
            "/api/conversations/not-found/export"
        )
        assert missing.status_code == 404
