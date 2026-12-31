"""FastAPI application for the local MiniGPT chat interface."""

from __future__ import annotations

import json
import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from api.runtime import MiniGPTRuntime
from api.store import SQLiteConversationStore
from chat_format import DEFAULT_SYSTEM_PROMPT

logger = logging.getLogger("minigpt.api")


def _json_safe_validation_value(value: Any) -> Any:
    """Convert validation details to strict JSON-compatible values."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {
            str(key): _json_safe_validation_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_validation_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class ArchiveConversationRequest(BaseModel):
    archived: bool


class GenerationSettings(BaseModel):
    system_prompt: str | None = Field(default=None, max_length=4000)
    temperature: float = Field(
        default=0.7, gt=0.0, le=2.0, allow_inf_nan=False
    )
    top_k: int = Field(default=40, ge=0, le=10_000)
    top_p: float = Field(
        default=0.9, gt=0.0, le=1.0, allow_inf_nan=False
    )
    max_new_tokens: int = Field(default=128, ge=1, le=4096)


class ChatRequest(GenerationSettings):
    content: str = Field(min_length=1, max_length=12_000)


class EditMessageRequest(GenerationSettings):
    content: str = Field(min_length=1, max_length=12_000)



def _resolve_system_prompt(runtime: Any, requested: str | None) -> str:
    """Use the per-request instruction when supplied, otherwise the runtime default."""
    if requested is not None and requested.strip():
        return requested.strip()
    return getattr(runtime, "system_prompt", DEFAULT_SYSTEM_PROMPT)


def _sse(event: str, payload: dict[str, Any]) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    )


def create_app(
    *,
    runtime: Any | None = None,
    db_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
) -> FastAPI:
    database = db_path or os.getenv(
        "MINIGPT_DB_PATH", "instance/minigpt.sqlite3"
    )
    store = SQLiteConversationStore(database)
    conversation_lock = Lock()
    busy_conversations: set[str] = set()

    def acquire_conversation(conversation_id: str) -> bool:
        with conversation_lock:
            if conversation_id in busy_conversations:
                return False
            busy_conversations.add(conversation_id)
            return True

    def release_conversation(conversation_id: str) -> None:
        with conversation_lock:
            busy_conversations.discard(conversation_id)

    model_checkpoint = checkpoint_path or os.getenv(
        "MINIGPT_CHECKPOINT", "checkpoint_50mb.pt"
    )
    model_tokenizer = tokenizer_path or os.getenv(
        "MINIGPT_TOKENIZER", "tokenizer.json"
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.runtime is None:
            try:
                application.state.runtime = MiniGPTRuntime(
                    model_checkpoint, model_tokenizer,
                    device=os.getenv("MINIGPT_DEVICE"),
                )
                application.state.runtime_error = None
            except Exception as exc:
                # Keep the UI/API up so an unavailable checkpoint is visible
                # as a model-status error rather than a connection failure.
                logger.exception("MiniGPT model failed to load")
                application.state.runtime_error = (
                    f"{type(exc).__name__}: {exc}"
                )
        try:
            yield
        finally:
            store.close()

    application = FastAPI(
        title="MiniGPT API",
        version="0.1.0",
        description="Local API for the independently trained MiniGPT model.",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Pydantic includes the rejected input in its error details. Non-finite
        # JSON numbers are useful diagnostics but JSONResponse uses strict JSON
        # encoding and would otherwise raise while trying to report the 422.
        return JSONResponse(
            status_code=422,
            content={
                "detail": _json_safe_validation_value(exc.errors()),
            },
        )
    application.state.runtime = runtime
    application.state.runtime_error = None
    application.state.store = store
    application.state.busy_conversations = busy_conversations

    def require_runtime():
        active = application.state.runtime
        if active is None:
            raise HTTPException(
                status_code=503,
                detail="MiniGPT model is not available. Check the local checkpoint and tokenizer.",
            )
        return active


    def stream_generation(
        active: Any,
        conversation_id: str,
        request: GenerationSettings,
        history: list[dict[str, str]],
    ) -> StreamingResponse:
        """Stream a generated assistant turn while preserving the user's prompt."""
        def event_stream() -> Iterator[str]:
            generated: list[str] = []
            try:
                for chunk in active.stream_reply(
                    history,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                ):
                    generated.append(chunk)
                    yield _sse("token", {"text": chunk})

                assistant_content = "".join(generated).strip()
                if not assistant_content:
                    assistant_content = (
                        "I could not produce a response. This checkpoint may "
                        "need additional instruction fine-tuning."
                    )
                message = store.add_message(
                    conversation_id, "assistant", assistant_content
                )
                updated_conversation = store.get_conversation(conversation_id)
                yield _sse(
                    "done",
                    {"message": message, "conversation": updated_conversation},
                )
            except GeneratorExit:
                raise
            except ValueError as exc:
                # Context-window and generation-setting validation errors are
                # actionable for the user (for example, shorten the prompt).
                logger.info("MiniGPT rejected a generation request: %s", exc)
                yield _sse("error", {"message": str(exc)})
            except Exception:
                logger.exception("MiniGPT generation failed")
                yield _sse(
                    "error",
                    {"message": "Generation failed. Check the local model and server logs."},
                )
            finally:
                # Also release from the generator path: some ASGI servers do
                # not execute a response background task after a disconnect.
                release_conversation(conversation_id)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            background=BackgroundTask(release_conversation, conversation_id),
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        active = application.state.runtime
        return {
            "status": "ready" if active is not None else "model_unavailable",
            "model_loaded": active is not None,
            "model_error": application.state.runtime_error,
            "external_llm": False,
        }

    @application.get("/api/model")
    def model_info() -> dict[str, Any]:
        active = application.state.runtime
        if active is None:
            return {
                "name": "MiniGPT",
                "status": "unavailable",
                "external_llm": False,
                "error": application.state.runtime_error,
            }
        return active.model_info()

    @application.get("/api/conversations")
    def list_conversations(
        archived: bool = False,
        search: str = "",
    ) -> list[dict[str, Any]]:
        if len(search) > 200:
            raise HTTPException(
                status_code=422,
                detail="Conversation search is limited to 200 characters",
            )
        return store.list_conversations(
            archived=archived,
            search=search,
        )

    @application.post("/api/conversations", status_code=201)
    def create_conversation() -> dict[str, Any]:
        return store.create_conversation()

    @application.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: str) -> dict[str, Any]:
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conversation

    @application.get("/api/conversations/{conversation_id}/messages")
    def list_messages(conversation_id: str) -> list[dict[str, Any]]:
        if store.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return store.list_messages(conversation_id)

    @application.get("/api/conversations/{conversation_id}/export")
    def export_conversation(conversation_id: str) -> JSONResponse:
        """Download a complete conversation as a portable JSON document."""
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        payload = {
            "format": "minigpt-conversation",
            "format_version": 1,
            "conversation": conversation,
            "messages": store.list_messages(conversation_id),
        }
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="minigpt-conversation-{conversation_id}.json"'
                )
            },
        )

    @application.patch("/api/conversations/{conversation_id}")
    def rename_conversation(
        conversation_id: str, request: RenameConversationRequest
    ) -> dict[str, Any]:
        title = request.title.strip()
        if not title:
            raise HTTPException(status_code=422, detail="Title cannot be blank")
        with conversation_lock:
            if conversation_id in busy_conversations:
                raise HTTPException(
                    status_code=409,
                    detail="Wait for the current response to finish before renaming this conversation",
                )
            conversation = store.update_title(conversation_id, title)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conversation

    @application.patch("/api/conversations/{conversation_id}/archive")
    def archive_conversation(
        conversation_id: str, request: ArchiveConversationRequest
    ) -> dict[str, Any]:
        with conversation_lock:
            if conversation_id in busy_conversations:
                raise HTTPException(
                    status_code=409,
                    detail="Wait for the current response to finish before archiving this conversation",
                )
            conversation = store.set_archived(conversation_id, request.archived)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return conversation

    @application.delete("/api/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str) -> None:
        with conversation_lock:
            if conversation_id in busy_conversations:
                raise HTTPException(
                    status_code=409,
                    detail="Wait for the current response to finish before deleting this conversation",
                )
            deleted = store.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return None

    @application.post("/api/conversations/{conversation_id}/messages")
    def send_message(
        conversation_id: str, request: ChatRequest
    ) -> StreamingResponse:
        active = require_runtime()
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        content = request.content.strip()
        if not content:
            raise HTTPException(status_code=422, detail="Message cannot be blank")
        if not acquire_conversation(conversation_id):
            raise HTTPException(
                status_code=409,
                detail="A response is already being generated for this conversation",
            )

        try:
            if store.get_conversation(conversation_id) is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            previous_messages = store.list_messages(conversation_id)
            if previous_messages and previous_messages[-1]["role"] == "user":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The previous user message has no assistant response. "
                        "Retry or edit that message before sending another turn."
                    ),
                )
            store.add_message(conversation_id, "user", content)
            if not previous_messages:
                store.update_title_from_first_message(conversation_id, content)

            system_prompt = _resolve_system_prompt(
                active, request.system_prompt
            )
            history = [
                {"role": "system", "content": system_prompt},
                *[
                    {"role": message["role"], "content": message["content"]}
                    for message in previous_messages
                ],
                {"role": "user", "content": content},
            ]
            return stream_generation(
                active,
                conversation_id,
                request,
                history,
            )
        except Exception:
            release_conversation(conversation_id)
            raise

    @application.patch(
        "/api/conversations/{conversation_id}/messages/{message_id}"
    )
    def edit_message(
        conversation_id: str,
        message_id: str,
        request: EditMessageRequest,
    ) -> StreamingResponse:
        active = require_runtime()
        if store.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        content = request.content.strip()
        if not content:
            raise HTTPException(status_code=422, detail="Message cannot be blank")
        if not acquire_conversation(conversation_id):
            raise HTTPException(
                status_code=409,
                detail="A response is already being generated for this conversation",
            )

        try:
            if store.get_conversation(conversation_id) is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            edited = store.edit_user_message(conversation_id, message_id, content)
            if edited is None:
                raise HTTPException(
                    status_code=404,
                    detail="User message not found in this conversation",
                )

            system_prompt = _resolve_system_prompt(
                active, request.system_prompt
            )
            history = [
                {"role": "system", "content": system_prompt},
                *[
                    {"role": message["role"], "content": message["content"]}
                    for message in store.list_messages(conversation_id)
                ],
            ]
            return stream_generation(
                active, conversation_id, request, history
            )
        except Exception:
            release_conversation(conversation_id)
            raise

    @application.post("/api/conversations/{conversation_id}/regenerate")
    def regenerate_response(
        conversation_id: str,
        request: GenerationSettings,
    ) -> StreamingResponse:
        active = require_runtime()
        if store.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if not acquire_conversation(conversation_id):
            raise HTTPException(
                status_code=409,
                detail="A response is already being generated for this conversation",
            )

        try:
            if store.get_conversation(conversation_id) is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            messages = store.list_messages(conversation_id)
            if not messages:
                raise HTTPException(
                    status_code=409,
                    detail="There is no user message to regenerate",
                )

            if messages[-1]["role"] == "assistant":
                if len(messages) < 2 or messages[-2]["role"] != "user":
                    raise HTTPException(
                        status_code=409,
                        detail="The conversation does not end with a user/assistant turn",
                    )
                if not store.delete_message(conversation_id, messages[-1]["id"]):
                    raise HTTPException(
                        status_code=409,
                        detail="The previous assistant response could not be removed",
                    )
                conversation_history = messages[:-1]
            elif messages[-1]["role"] == "user":
                # The previous generation may have been stopped or failed.
                # Keep the last user message and retry it without duplicating it.
                conversation_history = messages
            else:
                raise HTTPException(
                    status_code=409,
                    detail="The conversation is not in a regeneratable state",
                )

            system_prompt = _resolve_system_prompt(
                active, request.system_prompt
            )
            history = [
                {"role": "system", "content": system_prompt},
                *[
                    {"role": message["role"], "content": message["content"]}
                    for message in conversation_history
                ],
            ]
            return stream_generation(
                active, conversation_id, request, history
            )
        except Exception:
            release_conversation(conversation_id)
            raise

    frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if frontend_dist.is_dir():
        from fastapi.staticfiles import StaticFiles

        application.mount(
            "/", StaticFiles(directory=frontend_dist, html=True), name="frontend"
        )

    return application


app = create_app()
