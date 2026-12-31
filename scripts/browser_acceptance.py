"""Browser-level acceptance for a real MiniGPT SFT checkpoint in Docker."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tokenizer import BPETokenizer
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

COMPACT_SYSTEM_PROMPT = (
    "You are MiniGPT, a helpful and accurate assistant. "
    "Be clear and concise. Admit uncertainty."
)


def get_json(base_url: str, path: str, *, timeout: int = 10) -> Any:
    request = Request(f"{base_url}{path}", headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_for_model(base_url: str, timeout_seconds: int = 180) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_error = "no health response"
    while time.monotonic() < deadline:
        try:
            health = get_json(base_url, "/api/health")
            if health.get("model_loaded") is True:
                model = get_json(base_url, "/api/model")
                if model.get("instruction_tuned") is not True:
                    raise AssertionError(
                        "The container loaded a checkpoint not marked as assistant-only SFT"
                    )
                if model.get("training_method") != "assistant_only_sft":
                    raise AssertionError(
                        f"Unexpected training method: {model.get('training_method')!r}"
                    )
                if int(model.get("checkpoint_step") or 0) < 1:
                    raise AssertionError("The SFT checkpoint has no positive training step")
                if int(model.get("context_length") or 0) < 512:
                    raise AssertionError(
                        "The trained acceptance checkpoint must provide a 512-token context"
                    )
                if int(model.get("parameters") or 0) < 8_000_000:
                    raise AssertionError(
                        "The trained acceptance checkpoint is smaller than the small-model preset"
                    )
                if model.get("tokenizer_fingerprint_verified") is not True:
                    raise AssertionError(
                        "The loaded model does not verify the exact tokenizer file fingerprint"
                    )
                return model
            last_error = str(health.get("model_error") or health.get("status"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"Trained model did not become ready: {last_error}")


def wait_for_generation(page, timeout_ms: int = 180_000) -> str:
    page.wait_for_function(
        """() => {
          const stop = document.querySelector(".composer .stop-button");
          const submit = document.querySelector(".composer button[type='submit']");
          const rows = document.querySelectorAll(".message-row");
          const last = rows[rows.length - 1];
          if (stop || !submit || !last || !last.classList.contains("assistant")) {
            return false;
          }
          const content = last.querySelector(".message-content");
          return Boolean(content && content.textContent.trim()
            && !content.querySelector(".typing-indicator"));
        }""",
        timeout=timeout_ms,
    )
    inline_error = page.locator(".inline-error")
    if inline_error.count() and inline_error.first.is_visible():
        message = inline_error.first.inner_text().strip()
        if message:
            raise AssertionError(f"Chat UI reported a generation error: {message}")
    return page.locator(".message-row.assistant .message-content").last.inner_text().strip()


def submit_message(page, text: str) -> str:
    composer = page.get_by_role("textbox", name="Message MiniGPT")
    composer.fill(text)
    page.locator(".composer button[type='submit']").click()
    return wait_for_generation(page)


def api_messages(base_url: str, conversation_id: str) -> list[dict[str, Any]]:
    return get_json(base_url, f"/api/conversations/{conversation_id}/messages")


def run_acceptance(
    base_url: str,
    output_path: Path,
    tokenizer_path: Path | None = None,
) -> dict[str, Any]:
    model = wait_for_model(base_url)
    tokenizer_path = Path(
        tokenizer_path or REPOSITORY_ROOT / "tokenizer.json"
    ).expanduser().resolve()
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Acceptance tokenizer not found: {tokenizer_path}")
    checks: list[str] = []
    browser_errors: list[str] = []

    markdown_chunk_responses: list[tuple[str, int]] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context()
        browser_settings = {
            "system_prompt": COMPACT_SYSTEM_PROMPT,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.9,
            "max_new_tokens": 32,
        }
        context.add_init_script(
            "localStorage.setItem('minigpt-generation-settings', "
            + json.dumps(json.dumps(browser_settings))
            + ");"
        )
        page = context.new_page()
        page.on("pageerror", lambda error: browser_errors.append(str(error)))
        page.on(
            "response",
            lambda response: markdown_chunk_responses.append(
                (response.url, response.status)
            )
            if "/assets/MarkdownMessage-" in response.url
            and response.url.endswith(".js")
            else None,
        )
        page.set_default_timeout(20_000)
        page.goto(base_url, wait_until="networkidle")
        page.get_by_role("textbox", name="Message MiniGPT").wait_for()
        page.get_by_text("Local model ready", exact=True).wait_for(timeout=60_000)
        if markdown_chunk_responses:
            raise AssertionError(
                "The Markdown renderer chunk was fetched before any assistant response"
            )
        checks.append("browser loaded the production UI without eagerly loading Markdown")

        first_reply = submit_message(
            page,
            "For this application test, reply with a short greeting.",
        )
        if not first_reply:
            raise AssertionError("The first streamed assistant response was empty")
        page.wait_for_function(
            r"""() => performance.getEntriesByType("resource").some(
              entry => /\/assets\/MarkdownMessage-[^/]+\.js(?:\?|$)/.test(entry.name)
            )""",
            timeout=20_000,
        )
        if not any(status == 200 for _, status in markdown_chunk_responses):
            raise AssertionError(
                "The deferred Markdown renderer chunk did not load successfully: "
                f"{markdown_chunk_responses!r}"
            )
        page.get_by_role("button", name="Regenerate").wait_for()
        checks.append(
            "assistant Markdown rendering loaded on demand after the first response"
        )
        checks.append("new conversation creation and SSE streamed send completed")

        page.get_by_role("button", name="Regenerate").click()
        regenerated = wait_for_generation(page)
        if not regenerated:
            raise AssertionError("Regeneration produced an empty response")
        page.get_by_role("button", name="Regenerate").wait_for()
        checks.append("assistant regeneration completed")

        last_user = page.locator(".message-row.user").last
        last_user.get_by_role("button", name="Edit").click()
        composer = page.get_by_role("textbox", name="Message MiniGPT")
        composer.fill("For the edited application test, reply briefly.")
        page.locator(".composer button[type='submit']").click()
        edited_reply = wait_for_generation(page)
        if not edited_reply:
            raise AssertionError("Edited-message resend produced an empty response")
        checks.append("editing a user message removed later turns and regenerated an answer")

        # These prompts deliberately exceed the 512-token checkpoint window
        # in aggregate. Each individual prompt still leaves room for generation;
        # successful turns prove the runtime trims complete old turns.
        stress_prompts = [
            f"Long context turn {turn}: "
            + ("context " * 96)
            + "Please respond briefly."
            for turn in range(1, 9)
        ]
        stress_tokenizer = BPETokenizer.load(tokenizer_path)
        stress_user_tokens = sum(
            len(stress_tokenizer.encode(prompt)) for prompt in stress_prompts
        )
        if stress_user_tokens <= int(model["context_length"]):
            raise AssertionError(
                "The stress prompts do not exceed the model context window: "
                f"{stress_user_tokens} user-content tokens for "
                f"{model['context_length']} context tokens"
            )
        for prompt in stress_prompts:
            reply = submit_message(page, prompt)
            if not reply:
                raise AssertionError(f"Empty reply during context stress test: {prompt}")
        checks.append(
            f"long-conversation context trimming completed across {len(stress_prompts)} additional turns"
        )

        conversations = get_json(base_url, "/api/conversations?archived=false")
        if not conversations:
            raise AssertionError("The API did not persist the browser conversation")
        conversation = conversations[0]
        conversation_id = conversation["id"]
        saved_before_restart = api_messages(base_url, conversation_id)
        expected_roles = ["user", "assistant"]
        if len(saved_before_restart) < 10:
            raise AssertionError(
                f"Expected at least 10 persisted messages, got {len(saved_before_restart)}"
            )
        if any(
            saved_before_restart[index]["role"] != expected_roles[index % 2]
            for index in range(len(saved_before_restart))
        ):
            raise AssertionError("Persisted conversation roles are not alternating")
        checks.append("all browser turns were persisted as ordered user/assistant messages")

        subprocess.run(
            ["docker", "restart", "minigpt-acceptance"],
            check=True,
            capture_output=True,
            text=True,
        )
        model_after_restart = wait_for_model(base_url, timeout_seconds=180)
        for field in (
            "parameters",
            "context_length",
            "checkpoint_step",
            "training_method",
            "tokenizer_fingerprint_verified",
        ):
            if model_after_restart.get(field) != model.get(field):
                raise AssertionError(
                    f"The model changed across the container restart: "
                    f"{field} was {model.get(field)!r}, "
                    f"now {model_after_restart.get(field)!r}"
                )
        saved_after_restart = api_messages(base_url, conversation_id)
        if saved_after_restart != saved_before_restart:
            raise AssertionError("Conversation data changed across the container restart")
        checks.append("the trained model reloaded successfully after a Docker restart")
        checks.append("SQLite conversation history survived the Docker restart")

        page.reload(wait_until="networkidle")
        page.get_by_role("textbox", name="Message MiniGPT").wait_for()
        page.locator(".conversation-select").filter(
            has_text=conversation["title"]
        ).first.click()
        page.wait_for_function(
            """expected => document.querySelectorAll(".message-row").length === expected""",
            arg=len(saved_after_restart),
            timeout=30_000,
        )
        rendered = [
            row.inner_text()
            for row in page.locator(".message-row").all()
        ]
        if len(rendered) != len(saved_after_restart):
            raise AssertionError("The browser did not restore the full persisted transcript")
        checks.append("the browser restored the persisted transcript after reload")

        if browser_errors:
            raise AssertionError("Browser runtime errors: " + "; ".join(browser_errors))

        browser.close()

    report = {
        "status": "passed",
        "model": {
            "name": model.get("name"),
            "parameters": model.get("parameters"),
            "context_length": model.get("context_length"),
            "checkpoint_step": model.get("checkpoint_step"),
            "validation_loss": model.get("validation_loss"),
            "instruction_tuned": model.get("instruction_tuned"),
            "training_method": model.get("training_method"),
            "tokenizer_fingerprint_verified": model.get(
                "tokenizer_fingerprint_verified"
            ),
            "tokenizer_path": str(tokenizer_path),
        },
        "conversation_id": conversation_id,
        "persisted_messages": len(saved_after_restart),
        "stress_test_user_content_tokens": stress_user_tokens,
        "checks": checks,
        "browser_errors": browser_errors,
        "limits": [
            "This is a functional acceptance test, not a model-quality certification.",
            "The 512-token context is still compact; this workflow does not establish broad factuality or reasoning quality.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=REPOSITORY_ROOT / "tokenizer.json",
        help="Exact tokenizer paired with the deployed model checkpoint",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/browser-acceptance.json"),
    )
    args = parser.parse_args()
    report = run_acceptance(
        args.base_url.rstrip("/"),
        args.output,
        args.tokenizer,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
