"""The Anthropic extractor against a fake HTTP transport. No network, no key, no cost."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

from agent_memory.clock import ManualClock  # noqa: E402
from agent_memory.extract.llm import (  # noqa: E402
    DEFAULT_MODEL,
    OUTPUT_SCHEMA,
    SYSTEM_PROMPT,
    AnthropicExtractor,
    build_user_message,
    parse_payload,
)
from agent_memory.memory import MemorySystem  # noqa: E402
from agent_memory.models import MemoryType  # noqa: E402
from agent_memory.stores.file_store import FileStore  # noqa: E402
from tests.conftest import START, user_turn  # noqa: E402

Handler = Callable[[Any], Any]

CANDIDATE = {
    "type": "semantic",
    "text": "User lives in Porto.",
    "key": "user.location",
    "value": "Porto",
    "importance": 0.7,
    "quote": "I moved to Porto last month.",
    "replaces_value": "Lisbon",
    "retracts": False,
    "hedged": False,
    "ephemeral": False,
}


def message(
    text: str, stop_reason: str = "end_turn", content: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": DEFAULT_MODEL,
        "content": [{"type": "text", "text": text}] if content is None else content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 40,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 0,
        },
    }


def extractor_with(handler: Handler, **kwargs: Any) -> AnthropicExtractor:
    client = anthropic.Anthropic(
        api_key="test-key",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    return AnthropicExtractor(client=client, **kwargs)


def replying(payload: dict[str, Any], status: int = 200, seen: list[Any] | None = None) -> Handler:
    def handler(request: Any) -> Any:
        if seen is not None:
            seen.append(request)
        return httpx2.Response(status, json=payload)

    return handler


def test_request_uses_structured_output_adaptive_thinking_and_a_cached_system_prompt() -> None:
    seen: list[Any] = []
    body = json.dumps({"candidates": [CANDIDATE], "forget_requests": []})
    extractor = extractor_with(replying(message(body), seen=seen))
    result = extractor.extract(
        user_turn("I moved to Porto last month."), ["user.location", "user.diet"]
    )

    [request] = seen
    assert request.url.path == "/v1/messages"
    sent = json.loads(request.content)
    assert sent["model"] == "claude-haiku-5-5"
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
    }
    assert "tool_choice" not in sent
    assert "temperature" not in sent
    assert sent["system"] == [
        {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
    ]
    [user] = sent["messages"]
    assert user["role"] == "user"
    assert "Known keys: user.diet, user.location" in user["content"]
    assert "Date of the message: 2026-01-05" in user["content"]
    assert "<message>\nI moved to Porto last month.\n</message>" in user["content"]

    assert result.error is None
    [candidate] = result.candidates
    assert candidate.type is MemoryType.SEMANTIC
    assert (candidate.key, candidate.value, candidate.replaces_value) == (
        "user.location",
        "Porto",
        "Lisbon",
    )
    assert (extractor.usage.calls, extractor.usage.input_tokens, extractor.usage.output_tokens) == (
        1,
        120,
        40,
    )
    assert extractor.usage.cache_read_tokens == 900


def test_model_comes_from_argument_then_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    handler = replying(message("{}"))
    assert extractor_with(handler).model == DEFAULT_MODEL
    monkeypatch.setenv("AGENTMEM_EXTRACTOR_MODEL", "claude-sonnet-5-5")
    assert extractor_with(handler).model == "claude-sonnet-5-5"
    assert extractor_with(handler, model="claude-opus-5-5").model == "claude-opus-5-5"


def test_assistant_turns_never_reach_the_api() -> None:
    def handler(request: Any) -> Any:
        raise AssertionError("no request expected")

    turn = user_turn("You live in Lisbon.").model_copy(update={"role": "assistant"})
    assert extractor_with(handler).extract(turn).candidates == []


@pytest.mark.parametrize(
    ("stop_reason", "error"),
    [
        ("refusal", "refusal"),
        ("max_tokens", "max_tokens"),
        ("pause_turn", "unexpected_stop_reason: pause_turn"),
    ],
)
def test_stop_reason_is_checked_before_the_text_is_trusted(stop_reason: str, error: str) -> None:
    body = json.dumps({"candidates": [CANDIDATE], "forget_requests": []})
    result = extractor_with(replying(message(body, stop_reason))).extract(user_turn("I moved."))
    assert (result.error, result.candidates) == (error, [])


def test_reply_without_a_text_block_is_an_error() -> None:
    thinking_only = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    result = extractor_with(replying(message("", content=thinking_only))).extract(user_turn("Hi."))
    assert result.error == "no_text_block"


@pytest.mark.parametrize(
    ("status", "kind", "error"),
    [
        (429, "rate_limit_error", "rate_limited"),
        (401, "authentication_error", "authentication_failed"),
        (400, "invalid_request_error", "bad_request: "),
        (529, "overloaded_error", "api_status_529"),
        (500, "api_error", "api_status_500"),
    ],
)
def test_api_errors_become_typed_results_not_exceptions(status: int, kind: str, error: str) -> None:
    payload = {"type": "error", "error": {"type": kind, "message": "synthetic failure"}}
    result = extractor_with(replying(payload, status)).extract(user_turn("I live in Lisbon."))
    assert result.error is not None
    assert result.error.startswith(error)
    assert result.candidates == []


def test_connection_failure_is_reported() -> None:
    def handler(request: Any) -> Any:
        raise httpx2.ConnectError("synthetic network failure", request=request)

    result = extractor_with(handler).extract(user_turn("I live in Lisbon."))
    assert result.error == "connection_error"


def test_parse_payload_validates_and_clamps() -> None:
    assert parse_payload("not json").error == "invalid_json: Expecting value"
    assert parse_payload("[1, 2]").error == "invalid_shape: expected an object"
    bad = parse_payload(json.dumps({"candidates": [{**CANDIDATE, "type": "opinion"}]}))
    assert bad.error is not None
    assert bad.error.startswith("invalid_candidate")
    clamped = parse_payload(json.dumps({"candidates": [{**CANDIDATE, "importance": 7}]}))
    assert clamped.candidates[0].importance == 1.0
    requests = parse_payload(json.dumps({"candidates": [], "forget_requests": ["the job", " "]}))
    assert requests.forget_requests == ["the job"]
    assert parse_payload("{}").candidates == []


def test_build_user_message_without_known_keys() -> None:
    assert build_user_message(user_turn("Hello."), []).startswith("Known keys: (none)\n")


def test_extractor_plugs_into_the_write_policy(tmp_path: Any) -> None:
    replies = iter(
        [
            {
                "candidates": [
                    {
                        **CANDIDATE,
                        "text": "User lives in Lisbon.",
                        "value": "Lisbon",
                        "replaces_value": None,
                    }
                ],
                "forget_requests": [],
            },
            {
                "candidates": [
                    CANDIDATE,
                    {
                        **CANDIDATE,
                        "key": None,
                        "value": None,
                        "text": "User may buy a boat.",
                        "hedged": True,
                        "replaces_value": None,
                    },
                ],
                "forget_requests": [],
            },
        ]
    )

    def handler(request: Any) -> Any:
        return httpx2.Response(200, json=message(json.dumps(next(replies))))

    system = MemorySystem(
        FileStore(tmp_path), extractor=extractor_with(handler), clock=ManualClock(START)
    )
    system.observe(user_turn("I live in Lisbon."))
    report = system.observe(user_turn("I moved to Porto last month.", session="s2"))
    assert [(d.action, d.reason) for d in report.decisions] == [
        ("superseded", "corrected"),
        ("rejected", "hedged"),
    ]
    [record] = system.store.list_records()
    assert (record.value, record.provenance.extractor) == ("Porto", "anthropic")
    assert [entry.value for entry in record.history] == ["Lisbon"]


def test_an_extractor_error_stores_nothing_and_is_reported(tmp_path: Any) -> None:
    payload = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    system = MemorySystem(
        FileStore(tmp_path),
        extractor=extractor_with(replying(payload, 429)),
        clock=ManualClock(START),
    )
    report = system.observe(user_turn("I live in Lisbon."))
    assert (report.error, report.decisions) == ("rate_limited", [])
    assert system.store.list_records() == []
