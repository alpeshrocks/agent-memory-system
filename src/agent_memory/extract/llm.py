"""Model-backed extractor on the Anthropic SDK with structured output.

The request asks for JSON that matches a schema (`output_config.format`), so the
reply is parsed and validated instead of scraped. Every failure a caller could
act on comes back as `ExtractionResult.error`; a post-turn memory pass must never
take down the turn it follows. No measured result in this repository uses this
class: it needs a paid API, so it is unit tested against a fake transport.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from agent_memory.models import ExtractionResult, MemoryCandidate, MemoryType, Turn

if TYPE_CHECKING:
    import anthropic
    from anthropic.types import (
        MessageParam,
        OutputConfigParam,
        TextBlockParam,
        ThinkingConfigAdaptiveParam,
    )

Effort = Literal["low", "medium", "high", "xhigh", "max"]

logger = logging.getLogger(__name__)

# Extraction runs after every turn, which makes it a high-volume worker role.
DEFAULT_MODEL = "claude-haiku-5-5"
MODEL_ENV = "AGENTMEM_EXTRACTOR_MODEL"

SYSTEM_PROMPT = """You maintain the long-term memory of an assistant. You are given one \
message from the user. Decide what in it is worth remembering in a later session, weeks from now.

Propose a memory only for durable information about the user:
- semantic: stable facts about the user (where they live, their work, people and things in their life).
- procedural: how the user wants things done (standing instructions, formats, preferences).
- episodic: a specific event that happened to the user, with enough detail to be useful later.

Do not propose a memory for small talk, questions, one-off requests, moods, the weather, \
general knowledge, or anything the user is only considering. If the user is clearly unsure, \
still propose the memory but set hedged to true. If it only matters today, set ephemeral to true.

Write `text` as one short third-person sentence about "User" that states the current value \
only. Never repeat a value the user has just replaced. When a fact has a natural slot, give it \
a `key` such as "user.location" or "user.pref.units", and put the bare value in `value`. Reuse \
a key from the list of known keys whenever the message updates that fact. If the user corrects \
an earlier value, put the old value in `replaces_value`. If the user says something is no \
longer true, set `retracts` to true. `quote` is the exact sentence from the message that \
supports the memory.

If the user asks for something to be forgotten or deleted, add a short description of it to \
`forget_requests` and do not propose a memory for it. Never store passwords, keys, card or \
account numbers, or government identifiers."""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": [t.value for t in MemoryType]},
                    "text": {"type": "string"},
                    "key": {"type": ["string", "null"]},
                    "value": {"type": ["string", "null"]},
                    "importance": {"type": "number"},
                    "quote": {"type": "string"},
                    "replaces_value": {"type": ["string", "null"]},
                    "retracts": {"type": "boolean"},
                    "hedged": {"type": "boolean"},
                    "ephemeral": {"type": "boolean"},
                },
                "required": [
                    "type",
                    "text",
                    "key",
                    "value",
                    "importance",
                    "quote",
                    "replaces_value",
                    "retracts",
                    "hedged",
                    "ephemeral",
                ],
                "additionalProperties": False,
            },
        },
        "forget_requests": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["candidates", "forget_requests"],
    "additionalProperties": False,
}


@dataclass
class ExtractorUsage:
    """Running totals, so a caller can price a session and check cache hits."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def build_user_message(turn: Turn, known_keys: Sequence[str]) -> str:
    keys = ", ".join(sorted(known_keys)) if known_keys else "(none)"
    return (
        f"Known keys: {keys}\n"
        f"Date of the message: {turn.timestamp.date().isoformat()}\n"
        f"Message from the user:\n<message>\n{turn.text}\n</message>"
    )


def parse_payload(raw: str) -> ExtractionResult:
    """Validate the model's JSON. Importance is clamped; anything else invalid is an error."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        return ExtractionResult(error=f"invalid_json: {error.msg}")
    if not isinstance(payload, dict):
        return ExtractionResult(error="invalid_shape: expected an object")
    candidates: list[MemoryCandidate] = []
    for raw_item in payload.get("candidates", []):
        item = raw_item
        if isinstance(item, dict) and isinstance(item.get("importance"), int | float):
            item = {**item, "importance": min(1.0, max(0.0, float(item["importance"])))}
        try:
            candidates.append(MemoryCandidate.model_validate(item))
        except ValidationError as error:
            return ExtractionResult(error=f"invalid_candidate: {error.errors()[0]['msg']}")
    requests = [str(r) for r in payload.get("forget_requests", []) if str(r).strip()]
    return ExtractionResult(candidates=candidates, forget_requests=requests)


class AnthropicExtractor:
    name = "anthropic"

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str | None = None,
        max_tokens: int = 4000,
        effort: Effort = "low",
    ) -> None:
        import anthropic  # noqa: PLC0415 - optional dependency

        self._anthropic = anthropic
        self._client = client or anthropic.Anthropic()
        self._model = model or os.environ.get(MODEL_ENV, DEFAULT_MODEL)
        self._max_tokens = max_tokens
        self._effort = effort
        self.usage = ExtractorUsage()

    @property
    def model(self) -> str:
        return self._model

    def extract(self, turn: Turn, known_keys: Sequence[str] = ()) -> ExtractionResult:
        if turn.role != "user":
            return ExtractionResult()
        sdk = self._anthropic
        # The system prompt is the stable prefix and carries the cache breakpoint; the
        # known keys and the message change on every call, so they come after it.
        system: list[TextBlockParam] = [
            {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
        ]
        messages: list[MessageParam] = [
            {"role": "user", "content": build_user_message(turn, known_keys)}
        ]
        thinking: ThinkingConfigAdaptiveParam = {"type": "adaptive"}
        output_config: OutputConfigParam = {
            "effort": self._effort,
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        }
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                thinking=thinking,
                output_config=output_config,
                system=system,
                messages=messages,
            )
        except sdk.RateLimitError:
            return ExtractionResult(error="rate_limited")
        except sdk.AuthenticationError:
            return ExtractionResult(error="authentication_failed")
        except sdk.BadRequestError as error:
            return ExtractionResult(error=f"bad_request: {error.message}")
        except sdk.APIStatusError as error:
            return ExtractionResult(error=f"api_status_{error.status_code}")
        except sdk.APIConnectionError:
            return ExtractionResult(error="connection_error")
        self._record_usage(response.usage)
        if response.stop_reason == "refusal":
            return ExtractionResult(error="refusal")
        if response.stop_reason == "max_tokens":
            return ExtractionResult(error="max_tokens")
        if response.stop_reason != "end_turn":
            return ExtractionResult(error=f"unexpected_stop_reason: {response.stop_reason}")
        text = next((block.text for block in response.content if block.type == "text"), None)
        if text is None:
            return ExtractionResult(error="no_text_block")
        return parse_payload(text)

    def _record_usage(self, usage: Any) -> None:
        self.usage.calls += 1
        self.usage.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.usage.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        self.usage.cache_read_tokens += int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        self.usage.cache_write_tokens += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        logger.debug("extractor cache read tokens so far: %d", self.usage.cache_read_tokens)
