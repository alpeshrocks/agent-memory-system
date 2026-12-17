"""Typed records that cross every boundary in the system: stores, policies, CLI, MCP."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_memory.clock import ensure_utc


class MemoryType(StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Provenance(_Model):
    """Where a value came from. `observed_at` orders competing values for one key."""

    session_id: str
    turn_index: int = 0
    extractor: str = "manual"
    observed_at: datetime

    @field_validator("observed_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    def order_key(self) -> tuple[datetime, str, int]:
        return (self.observed_at, self.session_id, self.turn_index)


class HistoryEntry(_Model):
    """A superseded value. History is kept for inspection and is never recalled."""

    value: str | None = None
    text: str
    version: int
    valid_from: datetime
    valid_to: datetime
    provenance: Provenance

    @field_validator("valid_from", "valid_to")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class MemoryRecord(_Model):
    id: str
    type: MemoryType
    text: str = Field(min_length=1)
    key: str | None = None
    value: str | None = None
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: datetime
    updated_at: datetime
    provenance: Provenance
    confirmed: Provenance | None = None
    version: int = Field(default=1, ge=1)
    history: list[HistoryEntry] = Field(default_factory=list)
    supersedes: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("created_at", "updated_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)

    def latest_statement(self) -> Provenance:
        """The most recent time the current value was stated: a later restatement
        (`confirmed`) if there is one, otherwise the first statement."""
        return self.confirmed or self.provenance

    @field_validator("key")
    @classmethod
    def _blank_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class Turn(_Model):
    session_id: str
    index: int
    role: Literal["user", "assistant"]
    text: str
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return ensure_utc(value)


class MemoryCandidate(_Model):
    """What an extractor proposes. The write policy decides whether it is stored."""

    type: MemoryType
    text: str = Field(min_length=1)
    key: str | None = None
    value: str | None = None
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    quote: str = ""
    replaces_value: str | None = None
    retracts: bool = False
    hedged: bool = False
    ephemeral: bool = False


class ExtractionResult(_Model):
    candidates: list[MemoryCandidate] = Field(default_factory=list)
    forget_requests: list[str] = Field(default_factory=list)
    error: str | None = None


WriteAction = Literal["added", "merged", "superseded", "history", "rejected", "forgotten"]


class WriteDecision(_Model):
    action: WriteAction
    reason: str
    memory_id: str | None = None
    candidate: MemoryCandidate | None = None


class WriteReport(_Model):
    session_id: str
    turn_index: int
    decisions: list[WriteDecision] = Field(default_factory=list)
    error: str | None = None

    def stored(self) -> list[WriteDecision]:
        return [
            d for d in self.decisions if d.action in {"added", "merged", "superseded", "history"}
        ]


class ScoredMemory(_Model):
    record: MemoryRecord
    score: float
    relevance: float
    recency: float
    importance: float
    tokens: int


class RecallResult(_Model):
    query: str
    items: list[ScoredMemory] = Field(default_factory=list)
    context: str = ""
    tokens: int = 0
    considered: int = 0
    dropped_for_budget: int = 0


class ForgetReport(_Model):
    expired: list[str] = Field(default_factory=list)
    consolidated: dict[str, list[str]] = Field(default_factory=dict)
