"""The one interface every back end implements. Policies import nothing else."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from agent_memory.models import MemoryRecord, MemoryType


class StoreError(Exception):
    """Base class for store failures a caller can act on."""


class DuplicateKeyError(StoreError):
    """A record with this key already exists; the caller should update it instead."""


class VersionConflictError(StoreError):
    """The record changed since it was read; the caller should re-read and retry."""


class NotFoundError(StoreError):
    """The record does not exist (it may have been deleted by another writer)."""


@dataclass(frozen=True)
class SearchHit:
    """`score` is on the back end's own scale; the recall policy normalises it."""

    record: MemoryRecord
    score: float


@runtime_checkable
class MemoryStore(Protocol):
    name: str

    def add(self, record: MemoryRecord) -> MemoryRecord: ...

    def get(self, memory_id: str) -> MemoryRecord | None: ...

    def find_by_key(self, key: str) -> MemoryRecord | None: ...

    def update(self, record: MemoryRecord, expected_version: int) -> MemoryRecord: ...

    def delete(self, memory_id: str) -> bool: ...

    def list_records(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]: ...

    def search(self, query: str, limit: int) -> list[SearchHit]: ...

    def close(self) -> None: ...


def sort_hits(hits: list[SearchHit], limit: int) -> list[SearchHit]:
    """Deterministic order shared by all back ends: score, then recency, then id."""
    ordered = sorted(
        hits, key=lambda hit: (-hit.score, -hit.record.updated_at.timestamp(), hit.record.id)
    )
    return ordered[: max(limit, 0)]


def sort_records(records: list[MemoryRecord]) -> list[MemoryRecord]:
    return sorted(records, key=lambda record: (record.created_at, record.id))
