"""Append-only audit log of every read and write.

Entries carry identifiers and metadata, never memory text or query text. That is
a deliberate cost to debuggability: a log that quoted content would keep a copy
of everything a user asked to have deleted. Entries are hash-chained so that an
edit or a removed line is detectable with `agentmem audit --verify`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_memory.clock import Clock
from agent_memory.models import MemoryRecord, MemoryType
from agent_memory.stores.base import MemoryStore, SearchHit

GENESIS = "0" * 64


class AuditEntry(BaseModel):
    seq: int
    ts: str
    op: str
    backend: str
    actor: str
    session_id: str | None = None
    memory_id: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    prev: str
    hash: str = ""

    def digest(self) -> str:
        body = self.model_dump(exclude={"hash"})
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class AuditVerification:
    ok: bool
    entries: int
    first_bad_seq: int | None = None


def fingerprint(text: str) -> str:
    """Lets two log lines be recognised as the same query without storing it."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class AuditLog:
    def __init__(self, path: Path, clock: Clock) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._clock = clock

    @property
    def path(self) -> Path:
        return self._path

    def _tail(self, handle: Any) -> tuple[int, str]:
        handle.seek(0)
        last = None
        for line in handle:
            if line.strip():
                last = line
        if last is None:
            return 0, GENESIS
        entry = AuditEntry.model_validate_json(last)
        return entry.seq, entry.hash

    def append(
        self,
        op: str,
        backend: str,
        actor: str = "system",
        session_id: str | None = None,
        memory_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> AuditEntry:
        with open(self._path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                seq, previous = self._tail(handle)
                entry = AuditEntry(
                    seq=seq + 1,
                    ts=self._clock.now().isoformat(),
                    op=op,
                    backend=backend,
                    actor=actor,
                    session_id=session_id,
                    memory_id=memory_id,
                    detail=detail or {},
                    prev=previous,
                )
                entry.hash = entry.digest()
                handle.seek(0, 2)
                handle.write(entry.model_dump_json() + "\n")
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return entry

    def entries(self) -> list[AuditEntry]:
        if not self._path.exists():
            return []
        with open(self._path, encoding="utf-8") as handle:
            return [AuditEntry.model_validate_json(line) for line in handle if line.strip()]

    def verify(self) -> AuditVerification:
        previous = GENESIS
        count = 0
        if not self._path.exists():
            return AuditVerification(ok=True, entries=0)
        with open(self._path, encoding="utf-8") as handle:
            for number, line in enumerate((ln for ln in handle if ln.strip()), start=1):
                try:
                    entry = AuditEntry.model_validate_json(line)
                except ValueError:
                    return AuditVerification(False, count, number)
                if entry.seq != number or entry.prev != previous or entry.hash != entry.digest():
                    return AuditVerification(False, count, number)
                previous = entry.hash
                count += 1
        return AuditVerification(ok=True, entries=count)


class AuditedStore:
    """Wraps any back end so that no read or write can bypass the log."""

    def __init__(self, inner: MemoryStore, audit: AuditLog) -> None:
        self._inner = inner
        self._audit = audit
        self.name = inner.name
        self.actor = "system"
        self.session_id: str | None = None

    @property
    def inner(self) -> MemoryStore:
        return self._inner

    def _log(self, op: str, memory_id: str | None = None, **detail: Any) -> None:
        self._audit.append(
            op,
            backend=self._inner.name,
            actor=self.actor,
            session_id=self.session_id,
            memory_id=memory_id,
            detail=detail,
        )

    def add(self, record: MemoryRecord) -> MemoryRecord:
        stored = self._inner.add(record)
        self._log("add", stored.id, type=stored.type.value, key=stored.key, version=stored.version)
        return stored

    def get(self, memory_id: str) -> MemoryRecord | None:
        record = self._inner.get(memory_id)
        self._log("read", memory_id, found=record is not None)
        return record

    def find_by_key(self, key: str) -> MemoryRecord | None:
        record = self._inner.find_by_key(key)
        self._log("read", None if record is None else record.id, key=key, found=record is not None)
        return record

    def update(self, record: MemoryRecord, expected_version: int) -> MemoryRecord:
        stored = self._inner.update(record, expected_version)
        self._log(
            "update",
            stored.id,
            key=stored.key,
            from_version=expected_version,
            version=stored.version,
            history=len(stored.history),
        )
        return stored

    def delete(self, memory_id: str) -> bool:
        deleted = self._inner.delete(memory_id)
        self._log("delete", memory_id, deleted=deleted)
        return deleted

    def list_records(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]:
        records = self._inner.list_records(memory_type)
        self._log(
            "list", type=None if memory_type is None else memory_type.value, count=len(records)
        )
        return records

    def search(self, query: str, limit: int) -> list[SearchHit]:
        hits = self._inner.search(query, limit)
        self._log(
            "search",
            query_fingerprint=fingerprint(query),
            query_chars=len(query),
            limit=limit,
            results=[hit.record.id for hit in hits],
        )
        return hits

    def close(self) -> None:
        self._inner.close()
