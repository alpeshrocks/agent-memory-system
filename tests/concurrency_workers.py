"""Worker functions for the two-process tests. They run in spawned interpreters,
so they must be importable at module level and open their own store handles."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from agent_memory.clock import ManualClock
from agent_memory.factory import open_store
from agent_memory.memory import MemorySystem
from agent_memory.stores.base import VersionConflictError
from tests.conftest import START

COUNTER_ID = "mem_counter"


def increment(backend: str, root: str, times: int) -> int:
    """Read-modify-write a counter under optimistic concurrency. Returns conflicts seen."""
    store = open_store(backend, Path(root))
    conflicts = 0
    try:
        for _ in range(times):
            while True:
                record = store.get(COUNTER_ID)
                assert record is not None
                count = int(record.value or "0") + 1
                changed = record.model_copy(
                    update={
                        "value": str(count),
                        "text": f"Counter is {count}.",
                        "version": record.version + 1,
                    }
                )
                try:
                    store.update(changed, expected_version=record.version)
                    break
                except VersionConflictError:
                    conflicts += 1
    finally:
        store.close()
    return conflicts


def session_writes(backend: str, root: str, session: str, days: list[int]) -> list[str]:
    """One session stating the user's city on the given days, through the full policy."""
    system = MemorySystem(open_store(backend, Path(root)), clock=ManualClock(START))
    actions: list[str] = []
    try:
        for day in days:
            decision = system.remember(
                f"User lives in {session}-city-{day:03d}.",
                key="user.location",
                value=f"{session}-city-{day:03d}",
                session_id=session,
                observed_at=START + timedelta(days=day),
            )
            actions.append(decision.action)
    finally:
        system.close()
    return actions
