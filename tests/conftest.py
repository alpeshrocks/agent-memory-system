from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_memory.clock import ManualClock
from agent_memory.factory import BACKENDS, open_store
from agent_memory.memory import MemorySystem
from agent_memory.models import MemoryRecord, MemoryType, Provenance, Turn
from agent_memory.stores.base import MemoryStore

START = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock(START)


@pytest.fixture
def ids() -> Callable[[], str]:
    counter = itertools.count(1)
    return lambda: f"mem_{next(counter):04d}"


@pytest.fixture(params=BACKENDS)
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[MemoryStore]:
    opened = open_store(request.param, tmp_path / request.param)
    yield opened
    opened.close()


@pytest.fixture
def system(store: MemoryStore, clock: ManualClock, ids: Callable[[], str]) -> MemorySystem:
    return MemorySystem(store, clock=clock, id_factory=ids)


def make_record(
    identifier: str = "mem_a",
    text: str = "User lives in Lisbon.",
    key: str | None = "user.location",
    value: str | None = "Lisbon",
    memory_type: MemoryType = MemoryType.SEMANTIC,
    when: datetime = START,
    importance: float = 0.7,
) -> MemoryRecord:
    return MemoryRecord(
        id=identifier,
        type=memory_type,
        text=text,
        key=key,
        value=value,
        importance=importance,
        created_at=when,
        updated_at=when,
        provenance=Provenance(session_id="s1", turn_index=0, extractor="test", observed_at=when),
    )


def user_turn(text: str, when: datetime = START, session: str = "s1", index: int = 0) -> Turn:
    return Turn(session_id=session, index=index, role="user", text=text, timestamp=when)
