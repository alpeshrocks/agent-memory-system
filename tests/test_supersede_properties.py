"""Property tests for the invariant: one record per key, one current value, and
recall never shows a stale value next to (or instead of) the current one."""

from __future__ import annotations

import itertools
import random
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent_memory.clock import ManualClock
from agent_memory.factory import BACKENDS, open_store
from agent_memory.memory import MemorySystem
from agent_memory.textutil import contains_phrase
from tests.conftest import START

CITIES = ["Lisbon", "Porto", "Faro", "Braga", "Tallinn", "Riga", "Turin", "Graz"]
TEAS = ["oolong", "sencha", "rooibos", "assam"]

Write = tuple[str, str, int]  # (attribute, value, day)

writes = st.lists(
    st.one_of(
        st.tuples(st.just("city"), st.sampled_from(CITIES), st.integers(0, 400)),
        st.tuples(st.just("tea"), st.sampled_from(TEAS), st.integers(0, 400)),
    ),
    min_size=1,
    max_size=8,
    unique_by=lambda write: (write[0], write[2]),
)


def build(backend: str, root: Path) -> MemorySystem:
    counter = itertools.count(1)
    return MemorySystem(
        open_store(backend, root),
        clock=ManualClock(START + timedelta(days=500)),
        id_factory=lambda: f"mem_{next(counter):04d}",
    )


def apply(system: MemorySystem, sequence: list[Write]) -> None:
    for attribute, value, day in sequence:
        if attribute == "city":
            text, key = f"User lives in {value}.", "user.location"
        else:
            text, key = f"User's favourite tea is {value}.", "user.favourite_tea"
        system.remember(
            text,
            key=key,
            value=value,
            session_id=f"day{day:03d}",
            observed_at=START + timedelta(days=day),
        )


def expected(sequence: list[Write], attribute: str) -> tuple[str | None, set[str], set[str]]:
    """The gold current value, the stale values, and every value ever stated."""
    mine = sorted((day, value) for attr, value, day in sequence if attr == attribute)
    if not mine:
        return None, set(), set()
    current = mine[-1][1]
    stated = {value for _, value in mine}
    return current, stated - {current}, stated


@pytest.mark.parametrize("backend", BACKENDS)
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sequence=writes, order=st.randoms(use_true_random=False))
def test_current_value_wins_and_stale_values_never_surface(
    backend: str, sequence: list[Write], order: object
) -> None:
    shuffled = list(sequence)
    order.shuffle(shuffled)  # type: ignore[attr-defined]
    with tempfile.TemporaryDirectory() as folder:
        system = build(backend, Path(folder))
        try:
            apply(system, shuffled)
            records = system.store.list_records()
            keys = [record.key for record in records]
            assert len(keys) == len(set(keys)), "one record per key"
            for attribute, key, question in (
                ("city", "user.location", "Which city does the user live in?"),
                ("tea", "user.favourite_tea", "What is the user's favourite tea?"),
            ):
                current, stale, stated = expected(sequence, attribute)
                record = system.store.find_by_key(key)
                if current is None:
                    assert record is None
                    continue
                assert record is not None
                assert record.value == current
                assert {entry.value for entry in record.history} <= stated
                assert len(record.history) <= 3
                assert contains_phrase(system.recall(question, budget_tokens=512).context, current)
                # Asking by the stale value itself must not bring it back either.
                for query in (question, " ".join(sorted(stale)) or question):
                    context = system.recall(query, budget_tokens=512).context
                    for value in stale:
                        assert not contains_phrase(context, value)
                for value in stale:
                    hits = system.store.search(value, 10)
                    assert all(not contains_phrase(hit.record.text, value) for hit in hits)
        finally:
            system.close()


@pytest.mark.parametrize("backend", BACKENDS)
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sequence=writes, seed=st.integers(0, 10_000))
def test_any_arrival_order_converges_to_the_same_current_values(
    backend: str, sequence: list[Write], seed: int
) -> None:
    shuffled = list(sequence)
    random.Random(seed).shuffle(shuffled)
    outcomes = []
    for ordering in (sequence, shuffled):
        with tempfile.TemporaryDirectory() as folder:
            system = build(backend, Path(folder))
            try:
                apply(system, ordering)
                outcomes.append(
                    sorted((r.key, r.value, r.text) for r in system.store.list_records())
                )
            finally:
                system.close()
    assert outcomes[0] == outcomes[1]


def snapshot(system: MemorySystem) -> list[tuple[object, ...]]:
    return [(r.key, r.value, r.text, r.history, r.provenance) for r in system.store.list_records()]


@pytest.mark.parametrize("backend", BACKENDS)
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sequence=writes)
def test_replaying_an_in_order_log_is_exactly_idempotent(
    backend: str, sequence: list[Write]
) -> None:
    """At-least-once delivery of a session log must not grow or reorder history."""
    ordered = sorted(sequence, key=lambda write: write[2])
    with tempfile.TemporaryDirectory() as folder:
        system = build(backend, Path(folder))
        try:
            apply(system, ordered)
            first = snapshot(system)
            apply(system, ordered)
            assert snapshot(system) == first
        finally:
            system.close()


@pytest.mark.parametrize("backend", BACKENDS)
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sequence=writes)
def test_replaying_any_log_keeps_the_current_values(backend: str, sequence: list[Write]) -> None:
    """Out of order, history is best effort; the current value is still exact."""
    with tempfile.TemporaryDirectory() as folder:
        system = build(backend, Path(folder))
        try:
            apply(system, sequence)
            first = [(r.key, r.value, r.text) for r in system.store.list_records()]
            apply(system, sequence)
            assert [(r.key, r.value, r.text) for r in system.store.list_records()] == first
            assert all(len(r.history) <= 3 for r in system.store.list_records())
        finally:
            system.close()
