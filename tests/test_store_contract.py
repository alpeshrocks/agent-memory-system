"""Behaviour every back end must share. Runs once per back end via the `store` fixture."""

from __future__ import annotations

from datetime import timedelta

import pytest

from agent_memory.models import MemoryType
from agent_memory.stores.base import (
    DuplicateKeyError,
    MemoryStore,
    NotFoundError,
    VersionConflictError,
)
from tests.conftest import START, make_record


def test_add_get_list_roundtrip(store: MemoryStore) -> None:
    record = make_record()
    store.add(record)
    assert store.get(record.id) == record
    assert store.find_by_key("user.location") == record
    assert store.list_records() == [record]
    assert store.list_records(MemoryType.EPISODIC) == []
    assert store.get("missing") is None
    assert store.find_by_key("missing") is None


def test_keys_are_unique(store: MemoryStore) -> None:
    store.add(make_record("mem_a"))
    with pytest.raises(DuplicateKeyError):
        store.add(make_record("mem_b"))
    store.add(make_record("mem_c", text="User likes tea.", key=None, value=None))
    store.add(make_record("mem_d", text="User likes coffee.", key=None, value=None))
    assert len(store.list_records()) == 3


def test_update_checks_the_version(store: MemoryStore) -> None:
    record = store.add(make_record())
    changed = record.model_copy(
        update={"text": "User lives in Porto.", "value": "Porto", "version": 2}
    )
    store.update(changed, expected_version=1)
    assert store.get(record.id) == changed
    with pytest.raises(VersionConflictError):
        store.update(changed.model_copy(update={"version": 3}), expected_version=1)
    with pytest.raises(NotFoundError):
        store.update(make_record("mem_missing", key=None), expected_version=1)


def test_delete_is_idempotent(store: MemoryStore) -> None:
    record = store.add(make_record())
    assert store.delete(record.id) is True
    assert store.delete(record.id) is False
    assert store.get(record.id) is None
    assert store.search("Lisbon", 5) == []


def test_search_finds_and_orders_deterministically(store: MemoryStore) -> None:
    store.add(make_record("mem_a"))
    store.add(make_record("mem_b", "User's favourite tea is oolong.", "user.tea", "oolong"))
    hits = store.search("Which city does the user live in, Lisbon?", 5)
    assert hits[0].record.id == "mem_a"
    assert store.search("Lisbon", 0) == []
    again = store.search("Which city does the user live in, Lisbon?", 5)
    assert [hit.record.id for hit in hits] == [hit.record.id for hit in again]


def test_search_reflects_updates(store: MemoryStore) -> None:
    record = store.add(make_record())
    moved = record.model_copy(
        update={
            "text": "User lives in Tallinn.",
            "value": "Tallinn",
            "version": 2,
            "updated_at": START + timedelta(days=3),
        }
    )
    store.update(moved, 1)
    assert [hit.record.text for hit in store.search("Tallinn", 3)][:1] == ["User lives in Tallinn."]
