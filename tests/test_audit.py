from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agent_memory.audit import AuditLog, fingerprint
from agent_memory.clock import ManualClock
from agent_memory.memory import MemorySystem
from agent_memory.stores.base import MemoryStore
from tests.conftest import user_turn


@pytest.fixture
def audited(
    store: MemoryStore, clock: ManualClock, ids: Callable[[], str], tmp_path: Path
) -> MemorySystem:
    return MemorySystem(
        store, clock=clock, id_factory=ids, audit=AuditLog(tmp_path / "audit.jsonl", clock)
    )


def ops(system: MemorySystem) -> list[str]:
    assert system.audit is not None
    return [entry.op for entry in system.audit.entries()]


def test_every_write_and_read_is_logged(audited: MemorySystem) -> None:
    audited.observe(user_turn("I live in Lisbon."))
    audited.observe(user_turn("I moved to Porto.", index=1))
    audited.recall("Which city does the user live in?")
    [record] = audited.store.list_records()
    audited.store.get(record.id)
    audited.forget(record.id)
    seen = ops(audited)
    for op in ("add", "update", "search", "recall", "list", "read", "delete"):
        assert op in seen, op
    assert audited.audit is not None
    entries = audited.audit.entries()
    assert [entry.seq for entry in entries] == list(range(1, len(entries) + 1))
    added = next(entry for entry in entries if entry.op == "add")
    assert (added.actor, added.session_id, added.memory_id) == ("write_policy", "s1", record.id)
    recalled = next(entry for entry in entries if entry.op == "recall")
    assert recalled.detail["injected"] == [record.id]
    assert recalled.detail["query_fingerprint"] == fingerprint("Which city does the user live in?")


def test_rejections_are_logged_without_the_rejected_text(
    audited: MemorySystem, tmp_path: Path
) -> None:
    audited.observe(user_turn("My password is hunter2-synthetic."))
    assert audited.audit is not None
    [rejection] = [entry for entry in audited.audit.entries() if entry.op == "reject"]
    assert rejection.detail["reason"] == "privacy:credentials"
    assert "hunter2" not in (tmp_path / "audit.jsonl").read_text()


def test_the_log_holds_ids_and_metadata_never_memory_text(
    audited: MemorySystem, tmp_path: Path
) -> None:
    audited.observe(user_turn("I live in Lisbon and my dog is called Biscuit."))
    audited.recall("Where is Biscuit?")
    audited.store.search("Lisbon", 3)
    raw = (tmp_path / "audit.jsonl").read_text()
    for word in ("Lisbon", "Biscuit", "Where"):
        assert word not in raw


def test_log_is_append_only_and_tamper_evident(audited: MemorySystem, tmp_path: Path) -> None:
    audited.observe(user_turn("I live in Lisbon."))
    audited.recall("city")
    assert audited.audit is not None
    path = tmp_path / "audit.jsonl"
    check = audited.audit.verify()
    assert check.ok
    assert check.entries == len(path.read_text().splitlines())
    before = path.read_text()
    audited.recall("city")
    assert path.read_text().startswith(before)

    lines = path.read_text().splitlines()
    edited = json.loads(lines[1])
    edited["actor"] = "someone_else"
    path.write_text("\n".join([lines[0], json.dumps(edited), *lines[2:]]) + "\n")
    tampered = audited.audit.verify()
    assert (tampered.ok, tampered.first_bad_seq) == (False, 2)

    path.write_text("\n".join([lines[0], *lines[2:]]) + "\n")
    assert audited.audit.verify().first_bad_seq == 2
    path.write_text("\n".join(lines[:-1]) + "\nnot json\n")
    assert audited.audit.verify().ok is False


def test_empty_log_verifies(tmp_path: Path, clock: ManualClock) -> None:
    log = AuditLog(tmp_path / "nested" / "audit.jsonl", clock)
    assert log.entries() == []
    assert log.verify().ok
    first = log.append("add", "file")
    second = log.append("read", "file", memory_id="mem_1")
    assert second.prev == first.hash
    assert log.verify().entries == 2
