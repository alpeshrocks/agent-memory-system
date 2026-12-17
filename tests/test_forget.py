from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path

import pytest

from agent_memory.clock import ManualClock
from agent_memory.embedding import HashingEmbedder
from agent_memory.memory import MemorySystem
from agent_memory.models import MemoryRecord, MemoryType
from agent_memory.policy.forget import ForgetConfig, RuleBasedSummariser, strength
from agent_memory.stores.graph_store import GraphStore
from agent_memory.stores.vector_store import VectorStore
from tests.conftest import START, make_record

MARKER = "zircon-lantern-7731"


def episode(identifier: str, text: str, day: int, importance: float = 0.4) -> MemoryRecord:
    return make_record(
        identifier, text, None, None, MemoryType.EPISODIC, START + timedelta(days=day), importance
    )


def test_strength_is_importance_times_decay() -> None:
    record = make_record(importance=0.8)
    config = ForgetConfig()
    assert strength(record, START, config) == pytest.approx(0.8)
    assert strength(record, START + timedelta(days=180), config) == pytest.approx(0.4)
    assert strength(record, START + timedelta(days=360), config) == pytest.approx(0.2)


def test_decay_expires_weak_memories_only_when_the_clock_says_so(
    system: MemorySystem, clock: ManualClock
) -> None:
    system.store.add(make_record("mem_fact", importance=0.7))
    system.store.add(episode("mem_ep", "On 2026-01-05, user fixed a flat tyre.", 0, 0.4))
    system.store.add(
        make_record(
            "mem_pin", "User is allergic to peanuts.", "user.allergy", "peanuts", importance=0.95
        )
    )
    assert system.sweep().expired == []
    clock.advance(days=89)  # 0.4 * 0.5 ** (89 / 30) = 0.0512, still above 0.05
    assert system.sweep().expired == []
    clock.advance(days=2)  # 0.4 * 0.5 ** (91 / 30) = 0.0489
    assert system.sweep().expired == ["mem_ep"]
    clock.advance(days=5000)
    assert system.sweep().expired == ["mem_fact"]
    assert [record.id for record in system.store.list_records()] == ["mem_pin"]


def test_restating_a_memory_resets_its_decay(system: MemorySystem, clock: ManualClock) -> None:
    system.remember("User keeps bees.", importance=0.31)
    clock.advance(days=400)
    system.remember("User keeps bees.", importance=0.31)
    clock.advance(days=100)
    assert system.sweep().expired == []
    clock.advance(days=400)
    assert len(system.sweep().expired) == 1


def test_reads_do_not_change_strength(system: MemorySystem, clock: ManualClock) -> None:
    system.store.add(make_record())
    before = system.store.list_records()
    clock.advance(days=50)
    system.recall("Lisbon")
    system.store.search("Lisbon", 5)
    assert system.store.list_records() == before


def test_old_episodes_consolidate_into_a_monthly_summary(
    system: MemorySystem, clock: ManualClock
) -> None:
    system.store.add(episode("mem_e1", "On 2026-01-05, user fixed a flat tyre.", 0))
    system.store.add(episode("mem_e2", "On 2026-01-09, user rode to Sintra.", 4, 0.5))
    system.store.add(episode("mem_e3", "On 2026-02-20, user bought new brake pads.", 46))
    clock.advance(days=50)
    report = system.sweep()
    [(summary_id, sources)] = report.consolidated.items()
    assert sources == ["mem_e1", "mem_e2"]
    summary = system.store.get(summary_id)
    assert summary is not None
    assert summary.key == "episodes.2026-01"
    assert summary.text == (
        "Summary of 2026-01: On 2026-01-05, user fixed a flat tyre. "
        "On 2026-01-09, user rode to Sintra."
    )
    assert summary.supersedes == ["mem_e1", "mem_e2"]
    assert summary.importance == pytest.approx(0.6)
    assert summary.provenance.extractor == "consolidation"
    assert system.store.get("mem_e1") is None
    assert system.store.get("mem_e3") is not None  # too recent, and alone in its month
    assert system.sweep().consolidated == {}


def test_a_late_episode_joins_the_existing_summary(
    system: MemorySystem, clock: ManualClock
) -> None:
    system.store.add(episode("mem_e1", "On 2026-01-05, user fixed a flat tyre.", 0))
    system.store.add(episode("mem_e2", "On 2026-01-09, user rode to Sintra.", 4))
    clock.advance(days=50)
    [summary_id] = system.sweep().consolidated
    system.store.add(episode("mem_e4", "On 2026-01-20, user joined a cycling club.", 15))
    report = system.sweep()
    assert report.consolidated == {summary_id: ["mem_e4"]}
    summary = system.store.get(summary_id)
    assert summary is not None
    assert "cycling club" in summary.text
    assert "flat tyre" in summary.text
    assert summary.supersedes == ["mem_e1", "mem_e2", "mem_e4"]


def test_summariser_is_extractive_and_counts_what_it_drops() -> None:
    episodes = [
        episode(
            f"mem_{n}", f"On 2026-01-{n:02d}, user visited allotment plot number {n} and dug it.", n
        )
        for n in range(1, 9)
    ]
    text = RuleBasedSummariser(max_chars=150).summarise(episodes)
    assert text.endswith("further episodes not kept.)")
    kept = [e for e in episodes if e.text in text]
    assert 1 <= len(kept) < len(episodes)
    assert f"({len(episodes) - len(kept)} further" in text
    duplicate = [episode("a", "User rode to Sintra.", 1), episode("b", "User rode to Sintra!", 2)]
    assert (
        RuleBasedSummariser().summarise(duplicate)
        == "User rode to Sintra. (1 further episodes not kept.)"
    )


def test_custom_summariser_is_used(
    store: object, clock: ManualClock, ids: Callable[[], str]
) -> None:
    class Counting:
        def summarise(self, episodes: Sequence[MemoryRecord]) -> str:
            return f"{len(episodes)} rides."

    system = MemorySystem(store, clock=clock, id_factory=ids, summariser=Counting())  # type: ignore[arg-type]
    system.store.add(episode("mem_e1", "On 2026-01-05, user fixed a flat tyre.", 0))
    system.store.add(episode("mem_e2", "On 2026-01-09, user rode to Sintra.", 4))
    clock.advance(days=50)
    [summary_id] = system.sweep().consolidated
    assert system.store.get(summary_id).text == "Summary of 2026-01: 2 rides."  # type: ignore[union-attr]


def test_forgetting_a_source_episode_also_removes_its_summary(
    system: MemorySystem, clock: ManualClock
) -> None:
    system.store.add(episode("mem_e1", "On 2026-01-05, user fixed a flat tyre.", 0))
    system.store.add(episode("mem_e2", "On 2026-01-09, user rode to Sintra.", 4))
    clock.advance(days=50)
    [summary_id] = system.sweep().consolidated
    assert system.forget("mem_e1") == [summary_id]
    assert system.store.list_records() == []
    assert system.forget("mem_e1") == []


def _file_bytes(root: Path) -> bytes:
    return b"".join(path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file())


def test_hard_delete_leaves_no_trace_on_disk_file_store(
    system: MemorySystem, tmp_path: Path
) -> None:
    system.remember(f"User's locker code word is {MARKER}.", key="user.locker", value=MARKER)
    decision = system.remember(
        f"User's locker code word is {MARKER}-new.", key="user.locker", value=f"{MARKER}-new"
    )
    assert decision.memory_id is not None
    assert MARKER.encode() in _file_bytes(tmp_path)
    assert system.forget(decision.memory_id) == [decision.memory_id]
    assert MARKER.encode() not in _file_bytes(tmp_path)


def test_hard_delete_removes_embeddings_and_history_from_sqlite(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "vector.sqlite", HashingEmbedder())
    clock = ManualClock(START)
    system = MemorySystem(store, clock=clock)
    first = system.remember(
        f"User's locker code word is {MARKER}.", key="user.locker", value=MARKER
    )
    system.remember(
        f"User's locker code word is {MARKER}-new.", key="user.locker", value=f"{MARKER}-new"
    )
    assert first.memory_id is not None
    assert store.has_embedding(first.memory_id)
    assert len(store.get(first.memory_id).history) == 1  # type: ignore[union-attr]
    system.forget(first.memory_id)
    assert not store.has_embedding(first.memory_id)
    assert store.search(MARKER, 5) == []
    system.close()
    assert MARKER.encode() not in _file_bytes(tmp_path)


def test_hard_delete_removes_graph_relations(tmp_path: Path) -> None:
    store = GraphStore(tmp_path / "graph.sqlite")
    system = MemorySystem(store, clock=ManualClock(START))
    decision = system.remember(f"User works at {MARKER}.", key="user.employer", value=MARKER)
    assert decision.memory_id is not None
    assert any(fact.object == MARKER for fact in store.facts())
    system.forget(decision.memory_id)
    assert store.facts() == []
    system.close()
    assert MARKER.encode() not in _file_bytes(tmp_path)
