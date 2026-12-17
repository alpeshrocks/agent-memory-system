from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from agent_memory.models import MemoryType
from agent_memory.policy.recall import HEADER, RecallConfig, RecallPolicy, recency
from agent_memory.stores.base import MemoryStore
from agent_memory.stores.file_store import FileStore
from agent_memory.tokens import ApproxTokenCounter
from tests.conftest import START, make_record

NOW = START + timedelta(days=10)


def test_weights_are_documented_and_sum_to_one() -> None:
    config = RecallConfig()
    assert (config.weight_relevance, config.weight_recency, config.weight_importance) == (
        0.6,
        0.25,
        0.15,
    )
    with pytest.raises(ValueError, match="sum to 1"):
        RecallConfig(weight_relevance=0.9)


def test_recency_halves_every_half_life() -> None:
    record = make_record()
    assert recency(record, START, 30) == 1.0
    assert recency(record, START + timedelta(days=30), 30) == pytest.approx(0.5)
    assert recency(record, START - timedelta(days=5), 30) == 1.0


def test_score_is_the_weighted_sum(store: MemoryStore) -> None:
    store.add(make_record("mem_a", importance=0.8))
    store.add(make_record("mem_b", "User's favourite tea is oolong.", "user.tea", "oolong"))
    result = RecallPolicy().recall(store, "Which city does the user live in?", NOW, 200)
    top = result.items[0]
    assert top.record.id == "mem_a"
    assert top.relevance == 1.0
    assert top.score == pytest.approx(0.6 * 1.0 + 0.25 * 0.5 ** (10 / 180) + 0.15 * 0.8)
    assert result.context.splitlines()[0] == HEADER
    assert result.context.splitlines()[1] == "- User lives in Lisbon."
    assert result.tokens == ApproxTokenCounter().count(result.context)


def test_budget_is_never_exceeded_and_smaller_items_fill_the_gap(store: MemoryStore) -> None:
    long_text = "User lives in Lisbon near the river in a flat with a small balcony and a view."
    store.add(make_record("mem_a", long_text, importance=0.9))
    store.add(make_record("mem_b", "User lives in Lisbon.", None, None, importance=0.2))
    policy = RecallPolicy(
        RecallConfig(weight_relevance=0.0, weight_recency=0.0, weight_importance=1.0)
    )
    wide = policy.recall(store, "Lisbon", NOW, 200)
    assert [item.record.id for item in wide.items] == ["mem_a", "mem_b"]
    for budget in range(0, 60):
        result = policy.recall(store, "Lisbon", NOW, budget)
        assert result.tokens <= budget
        assert result.considered == 2
        assert len(result.items) + result.dropped_for_budget == 2
    narrow = policy.recall(store, "Lisbon", NOW, 14)
    assert [item.record.id for item in narrow.items] == ["mem_b"]
    assert narrow.dropped_for_budget == 1
    assert policy.recall(store, "Lisbon", NOW, 3).context == ""


def test_ties_break_on_importance_then_time_then_id(store: MemoryStore) -> None:
    later = START + timedelta(days=1)
    store.add(make_record("mem_c", "User likes oolong tea.", None, None))
    store.add(make_record("mem_b", "User likes oolong tea!", None, None))
    store.add(make_record("mem_a", "User likes oolong tea?", None, None, when=later))
    store.add(make_record("mem_d", "User likes oolong tea...", None, None, importance=0.71))
    policy = RecallPolicy(
        RecallConfig(weight_relevance=1.0, weight_recency=0.0, weight_importance=0.0)
    )
    first = [item.record.id for item in policy.recall(store, "oolong tea", NOW, 500).items]
    assert first == ["mem_d", "mem_a", "mem_b", "mem_c"]
    for _ in range(3):
        again = [item.record.id for item in policy.recall(store, "oolong tea", NOW, 500).items]
        assert again == first


def test_standing_instructions_are_always_candidates(store: MemoryStore) -> None:
    store.add(make_record("mem_a"))
    store.add(
        make_record(
            "mem_p",
            "Always give distances in kilometres.",
            "user.pref.distance",
            "kilometres",
            MemoryType.PROCEDURAL,
        )
    )
    result = RecallPolicy().recall(store, "Which city does the user live in?", NOW, 200)
    assert [item.record.id for item in result.items] == ["mem_a", "mem_p"]
    assert result.items[1].relevance == 0.0


def test_procedural_inclusion_can_be_switched_off(tmp_path: Path) -> None:
    files = FileStore(tmp_path)
    files.add(make_record("mem_a"))
    files.add(
        make_record(
            "mem_p", "Always give distances in kilometres.", None, None, MemoryType.PROCEDURAL
        )
    )
    policy = RecallPolicy(RecallConfig(include_procedural=False))
    result = policy.recall(files, "Which city does the user live in?", NOW, 200)
    assert [item.record.id for item in result.items] == ["mem_a"]


def test_empty_store_recalls_nothing(store: MemoryStore) -> None:
    result = RecallPolicy().recall(store, "anything", NOW, 100)
    assert (result.items, result.context, result.tokens, result.considered) == ([], "", 0, 0)
