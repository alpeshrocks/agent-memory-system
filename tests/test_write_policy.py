from __future__ import annotations

from datetime import timedelta

import pytest

from agent_memory.memory import MemorySystem, PrivacyRejectedError
from agent_memory.models import MemoryCandidate, MemoryType
from agent_memory.policy.write import WriteConfig, durability_rejection
from agent_memory.stores.base import NotFoundError
from tests.conftest import START, user_turn


def texts(system: MemorySystem) -> list[str]:
    return sorted(record.text for record in system.store.list_records())


def test_new_fact_is_added_with_provenance(system: MemorySystem) -> None:
    report = system.observe(user_turn("I live in Lisbon.", session="alpha", index=4))
    [decision] = report.decisions
    assert (decision.action, decision.reason) == ("added", "new")
    [record] = system.store.list_records()
    assert record.provenance.session_id == "alpha"
    assert record.provenance.turn_index == 4
    assert record.provenance.extractor == "rules"
    assert record.provenance.observed_at == START
    assert record.version == 1


def test_assistant_turns_are_not_a_source(system: MemorySystem) -> None:
    turn = user_turn("I live in Lisbon.").model_copy(update={"role": "assistant"})
    assert system.observe(turn).decisions == []
    assert system.store.list_records() == []


def test_restating_a_fact_merges_instead_of_duplicating(system: MemorySystem) -> None:
    system.observe(user_turn("I live in Lisbon."))
    report = system.observe(user_turn("I live in Lisbon.", START + timedelta(days=2), "s2"))
    assert [d.action for d in report.decisions] == ["merged"]
    [record] = system.store.list_records()
    assert record.version == 2
    assert record.history == []
    assert record.updated_at >= START


def test_correction_replaces_the_value_and_keeps_history(system: MemorySystem) -> None:
    system.observe(user_turn("I live in Lisbon."))
    report = system.observe(user_turn("I moved to Porto.", START + timedelta(days=30), "s2"))
    assert [(d.action, d.reason) for d in report.decisions] == [("superseded", "corrected")]
    [record] = system.store.list_records()
    assert (record.value, record.text, record.version) == ("Porto", "User lives in Porto.", 2)
    [old] = record.history
    assert (old.value, old.text, old.version) == ("Lisbon", "User lives in Lisbon.", 1)
    assert old.valid_from == START
    assert old.valid_to == START + timedelta(days=30)
    assert old.provenance.session_id == "s1"


def test_history_is_bounded(store: object, clock: object, ids: object) -> None:
    system = MemorySystem(
        store, clock=clock, id_factory=ids, write_config=WriteConfig(history_limit=2)
    )  # type: ignore[arg-type]
    for day, city in enumerate(["Lisbon", "Porto", "Faro", "Braga", "Evora"]):
        system.observe(user_turn(f"I live in {city}.", START + timedelta(days=day), f"s{day}"))
    [record] = system.store.list_records()
    assert record.value == "Evora"
    assert [entry.value for entry in record.history] == ["Faro", "Braga"]


def test_late_arriving_older_value_goes_to_history(system: MemorySystem) -> None:
    system.observe(user_turn("I live in Porto.", START + timedelta(days=30), "s2"))
    report = system.observe(user_turn("I live in Lisbon.", START, "s1"))
    assert [(d.action, d.reason) for d in report.decisions] == [("history", "older_than_current")]
    [record] = system.store.list_records()
    assert record.value == "Porto"
    assert [entry.value for entry in record.history] == ["Lisbon"]


def test_replaying_the_same_turn_changes_nothing(system: MemorySystem) -> None:
    system.observe(user_turn("I live in Lisbon."))
    correction = user_turn("I moved to Porto.", START + timedelta(days=30), "s2")
    system.observe(correction)
    before = system.store.list_records()
    report = system.observe(correction)
    assert [d.action for d in report.decisions] == ["merged"]
    after = system.store.list_records()
    assert [(r.value, r.history) for r in after] == [(r.value, r.history) for r in before]


def test_switch_rewrites_the_record_that_holds_the_old_value(system: MemorySystem) -> None:
    system.observe(user_turn("My editor is Vim."))
    system.observe(user_turn("I switched from Vim to Helix.", START + timedelta(days=5), "s2"))
    [record] = system.store.list_records()
    assert record.value == "Helix"
    assert "Vim" not in record.text
    assert [entry.value for entry in record.history] == ["Vim"]


def test_retraction_replaces_the_fact_it_negates(system: MemorySystem) -> None:
    system.observe(user_turn("I work at Kestrel Labs."))
    system.observe(user_turn("I no longer work at Kestrel Labs.", START + timedelta(days=9), "s2"))
    [record] = system.store.list_records()
    assert record.text == "User does not work at Kestrel Labs any more."
    assert [entry.text for entry in record.history] == ["User works at Kestrel Labs."]


def test_forget_request_hard_deletes(system: MemorySystem) -> None:
    system.observe(user_turn("I work at Kestrel Labs."))
    system.observe(user_turn("I live in Lisbon.", index=1))
    report = system.observe(user_turn("Forget that I work at Kestrel Labs.", index=2))
    assert [(d.action, d.reason) for d in report.decisions] == [("forgotten", "user_request")]
    assert texts(system) == ["User lives in Lisbon."]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"hedged": True}, "hedged"),
        ({"ephemeral": True}, "ephemeral"),
        ({"importance": 0.1}, "low_importance"),
        ({"text": "Rain."}, "trivial"),
        ({"text": "User likes " + "very " * 80 + "long sentences."}, "too_long"),
    ],
)
def test_durability_filter_names_its_reason(change: dict[str, object], reason: str) -> None:
    base = MemoryCandidate(type=MemoryType.SEMANTIC, text="User likes oolong tea.", importance=0.6)
    assert durability_rejection(base, WriteConfig()) is None
    assert durability_rejection(base.model_copy(update=change), WriteConfig()) == reason


def test_keyed_candidates_are_never_trivial() -> None:
    candidate = MemoryCandidate(
        type=MemoryType.SEMANTIC, text="User is 34.", key="user.age", value="34"
    )
    assert durability_rejection(candidate, WriteConfig()) is None


def test_keyless_near_duplicate_keeps_the_more_specific_wording(system: MemorySystem) -> None:
    system.remember("User likes oolong tea.")
    decision = system.remember("User likes oolong tea from Taiwan.")
    assert (decision.action, decision.reason) == ("merged", "refined")
    assert texts(system) == ["User likes oolong tea from Taiwan."]
    decision = system.remember("User likes oolong tea.")
    assert (decision.action, decision.reason) == ("merged", "restated")
    assert texts(system) == ["User likes oolong tea from Taiwan."]


def test_keyless_restatement_does_not_strip_a_key(system: MemorySystem) -> None:
    system.remember("User lives in Lisbon.", key="user.location", value="Lisbon")
    decision = system.remember("User lives in Lisbon.")
    assert decision.action == "merged"
    [record] = system.store.list_records()
    assert (record.key, record.value) == ("user.location", "Lisbon")


def test_manual_edit_moves_the_old_statement_to_history(system: MemorySystem) -> None:
    decision = system.remember("User lives in Lisbon.", key="user.location", value="Lisbon")
    assert decision.memory_id is not None
    edited = system.edit(decision.memory_id, text="User lives in Sintra.", value="Sintra")
    assert edited.version == 2
    assert [entry.value for entry in edited.history] == ["Lisbon"]
    unchanged = system.edit(decision.memory_id, importance=0.9)
    assert unchanged.importance == 0.9
    assert len(unchanged.history) == 1
    with pytest.raises(NotFoundError):
        system.edit("mem_missing", text="x")


def test_manual_writes_pass_the_privacy_filter(system: MemorySystem) -> None:
    decision = system.remember("User's password is hunter2-synthetic.")
    assert (decision.action, decision.reason) == ("rejected", "privacy:credentials")
    kept = system.remember("User lives in Lisbon.", key="user.location", value="Lisbon")
    assert kept.memory_id is not None
    with pytest.raises(PrivacyRejectedError, match="credentials"):
        system.edit(kept.memory_id, text="User's password is hunter2-synthetic.")
    assert texts(system) == ["User lives in Lisbon."]


def test_restated_value_is_not_displaced_by_a_late_older_correction(system: MemorySystem) -> None:
    """Found by the property tests: Lisbon (day 0), Lisbon again (day 2), then a
    day-1 "Porto" arriving late used to win, because a restatement did not move
    the point in time the current value was last stated."""
    system.observe(user_turn("I live in Lisbon.", START, "s0"))
    system.observe(user_turn("I live in Lisbon.", START + timedelta(days=2), "s2"))
    system.observe(user_turn("I live in Porto.", START + timedelta(days=1), "s1"))
    [record] = system.store.list_records()
    assert record.value == "Lisbon"
    assert record.provenance.session_id == "s2"
    assert record.confirmed is None
    assert [(e.value, e.valid_from, e.valid_to) for e in record.history] == [
        ("Lisbon", START, START + timedelta(days=1)),
        ("Porto", START + timedelta(days=1), START + timedelta(days=2)),
    ]


def test_two_values_from_one_instant_are_a_correction_not_a_replay(system: MemorySystem) -> None:
    first = system.remember("User's rate is 60 euros.", key="user.rate", value="60 euros")
    second = system.remember("User's rate is 65 euros.", key="user.rate", value="65 euros")
    assert (second.action, second.memory_id) == ("superseded", first.memory_id)
    [record] = system.store.list_records()
    assert record.value == "65 euros"
    assert [entry.value for entry in record.history] == ["60 euros"]
    again = system.remember("User's rate is 65 euros.", key="user.rate", value="65 euros")
    assert again.action == "merged"
    assert len(system.store.list_records()[0].history) == 1
