from __future__ import annotations

import pytest

from agent_memory.extract.rules import RuleBasedExtractor
from agent_memory.models import MemoryCandidate, MemoryType
from tests.conftest import user_turn


def extract(text: str) -> list[MemoryCandidate]:
    return RuleBasedExtractor().extract(user_turn(text)).candidates


@pytest.mark.parametrize(
    ("text", "key", "value", "stored"),
    [
        ("I live in Lisbon.", "user.location", "Lisbon", "User lives in Lisbon."),
        (
            "Actually, I moved to Porto last month.",
            "user.location",
            "Porto",
            "User lives in Porto.",
        ),
        ("I live in Porto now, not Lisbon.", "user.location", "Porto", "User lives in Porto."),
        ("I'm vegetarian.", "user.diet", "vegetarian", "User is vegetarian."),
        ("My dog is called Biscuit.", "user.dog", "Biscuit", "User's dog is Biscuit."),
        (
            "My hourly rate is 65 euros.",
            "user.hourly_rate",
            "65 euros",
            "User's hourly rate is 65 euros.",
        ),
        (
            "My favourite tea is oolong.",
            "user.favourite_tea",
            "oolong",
            "User's favourite tea is oolong.",
        ),
    ],
)
def test_semantic_facts_get_a_stable_key(text: str, key: str, value: str, stored: str) -> None:
    [candidate] = extract(text)
    assert candidate.type is MemoryType.SEMANTIC
    assert (candidate.key, candidate.value, candidate.text) == (key, value, stored)
    assert candidate.quote
    assert candidate.quote in text


def test_one_sentence_can_hold_two_facts() -> None:
    name, location = extract("My name is Mara and I live in Lisbon.")
    assert (name.key, name.value) == ("user.name", "Mara")
    assert (location.key, location.value) == ("user.location", "Lisbon")


@pytest.mark.parametrize(
    ("text", "stored", "key"),
    [
        (
            "Always give distances in kilometres.",
            "Always give distances in kilometres.",
            "user.pref.distance",
        ),
        ("Please don't use emojis in your replies.", "Do not use emojis in your replies.", None),
        ("I prefer short answers.", "User prefers short answers.", "user.pref.length"),
        (
            "From now on, answer in British English.",
            "Answer in British English.",
            "user.pref.spelling",
        ),
    ],
)
def test_standing_instructions_are_procedural(text: str, stored: str, key: str | None) -> None:
    [candidate] = extract(text)
    assert candidate.type is MemoryType.PROCEDURAL
    assert candidate.text == stored
    assert candidate.key == key


def test_dated_events_are_episodic_and_carry_the_turn_date() -> None:
    [candidate] = extract("Last week I ran the Lisbon half marathon.")
    assert candidate.type is MemoryType.EPISODIC
    assert candidate.text == "On 2026-01-05, user ran the Lisbon half marathon."
    assert candidate.importance < 0.5


@pytest.mark.parametrize(
    "text",
    [
        "I might move to Berlin next year.",
        "I'm tired today.",
        "Thanks, that helps!",
        "What is the weather like?",
        "Can you check this paragraph?",
        "",
    ],
)
def test_small_talk_hedges_and_questions_yield_nothing(text: str) -> None:
    assert extract(text) == []


def test_replacement_names_the_value_it_replaces() -> None:
    [candidate] = extract("I switched from Vim to Helix.")
    assert (candidate.value, candidate.replaces_value) == ("Helix", "Vim")


def test_retraction_and_forget_request_are_distinct() -> None:
    [retraction] = extract("I no longer work at Kestrel Labs.")
    assert retraction.retracts is True
    result = RuleBasedExtractor().extract(user_turn("Forget that I work at Kestrel Labs."))
    assert result.candidates == []
    assert result.forget_requests == ["I work at Kestrel Labs"]


def test_extraction_is_deterministic() -> None:
    text = "My name is Mara and I live in Lisbon. Always give distances in kilometres."
    assert extract(text) == extract(text)
