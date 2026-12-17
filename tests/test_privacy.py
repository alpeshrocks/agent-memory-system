"""Every value here is synthetic: published test numbers or obviously invented strings."""

from __future__ import annotations

import pytest

from agent_memory.memory import MemorySystem
from agent_memory.policy.privacy import (
    ALL_CATEGORIES,
    DEFAULT_BLOCKED,
    PrivacyFilter,
    iban_valid,
    luhn_valid,
)
from tests.conftest import user_turn

SYNTHETIC = [
    ("My password is hunter2-synthetic.", "credentials"),
    ("The API key is sk-synthetic0000000000.", "credentials"),
    ("My PIN is 0000.", "credentials"),
    ("My card number is 4111 1111 1111 1111.", "payment_card"),
    ("Card: 4111-1111-1111-1111", "payment_card"),
    ("My passport number is X0000000.", "government_id"),
    ("My social security number is 000-00-0000.", "government_id"),
    ("My IBAN is GB82 WEST 1234 5698 7654 32.", "bank_account"),
    ("My account number is 00000000.", "bank_account"),
]


@pytest.mark.parametrize(("text", "category"), SYNTHETIC)
def test_blocked_categories_are_recognised(text: str, category: str) -> None:
    assert PrivacyFilter().category([text]) == category


@pytest.mark.parametrize(
    "text",
    [
        "User lives in Lisbon.",
        "User's hourly rate is 65 euros.",
        "User ran 4111 metres in 1111 seconds.",
        "Order 1234 5678 9012 3456 arrived.",  # sixteen digits that fail the Luhn check
        "User keeps a password manager.",
        "User renewed a passport in March.",
        "User opened a savings account.",
    ],
)
def test_ordinary_facts_are_not_blocked(text: str) -> None:
    assert PrivacyFilter().category([text]) is None


def test_opt_in_categories() -> None:
    assert PrivacyFilter().category(["User was diagnosed with diabetes."]) is None
    assert PrivacyFilter().category(["Reach the user at someone@example.com."]) is None
    strict = PrivacyFilter(frozenset(ALL_CATEGORIES))
    assert strict.category(["User was diagnosed with diabetes."]) == "health"
    assert strict.category(["Reach the user at someone@example.com."]) == "contact"
    assert DEFAULT_BLOCKED < ALL_CATEGORIES
    with pytest.raises(ValueError, match="unknown privacy categories"):
        PrivacyFilter(frozenset({"shoe_size"}))


def test_checksums() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert iban_valid("GB82 WEST 1234 5698 7654 32")
    assert not iban_valid("GB82 WEST 1234 5698 7654 33")
    assert not iban_valid("GB82")


@pytest.mark.parametrize(("text", "category"), SYNTHETIC)
def test_blocked_text_never_reaches_a_store(system: MemorySystem, text: str, category: str) -> None:
    """Enforced at write time: nothing to redact later because nothing was written."""
    report = system.observe(user_turn(f"I live in Lisbon. {text}"))
    assert all(
        decision.reason == f"privacy:{category}" and decision.candidate is None
        for decision in report.decisions
        if decision.action == "rejected"
    )
    stored = " ".join(record.model_dump_json() for record in system.store.list_records())
    for secret in (
        "hunter2",
        "sk-synthetic",
        "4111",
        "X0000000",
        "000-00-0000",
        "GB82",
        "00000000",
    ):
        assert secret not in stored
    assert "Lisbon" in stored
