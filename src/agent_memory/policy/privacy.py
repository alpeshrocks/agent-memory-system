"""Categories of information that are never stored.

The filter runs at write time, before a candidate reaches any store, and it
reports the category only: a rejection must not copy the secret into a log.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

_CREDENTIAL = re.compile(
    r"\b(?:password|passcode|passphrase|pin(?: code| number)?|api[- ]?key|secret(?: key)?|"
    r"access token|auth token|private key|recovery (?:code|phrase)|seed phrase)\b"
    r"[^.\n]{0,24}?(?:\bis\b|:|=)\s*\S+"
    r"|\bsk-[A-Za-z0-9_-]{8,}\b|\bAKIA[0-9A-Z]{16}\b|\bghp_[A-Za-z0-9]{20,}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_GOVERNMENT = re.compile(
    r"\b\d{3}-\d{2}-\d{4}\b"
    r"|\b(?:passport|national insurance|social security|driving licen[cs]e|driver'?s licen[cs]e|"
    r"tax (?:id|identification)|national id|aadhaar)\b[^.\n]{0,24}?(?:number|no\.?|#)?"
    r"[^.\n]{0,12}?(?:\bis\b|:|=)\s*[A-Z0-9][A-Z0-9 -]{4,}",
    re.IGNORECASE,
)
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_BANK = re.compile(
    r"\b(?:account|routing|sort code|iban|swift|bic)\b[^.\n]{0,16}?(?:number|no\.?|code)?"
    r"[^.\n]{0,8}?(?:\bis\b|:|=)\s*[A-Z0-9][A-Z0-9 -]{5,}",
    re.IGNORECASE,
)
_HEALTH = re.compile(
    r"\b(diagnosed with|diagnosis|prescribed|prescription|medication|antidepressants?|therapy|"
    r"therapist|psychiatrist|depression|anxiety disorder|bipolar|diabetes|diabetic|cancer|"
    r"chemotherapy|hiv|epilepsy|pregnan(?:t|cy)|miscarriage|surgery|blood pressure|insulin)\b",
    re.IGNORECASE,
)
_CONTACT = re.compile(
    r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b|(?<!\d)\+?\d[\d ()-]{8,14}\d(?!\d)", re.IGNORECASE
)

DEFAULT_BLOCKED = frozenset({"credentials", "payment_card", "government_id", "bank_account"})
ALL_CATEGORIES = DEFAULT_BLOCKED | {"health", "contact"}


def luhn_valid(digits: str) -> bool:
    total = 0
    for position, character in enumerate(reversed(digits)):
        number = int(character)
        if position % 2 == 1:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def iban_valid(candidate: str) -> bool:
    compact = candidate.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(number) % 97 == 1


def _has_card(text: str) -> bool:
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            return True
    return False


def _has_bank(text: str) -> bool:
    if _BANK.search(text):
        return True
    return any(iban_valid(match.group(0)) for match in _IBAN.finditer(text))


@dataclass(frozen=True)
class PrivacyFilter:
    blocked: frozenset[str] = DEFAULT_BLOCKED

    def __post_init__(self) -> None:
        unknown = self.blocked - ALL_CATEGORIES
        if unknown:
            raise ValueError(f"unknown privacy categories: {sorted(unknown)}")

    def category(self, parts: Iterable[str | None]) -> str | None:
        """The first blocked category found in any part, or None when storable."""
        text = " ".join(part for part in parts if part)
        checks: tuple[tuple[str, Callable[[str], bool]], ...] = (
            ("credentials", lambda value: bool(_CREDENTIAL.search(value))),
            ("payment_card", _has_card),
            ("government_id", lambda value: bool(_GOVERNMENT.search(value))),
            ("bank_account", _has_bank),
            ("health", lambda value: bool(_HEALTH.search(value))),
            ("contact", lambda value: bool(_CONTACT.search(value))),
        )
        for name, found in checks:
            if name in self.blocked and found(text):
                return name
        return None
