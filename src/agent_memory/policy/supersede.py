"""Pure functions for the one invariant the system must never break.

For any key there is one record. It holds one current value; earlier values sit
in a bounded history that recall never reads. Which value is current is decided
by when it was said, not by when the write arrived, so two sessions that write
out of order converge on the same record.
"""

from __future__ import annotations

from datetime import datetime

from agent_memory.models import HistoryEntry, MemoryCandidate, MemoryRecord, Provenance
from agent_memory.textutil import content_terms, jaccard, normalise

_ARTICLES = ("a ", "an ", "the ")


def canonical_value(value: str | None) -> str:
    if value is None:
        return ""
    text = normalise(value).strip(" .!?,;:\"'")
    for article in _ARTICLES:
        if text.startswith(article):
            text = text[len(article) :]
    return text


def same_statement(record: MemoryRecord, candidate: MemoryCandidate) -> bool:
    if record.value is not None or candidate.value is not None:
        return canonical_value(record.value) == canonical_value(candidate.value)
    return jaccard(content_terms(record.text), content_terms(candidate.text)) >= 0.999


def restate(
    record: MemoryRecord,
    candidate: MemoryCandidate,
    now: datetime,
    provenance: Provenance,
    history_limit: int = 3,
) -> MemoryRecord:
    """A restatement refreshes the record: this is what resets its decay.

    It also widens the period the current value is known to cover. A later
    restatement is recorded as `confirmed`, so that a value said in between,
    arriving late, cannot displace it. An earlier one moves the first statement
    back, unless another value was current in between, in which case the earlier
    period is a history entry of its own.
    """
    update: dict[str, object] = {
        "updated_at": max(now, record.updated_at),
        "importance": max(record.importance, candidate.importance),
        "version": record.version + 1,
    }
    order = provenance.order_key()
    at = provenance.observed_at
    if order > record.latest_statement().order_key():
        update["confirmed"] = provenance
    elif order < record.provenance.order_key() and not _seen(
        record, candidate, candidate.text, provenance
    ):
        if any(entry.provenance.order_key() > order for entry in record.history):
            if not _restates_history(record, candidate, candidate.text, at):
                entry = _entry(candidate.value, candidate.text, record.version, provenance, at)
                history = _chain([*record.history, entry], record.provenance.observed_at)
                update["history"] = history[-history_limit:] if history_limit > 0 else []
        else:
            update["provenance"] = provenance
            update["confirmed"] = record.latest_statement()
            update["history"] = _chain(record.history, at)
    return record.model_copy(update=update)


def _chain(history: list[HistoryEntry], current_from: datetime) -> list[HistoryEntry]:
    """Order history by statement time; each entry ends where the next value begins."""
    ordered = sorted(history, key=lambda entry: entry.provenance.order_key())
    for position, entry in enumerate(ordered):
        later = ordered[position + 1].valid_from if position + 1 < len(ordered) else current_from
        ordered[position] = entry.model_copy(update={"valid_to": later})
    return ordered


def _same(value: str | None, text: str, other_value: str | None, other_text: str) -> bool:
    if value is None and other_value is None:
        return text == other_text
    return canonical_value(value) == canonical_value(other_value)


def _seen(record: MemoryRecord, candidate: MemoryCandidate, text: str, source: Provenance) -> bool:
    """Whether this exact statement, from this exact turn, is already in the record.

    Replaying a turn must change nothing. Two different values from one turn are
    not a replay: the later candidate is the correction and is applied.
    """
    order = source.order_key()
    stated = {record.provenance.order_key(), record.latest_statement().order_key()}
    if order in stated and _same(candidate.value, text, record.value, record.text):
        return True
    return any(
        entry.provenance.order_key() == order
        and _same(candidate.value, text, entry.value, entry.text)
        for entry in record.history
    )


def _entry(
    value: str | None, text: str, version: int, provenance: Provenance, until: datetime
) -> HistoryEntry:
    return HistoryEntry(
        value=value,
        text=text,
        version=version,
        valid_from=provenance.observed_at,
        valid_to=until,
        provenance=provenance,
    )


def _restates_history(
    record: MemoryRecord, candidate: MemoryCandidate, text: str, at: datetime
) -> bool:
    """An old value said again while it was still the value adds nothing to history."""
    return any(
        entry.valid_from <= at < entry.valid_to
        and _same(candidate.value, text, entry.value, entry.text)
        for entry in record.history
    )


def supersede(
    record: MemoryRecord,
    candidate: MemoryCandidate,
    provenance: Provenance,
    now: datetime,
    history_limit: int,
    text: str | None = None,
) -> tuple[MemoryRecord, bool]:
    """Return the new record and whether the candidate became the current value."""
    new_text = text or candidate.text
    if _seen(record, candidate, new_text, provenance):
        return record, False
    order = provenance.order_key()
    became_current = order >= record.latest_statement().order_key()
    history = list(record.history)
    current: dict[str, object] = {}
    source = record.provenance
    at = provenance.observed_at
    if became_current:
        history.append(_entry(record.value, record.text, record.version, record.provenance, at))
        source = provenance
        current = {"text": new_text, "value": candidate.value, "confirmed": None}
    else:
        if _restates_history(record, candidate, new_text, at):
            return record, False
        history.append(_entry(candidate.value, new_text, record.version, provenance, at))
        if record.confirmed is not None and order > record.provenance.order_key():
            # The current value was said, replaced by this candidate, then said again:
            # the first statement becomes history and the restatement is the source.
            history.append(_entry(record.value, record.text, record.version, record.provenance, at))
            source = record.confirmed
            current = {"confirmed": None}
    history = _chain(history, source.observed_at)
    updated = record.model_copy(
        update={
            **current,
            "provenance": source,
            "history": history[-history_limit:] if history_limit > 0 else [],
            "version": record.version + 1,
            "updated_at": max(now, record.updated_at),
            "importance": max(record.importance, candidate.importance),
        }
    )
    return updated, became_current
