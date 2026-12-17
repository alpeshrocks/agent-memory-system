"""Post-turn write policy: extract, filter, deduplicate, supersede, record provenance."""

from __future__ import annotations

import logging
import random
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from agent_memory.clock import Clock
from agent_memory.extract.base import Extractor
from agent_memory.models import (
    MemoryCandidate,
    MemoryRecord,
    Provenance,
    Turn,
    WriteDecision,
    WriteReport,
)
from agent_memory.policy.privacy import PrivacyFilter
from agent_memory.policy.supersede import canonical_value, restate, same_statement, supersede
from agent_memory.stores.base import (
    DuplicateKeyError,
    MemoryStore,
    NotFoundError,
    VersionConflictError,
)
from agent_memory.stores.file_store import searchable_terms
from agent_memory.textutil import contains_phrase, content_terms, extract_entities, jaccard

logger = logging.getLogger(__name__)
IdFactory = Callable[[], str]
RejectHook = Callable[[Turn | None, str], None]
_RETRACTION_WORDS = frozenset({"longer", "anymore", "stop", "stopp", "quit", "cancell", "cancel"})


def new_memory_id() -> str:
    return f"mem_{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class WriteConfig:
    min_importance: float = 0.3
    min_content_terms: int = 2
    max_chars: int = 300
    dedup_threshold: float = 0.8
    history_limit: int = 3
    retract_threshold: float = 0.5
    forget_threshold: float = 0.6
    max_attempts: int = 32
    backoff_cap_seconds: float = 0.02
    source_roles: tuple[str, ...] = ("user",)


def durability_rejection(candidate: MemoryCandidate, config: WriteConfig) -> str | None:
    """Why a candidate is not durable enough to store, or None when it is."""
    if candidate.hedged:
        return "hedged"
    if candidate.ephemeral:
        return "ephemeral"
    if candidate.importance < config.min_importance:
        return "low_importance"
    if candidate.key is None and len(content_terms(candidate.text)) < config.min_content_terms:
        return "trivial"
    if len(candidate.text) > config.max_chars:
        return "too_long"
    return None


class WritePolicy:
    def __init__(
        self,
        store: MemoryStore,
        extractor: Extractor,
        clock: Clock,
        config: WriteConfig | None = None,
        privacy: PrivacyFilter | None = None,
        id_factory: IdFactory = new_memory_id,
        on_reject: RejectHook | None = None,
    ) -> None:
        self._store = store
        self._extractor = extractor
        self._clock = clock
        self._config = config or WriteConfig()
        self._privacy = privacy or PrivacyFilter()
        self._new_id = id_factory
        self._on_reject = on_reject

    @property
    def config(self) -> WriteConfig:
        return self._config

    @property
    def privacy(self) -> PrivacyFilter:
        return self._privacy

    def apply(self, turn: Turn) -> WriteReport:
        report = WriteReport(session_id=turn.session_id, turn_index=turn.index)
        if turn.role not in self._config.source_roles:
            return report
        known = sorted(record.key for record in self._store.list_records() if record.key)
        result = self._extractor.extract(turn, known)
        report.error = result.error
        provenance = Provenance(
            session_id=turn.session_id,
            turn_index=turn.index,
            extractor=self._extractor.name,
            observed_at=turn.timestamp,
        )
        for request in result.forget_requests:
            for memory_id in self.forget_matching(request):
                report.decisions.append(
                    WriteDecision(action="forgotten", reason="user_request", memory_id=memory_id)
                )
        for candidate in result.candidates:
            decision = self.write(candidate, provenance)
            if decision.action == "rejected" and self._on_reject is not None:
                self._on_reject(turn, decision.reason)
            report.decisions.append(decision)
        return report

    def write(self, candidate: MemoryCandidate, provenance: Provenance) -> WriteDecision:
        """Run one candidate through the filters and into the store."""
        category = self._privacy.category([candidate.text, candidate.value, candidate.key])
        if category is not None:
            return WriteDecision(action="rejected", reason=f"privacy:{category}")
        reason = durability_rejection(candidate, self._config)
        if reason is not None:
            return WriteDecision(action="rejected", reason=reason, candidate=candidate)
        for attempt in range(self._config.max_attempts):
            try:
                return self._resolve(candidate, provenance)
            except (VersionConflictError, DuplicateKeyError, NotFoundError) as conflict:
                # Another session wrote first. Decide again against what it wrote; a
                # short jittered pause keeps two busy writers from colliding in step.
                logger.debug("write conflict, retrying against the fresh record: %s", conflict)
                pause = min(self._config.backoff_cap_seconds, 0.001 * 2**attempt)
                time.sleep(random.uniform(0.0, pause))
        return WriteDecision(action="rejected", reason="conflict_retries_exhausted")

    def _resolve(self, candidate: MemoryCandidate, provenance: Provenance) -> WriteDecision:
        now = self._clock.now()
        target, text = self._target(candidate)
        if target is None:
            record = self._store.add(self._new_record(candidate, provenance))
            return WriteDecision(
                action="added", reason="new", memory_id=record.id, candidate=candidate
            )
        if not candidate.retracts and text is None:
            if same_statement(target, candidate):
                self._store.update(
                    restate(target, candidate, now, provenance, self._config.history_limit),
                    target.version,
                )
                return WriteDecision(
                    action="merged", reason="restated", memory_id=target.id, candidate=candidate
                )
            if target.key is None:
                return self._refine(target, candidate, provenance)
            if candidate.key is None and candidate.replaces_value is None:
                # A keyless restatement of a keyed fact adds nothing and must not
                # strip the key and value the record already has.
                self._store.update(
                    restate(target, candidate, now, provenance, self._config.history_limit),
                    target.version,
                )
                return WriteDecision(
                    action="merged", reason="restated", memory_id=target.id, candidate=candidate
                )
        updated, current = supersede(
            target, candidate, provenance, now, self._config.history_limit, text
        )
        if updated is target:
            return WriteDecision(
                action="merged", reason="already_recorded", memory_id=target.id, candidate=candidate
            )
        updated = updated.model_copy(update={"entities": extract_entities(updated.text)})
        self._store.update(updated, target.version)
        return WriteDecision(
            action="superseded" if current else "history",
            reason="corrected" if current else "older_than_current",
            memory_id=target.id,
            candidate=candidate,
        )

    def _refine(
        self, target: MemoryRecord, candidate: MemoryCandidate, provenance: Provenance
    ) -> WriteDecision:
        """A keyless near-duplicate is one statement said twice. The more specific
        wording wins; nothing is contradicted, so nothing goes to history."""
        refreshed = restate(
            target, candidate, self._clock.now(), provenance, self._config.history_limit
        )
        more_specific = set(content_terms(candidate.text)) > set(content_terms(target.text))
        if more_specific or candidate.key is not None:
            refreshed = refreshed.model_copy(
                update={
                    "text": candidate.text,
                    "key": candidate.key,
                    "value": candidate.value,
                    "entities": extract_entities(candidate.text),
                }
            )
        self._store.update(refreshed, target.version)
        reason = "refined" if refreshed.text != target.text else "restated"
        return WriteDecision(
            action="merged", reason=reason, memory_id=target.id, candidate=candidate
        )

    def _target(self, candidate: MemoryCandidate) -> tuple[MemoryRecord | None, str | None]:
        """The existing record this candidate is about, and replacement text if derived."""
        records = self._store.list_records()
        if candidate.replaces_value:
            old = candidate.replaces_value
            matches = [
                record
                for record in records
                if canonical_value(record.value) == canonical_value(old)
                or contains_phrase(record.text, old)
            ]
            if matches:
                # A record whose value is the replaced value is the fact being corrected;
                # one that merely mentions it is only a fallback. Other mentions are left
                # alone: rewriting memories the user did not address is the worse error.
                chosen = max(
                    matches,
                    key=lambda r: (
                        canonical_value(r.value) == canonical_value(old),
                        r.key is not None,
                        r.updated_at,
                        r.id,
                    ),
                )
                rewritten = None
                if candidate.value and contains_phrase(chosen.text, old):
                    rewritten = re.sub(
                        re.escape(old), lambda _: candidate.value or "", chosen.text, flags=re.I
                    )
                return chosen, rewritten
        if candidate.key is not None:
            keyed = self._store.find_by_key(candidate.key)
            if keyed is not None:
                return keyed, None
        if candidate.retracts:
            return self._retraction_target(candidate, records), None
        return self._duplicate(candidate, records), None

    def _retraction_target(
        self, candidate: MemoryCandidate, records: list[MemoryRecord]
    ) -> MemoryRecord | None:
        terms = set(content_terms(candidate.text)) - _RETRACTION_WORDS
        best: tuple[float, MemoryRecord] | None = None
        for record in records:
            if not terms:
                break
            coverage = len(terms & set(searchable_terms(record))) / len(terms)
            if coverage >= self._config.retract_threshold and (
                best is None or (coverage, record.id) > (best[0], best[1].id)
            ):
                best = (coverage, record)
        return None if best is None else best[1]

    def _duplicate(
        self, candidate: MemoryCandidate, records: list[MemoryRecord]
    ) -> MemoryRecord | None:
        terms = set(content_terms(candidate.text))
        for record in records:
            if record.type is not candidate.type:
                continue
            if candidate.key is not None and record.key is not None:
                continue
            existing = set(content_terms(record.text))
            if jaccard(terms, existing) >= self._config.dedup_threshold:
                return record
            if len(terms) >= 2 and terms <= existing:
                return record
            if record.key is None and len(existing) >= 2 and existing <= terms:
                return record
        return None

    def _new_record(self, candidate: MemoryCandidate, provenance: Provenance) -> MemoryRecord:
        now = self._clock.now()
        return MemoryRecord(
            id=self._new_id(),
            type=candidate.type,
            text=candidate.text,
            key=candidate.key,
            value=candidate.value,
            importance=candidate.importance,
            created_at=now,
            updated_at=now,
            provenance=provenance,
            entities=extract_entities(candidate.text),
        )

    def forget_matching(self, request: str) -> list[str]:
        """Delete every record the request clearly names. Thresholded: deletion is final."""
        terms = set(content_terms(request))
        if not terms:
            return []
        deleted: list[str] = []
        for record in self._store.list_records():
            coverage = len(terms & set(searchable_terms(record))) / len(terms)
            if coverage >= self._config.forget_threshold and self._store.delete(record.id):
                deleted.append(record.id)
        return deleted
