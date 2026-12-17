"""Forgetting: decay, consolidation of old episodes, and hard deletion.

Strength is `importance * 0.5 ** (age / half_life)`, where age runs from the last
time the memory was stated or restated. Nothing a read does changes strength, so
recalling a memory never rewrites the store.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from agent_memory.models import ForgetReport, MemoryRecord, MemoryType, Provenance
from agent_memory.policy.recall import default_half_lives, recency
from agent_memory.policy.write import IdFactory
from agent_memory.stores.base import DuplicateKeyError, MemoryStore, VersionConflictError
from agent_memory.textutil import content_terms, extract_entities, jaccard

SUMMARY_PREFIX = "episodes."


class Summariser(Protocol):
    def summarise(self, episodes: Sequence[MemoryRecord]) -> str: ...


class RuleBasedSummariser:
    """Keep the most important distinct episodes verbatim, up to a character budget.

    Extractive on purpose: an offline summariser that paraphrased would invent
    detail. What it cannot keep, it counts, so the loss is visible in the summary.
    """

    def __init__(self, max_chars: int = 320) -> None:
        self._max_chars = max_chars

    def summarise(self, episodes: Sequence[MemoryRecord]) -> str:
        ordered = sorted(episodes, key=lambda e: (-e.importance, e.provenance.observed_at, e.id))
        kept: list[MemoryRecord] = []
        used = 0
        for episode in ordered:
            terms = content_terms(episode.text)
            if any(jaccard(terms, content_terms(other.text)) >= 0.7 for other in kept):
                continue
            if kept and used + len(episode.text) > self._max_chars:
                continue
            kept.append(episode)
            used += len(episode.text)
        kept.sort(key=lambda e: (e.provenance.observed_at, e.id))
        omitted = len(episodes) - len(kept)
        body = " ".join(episode.text for episode in kept)
        return body if omitted == 0 else f"{body} ({omitted} further episodes not kept.)"


@dataclass(frozen=True)
class ForgetConfig:
    half_life_days: dict[MemoryType, float] = field(default_factory=default_half_lives)
    expire_below: float = 0.05
    pin_importance: float = 0.9
    consolidate_after_days: float = 21.0
    min_group: int = 2


def strength(record: MemoryRecord, now: datetime, config: ForgetConfig) -> float:
    return record.importance * recency(record, now, config.half_life_days[record.type])


class ForgetPolicy:
    def __init__(
        self,
        store: MemoryStore,
        id_factory: IdFactory,
        config: ForgetConfig | None = None,
        summariser: Summariser | None = None,
    ) -> None:
        self._store = store
        self._new_id = id_factory
        self._config = config or ForgetConfig()
        self._summariser = summariser or RuleBasedSummariser()

    @property
    def config(self) -> ForgetConfig:
        return self._config

    def sweep(self, now: datetime) -> ForgetReport:
        """Consolidate first, so an episode is summarised before it can expire."""
        report = ForgetReport()
        report.consolidated = self._consolidate(now)
        for record in self._store.list_records():
            if record.importance >= self._config.pin_importance:
                continue
            if strength(record, now, self._config) < self._config.expire_below and (
                self._store.delete(record.id)
            ):
                report.expired.append(record.id)
        return report

    def _consolidate(self, now: datetime) -> dict[str, list[str]]:
        groups: dict[str, list[MemoryRecord]] = defaultdict(list)
        for record in self._store.list_records(MemoryType.EPISODIC):
            if record.key is not None and record.key.startswith(SUMMARY_PREFIX):
                continue
            age_days = (now - record.provenance.observed_at).total_seconds() / 86400.0
            if age_days >= self._config.consolidate_after_days:
                groups[record.provenance.observed_at.strftime("%Y-%m")].append(record)
        consolidated: dict[str, list[str]] = {}
        for month in sorted(groups):
            episodes = groups[month]
            key = f"{SUMMARY_PREFIX}{month}"
            existing = self._store.find_by_key(key)
            if existing is None and len(episodes) < self._config.min_group:
                continue
            summary_id = self._write_summary(key, month, episodes, existing, now)
            if summary_id is None:
                continue
            for episode in episodes:
                self._store.delete(episode.id)
            consolidated[summary_id] = [episode.id for episode in episodes]
        return consolidated

    def _write_summary(
        self,
        key: str,
        month: str,
        episodes: list[MemoryRecord],
        existing: MemoryRecord | None,
        now: datetime,
    ) -> str | None:
        sources: list[MemoryRecord] = list(episodes)
        if existing is not None:
            sources.append(existing.model_copy(update={"text": existing.value or existing.text}))
        body = self._summariser.summarise(sources)
        text = f"Summary of {month}: {body}"
        importance = min(1.0, max(e.importance for e in sources) + 0.1)
        latest = max(episodes, key=lambda e: e.provenance.order_key())
        try:
            if existing is None:
                record = MemoryRecord(
                    id=self._new_id(),
                    type=MemoryType.EPISODIC,
                    key=key,
                    value=body,
                    text=text,
                    importance=importance,
                    created_at=now,
                    updated_at=now,
                    provenance=Provenance(
                        session_id=latest.provenance.session_id,
                        turn_index=latest.provenance.turn_index,
                        extractor="consolidation",
                        observed_at=latest.provenance.observed_at,
                    ),
                    supersedes=[e.id for e in episodes],
                    entities=extract_entities(body),
                )
                return self._store.add(record).id
            updated = existing.model_copy(
                update={
                    "value": body,
                    "text": text,
                    "importance": max(existing.importance, importance),
                    "updated_at": now,
                    "version": existing.version + 1,
                    "supersedes": [*existing.supersedes, *(e.id for e in episodes)],
                    "entities": extract_entities(body),
                }
            )
            return self._store.update(updated, existing.version).id
        except (DuplicateKeyError, VersionConflictError):
            # Another process consolidated the same month; its summary stands and
            # the episodes stay for the next sweep to fold in.
            return None
