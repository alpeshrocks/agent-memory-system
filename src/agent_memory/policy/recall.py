"""Recall: rank by relevance, recency and importance, then fill a token budget."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from agent_memory.models import MemoryRecord, MemoryType, RecallResult, ScoredMemory
from agent_memory.stores.base import MemoryStore
from agent_memory.tokens import ApproxTokenCounter, TokenCounter

HEADER = "Known about the user:"


def default_half_lives() -> dict[MemoryType, float]:
    return {MemoryType.SEMANTIC: 180.0, MemoryType.PROCEDURAL: 365.0, MemoryType.EPISODIC: 30.0}


@dataclass(frozen=True)
class RecallConfig:
    """Weights sum to one. Relevance dominates; the other two order near-ties."""

    weight_relevance: float = 0.6
    weight_recency: float = 0.25
    weight_importance: float = 0.15
    candidate_limit: int = 20
    include_procedural: bool = True
    half_life_days: dict[MemoryType, float] = field(default_factory=default_half_lives)

    def __post_init__(self) -> None:
        total = self.weight_relevance + self.weight_recency + self.weight_importance
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError("recall weights must sum to 1")


def recency(record: MemoryRecord, now: datetime, half_life_days: float) -> float:
    age_days = max(0.0, (now - record.updated_at).total_seconds() / 86400.0)
    return float(0.5 ** (age_days / half_life_days))


def render_line(record: MemoryRecord) -> str:
    return f"- {record.text}"


class RecallPolicy:
    def __init__(
        self, config: RecallConfig | None = None, counter: TokenCounter | None = None
    ) -> None:
        self._config = config or RecallConfig()
        self._counter = counter or ApproxTokenCounter()

    @property
    def config(self) -> RecallConfig:
        return self._config

    def recall(
        self, store: MemoryStore, query: str, now: datetime, budget_tokens: int
    ) -> RecallResult:
        config = self._config
        hits = store.search(query, config.candidate_limit)
        relevance = self._normalise({hit.record.id: hit.score for hit in hits})
        candidates = {hit.record.id: hit.record for hit in hits}
        if config.include_procedural:
            # Standing instructions apply whatever the question is about, so they are
            # always candidates; with zero relevance they rank below real matches.
            for record in store.list_records(MemoryType.PROCEDURAL):
                candidates.setdefault(record.id, record)
        scored: list[ScoredMemory] = []
        for record in candidates.values():
            rel = relevance.get(record.id, 0.0)
            rec = recency(record, now, config.half_life_days[record.type])
            score = (
                config.weight_relevance * rel
                + config.weight_recency * rec
                + config.weight_importance * record.importance
            )
            scored.append(
                ScoredMemory(
                    record=record,
                    score=round(score, 9),
                    relevance=rel,
                    recency=rec,
                    importance=record.importance,
                    tokens=self._counter.count(render_line(record) + "\n"),
                )
            )
        scored.sort(
            key=lambda item: (
                -item.score,
                -item.importance,
                -item.record.updated_at.timestamp(),
                item.record.id,
            )
        )
        return self._fill(query, scored, budget_tokens)

    @staticmethod
    def _normalise(scores: dict[str, float]) -> dict[str, float]:
        """Min-max over the candidate set, so back ends with different score scales
        (query coverage, cosine similarity) feed the same weighted sum."""
        if not scores:
            return {}
        low, high = min(scores.values()), max(scores.values())
        if high - low < 1e-12:
            return dict.fromkeys(scores, 1.0)
        return {key: (value - low) / (high - low) for key, value in scores.items()}

    def _fill(self, query: str, scored: list[ScoredMemory], budget_tokens: int) -> RecallResult:
        header_tokens = self._counter.count(HEADER + "\n")
        used = header_tokens
        chosen: list[ScoredMemory] = []
        dropped = 0
        for item in scored:
            if used + item.tokens <= budget_tokens:
                chosen.append(item)
                used += item.tokens
            else:
                dropped += 1
        if not chosen:
            return RecallResult(query=query, considered=len(scored), dropped_for_budget=dropped)
        context = "\n".join([HEADER, *(render_line(item.record) for item in chosen)])
        return RecallResult(
            query=query,
            items=chosen,
            context=context,
            tokens=self._counter.count(context),
            considered=len(scored),
            dropped_for_budget=dropped,
        )
