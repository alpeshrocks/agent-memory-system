"""Metrics over probes and write decisions, with a bootstrap over scenarios."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field

from agent_memory.evaluation.scenarios import Probe, Scenario
from agent_memory.models import WriteDecision
from agent_memory.textutil import contains_phrase, content_terms


class ProbeResult(BaseModel):
    probe_id: str
    kind: str
    tokens_injected: int
    supported: bool
    stale_leak: bool
    updated_correct: bool | None = None
    reader_answer: str = ""
    reader_correct: bool = False


class WriteScore(BaseModel):
    stored: int = 0
    stored_keep: int = 0
    keep_snippets: int = 0
    keep_snippets_covered: int = 0
    rejected: int = 0
    false_positives: list[str] = Field(default_factory=list)
    missed: list[str] = Field(default_factory=list)


class ScenarioResult(BaseModel):
    scenario_id: str
    split: str
    condition: str
    probes: list[ProbeResult]
    write: WriteScore | None = None
    memories: int = 0
    expired: int = 0
    summaries: int = 0


def grade_probe(probe: Probe, context: str, tokens: int, reader_answer: str) -> ProbeResult:
    supported = any(contains_phrase(context, gold) for gold in probe.gold)
    stale = any(contains_phrase(context, value) for value in probe.stale)
    answer_ok = any(contains_phrase(reader_answer, gold) for gold in probe.gold) and not any(
        contains_phrase(reader_answer, value) for value in probe.stale
    )
    return ProbeResult(
        probe_id=probe.id,
        kind=probe.kind,
        tokens_injected=tokens,
        supported=supported,
        stale_leak=stale,
        updated_correct=(supported and not stale) if probe.kind == "updated" else None,
        reader_answer=reader_answer,
        reader_correct=answer_ok,
    )


def _overlaps(quote: str, snippet: str, turn_text: str) -> bool:
    """True when the source sentence of a candidate covers a gold keep snippet."""
    quote_at, snippet_at = turn_text.find(quote), turn_text.find(snippet)
    if quote and quote_at >= 0 and snippet_at >= 0:
        start = max(quote_at, snippet_at)
        end = min(quote_at + len(quote), snippet_at + len(snippet))
        return end - start >= 0.5 * min(len(quote), len(snippet))
    return _shares_terms(quote, snippet)


def _shares_terms(left: str, right: str) -> bool:
    left_terms, right_terms = set(content_terms(left)), set(content_terms(right))
    if not left_terms or not right_terms:
        return False
    return len(left_terms & right_terms) >= 0.5 * min(len(left_terms), len(right_terms))


def matches_keep(decision: WriteDecision, snippet: str, turn_text: str) -> bool:
    """A stored entry earns a keep label only if it came from the labelled sentence
    and its text is about the labelled statement. The second test stops a memory
    that kept the wrong half of a sentence from being counted as worth keeping."""
    if decision.candidate is None:
        return False
    return _overlaps(decision.candidate.quote, snippet, turn_text) and _shares_terms(
        decision.candidate.text, snippet
    )


def score_writes(
    scenario: Scenario, decisions: dict[tuple[str, int], list[WriteDecision]]
) -> WriteScore:
    """Judge every write decision against the authored keep labels of its source turn."""
    score = WriteScore()
    for session in scenario.sessions:
        for index, turn in enumerate(session.turns):
            if turn.role != "user":
                continue
            made = decisions.get((session.id, index), [])
            accepted = [d for d in made if d.action in {"added", "merged", "superseded", "history"}]
            score.rejected += sum(1 for d in made if d.action == "rejected")
            for decision in accepted:
                keep = any(matches_keep(decision, snippet, turn.text) for snippet in turn.durable)
                score.stored += 1
                score.stored_keep += int(keep)
                if not keep and decision.candidate is not None:
                    score.false_positives.append(decision.candidate.text)
            for snippet in turn.durable:
                covered = any(matches_keep(d, snippet, turn.text) for d in accepted)
                score.keep_snippets += 1
                score.keep_snippets_covered += int(covered)
                if not covered:
                    score.missed.append(snippet)
    return score


@dataclass(frozen=True)
class Interval:
    mean: float
    ci_low: float
    ci_high: float
    n: int


Ratio = Callable[[ScenarioResult], tuple[float, float]]


def bootstrap_ratio(
    results: Sequence[ScenarioResult], ratio: Ratio, resamples: int = 2000, seed: int = 0
) -> Interval | None:
    """Cluster bootstrap of a pooled ratio: scenarios are resampled, not probes,
    because probes within one scenario share a conversation and are not independent."""
    pairs = [ratio(result) for result in results]
    pairs = [(numerator, denominator) for numerator, denominator in pairs if denominator > 0]
    if not pairs:
        return None
    total_num = sum(n for n, _ in pairs)
    total_den = sum(d for _, d in pairs)
    generator = random.Random(seed)
    estimates: list[float] = []
    for _ in range(resamples):
        sample = [pairs[generator.randrange(len(pairs))] for _ in pairs]
        denominator = sum(d for _, d in sample)
        estimates.append(sum(n for n, _ in sample) / denominator)
    estimates.sort()
    low = estimates[int(0.025 * (resamples - 1))]
    high = estimates[int(0.975 * (resamples - 1))]
    return Interval(mean=total_num / total_den, ci_low=low, ci_high=high, n=len(pairs))


def _rate(select: Callable[[ProbeResult], bool | None]) -> Ratio:
    def ratio(result: ScenarioResult) -> tuple[float, float]:
        values = [select(probe) for probe in result.probes]
        counted = [value for value in values if value is not None]
        return float(sum(counted)), float(len(counted))

    return ratio


def _write_precision(result: ScenarioResult) -> tuple[float, float]:
    return (0.0, 0.0) if result.write is None else (result.write.stored_keep, result.write.stored)


def _write_recall(result: ScenarioResult) -> tuple[float, float]:
    if result.write is None:
        return 0.0, 0.0
    return result.write.keep_snippets_covered, result.write.keep_snippets


def _support_for(kind: str) -> Ratio:
    return _rate(lambda p: p.supported if p.kind == kind else None)


METRICS: dict[str, Ratio] = {
    "answer_support": _rate(lambda p: p.supported),
    "answer_support_fact": _support_for("fact"),
    "answer_support_updated": _support_for("updated"),
    "answer_support_preference": _support_for("preference"),
    "answer_support_episodic": _support_for("episodic"),
    "updated_fact_accuracy": _rate(lambda p: p.updated_correct),
    "stale_leak": _rate(lambda p: p.stale_leak if p.kind == "updated" else None),
    "reader_accuracy": _rate(lambda p: p.reader_correct),
    "tokens_injected": lambda r: (
        float(sum(p.tokens_injected for p in r.probes)),
        float(len(r.probes)),
    ),
    "write_precision": _write_precision,
    "write_recall": _write_recall,
    # Per scenario: what the store holds when the probes are asked, and what the
    # forgetting sweep did on the way there.
    "memories_stored": lambda r: (float(r.memories), 1.0 if r.write is not None else 0.0),
    "memories_expired": lambda r: (float(r.expired), 1.0 if r.write is not None else 0.0),
    "summaries_written": lambda r: (float(r.summaries), 1.0 if r.write is not None else 0.0),
}


def summarise(
    results: Sequence[ScenarioResult], seed: int = 0
) -> dict[str, dict[str, float] | None]:
    summary: dict[str, dict[str, float] | None] = {}
    for name, ratio in METRICS.items():
        interval = bootstrap_ratio(results, ratio, seed=seed)
        summary[name] = (
            None
            if interval is None
            else {
                "mean": round(interval.mean, 4),
                "ci_low": round(interval.ci_low, 4),
                "ci_high": round(interval.ci_high, 4),
                "n": interval.n,
            }
        )
    return summary
