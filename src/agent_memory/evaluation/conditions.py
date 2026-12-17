"""The five conditions under comparison, run over one scenario at a time."""

from __future__ import annotations

import itertools
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_memory.clock import ManualClock
from agent_memory.embedding import Embedder
from agent_memory.evaluation.metrics import ProbeResult, ScenarioResult, grade_probe, score_writes
from agent_memory.evaluation.reader import ExtractiveReader
from agent_memory.evaluation.scenarios import Conversation, Scenario
from agent_memory.extract.base import Extractor
from agent_memory.extract.rule_common import as_sentence, third_person
from agent_memory.factory import open_store
from agent_memory.memory import MemorySystem
from agent_memory.models import (
    ExtractionResult,
    ForgetReport,
    MemoryCandidate,
    MemoryType,
    Turn,
    WriteDecision,
)
from agent_memory.tokens import ApproxTokenCounter

BASELINES = ("none", "full_history")
MEMORY_CONDITIONS = ("file", "vector", "graph")
CONDITIONS = BASELINES + MEMORY_CONDITIONS


class GoldSnippetExtractor:
    """An oracle for the write step: it proposes exactly the authored keep snippets.

    It has perfect write recall by construction and no notion of a key, so it
    isolates two things the rule-based extractor confounds: how well each back end
    retrieves when nothing was missed, and what supersession is worth.
    """

    name = "gold_snippets"

    def __init__(self, scenario: Scenario) -> None:
        self._durable = {
            (session.id, index): turn.durable
            for session in scenario.sessions
            for index, turn in enumerate(session.turns)
        }

    def extract(self, turn: Turn, known_keys: Sequence[str] = ()) -> ExtractionResult:
        result = ExtractionResult()
        for snippet in self._durable.get((turn.session_id, turn.index), []):
            text = as_sentence(third_person(snippet))
            result.candidates.append(
                MemoryCandidate(type=MemoryType.SEMANTIC, text=text, importance=0.6, quote=snippet)
            )
        return result


@dataclass(frozen=True)
class EvalConfig:
    budget_tokens: int = 64
    sweep: bool = True
    probe_delay_days: int = 1


@dataclass(frozen=True)
class Answer:
    """What one condition offers for one question: the context and the reader's pick."""

    context: str
    tokens: int
    text: str


@dataclass(frozen=True)
class Replayed:
    answers: list[Answer]
    decisions: dict[tuple[str, int], list[WriteDecision]]
    memories: int = 0
    expired: int = 0
    summaries: int = 0


def render_history(conversation: Conversation) -> str:
    """Every turn of every session, oldest first: the full-history baseline."""
    lines = [
        f"- [{session.date.isoformat()} {turn.role}] {turn.text}"
        for session in conversation.sessions
        for turn in session.turns
    ]
    return "\n".join(lines)


def replay(
    conversation: Conversation,
    system: MemorySystem,
    clock: ManualClock,
    sweep: bool,
    probe_delay_days: int = 1,
) -> tuple[dict[tuple[str, int], list[WriteDecision]], ForgetReport]:
    """Feed every session through the write policy, sweeping between sessions.

    Returns the write decisions per turn and everything the sweeps forgot.
    """
    decisions: dict[tuple[str, int], list[WriteDecision]] = {}
    forgotten = ForgetReport()

    def sweep_now() -> None:
        if sweep:
            report = system.sweep()
            forgotten.expired.extend(report.expired)
            forgotten.consolidated.update(report.consolidated)

    for session in conversation.sessions:
        turns = conversation.turns(session)
        clock.set(turns[0].timestamp)
        sweep_now()
        for turn in turns:
            clock.set(turn.timestamp)
            decisions[(session.id, turn.index)] = system.observe(turn).decisions
    clock.set(conversation.asked_at(probe_delay_days))
    sweep_now()
    return decisions, forgotten


def answer_questions(
    conversation: Conversation,
    questions: Sequence[str],
    condition: str,
    config: EvalConfig | None = None,
    embedder: Embedder | str = "hash",
    extractor: Extractor | None = None,
    workdir: Path | None = None,
) -> Replayed:
    """Replay the sessions under one condition, then answer each question.

    This is the only code path that produces contexts: the built-in runner and
    the evaluation-harness adapter both call it, so they cannot drift apart.
    """
    config = config or EvalConfig()
    reader = ExtractiveReader()
    if condition in BASELINES:
        context = render_history(conversation) if condition == "full_history" else ""
        tokens = ApproxTokenCounter().count(context)
        # Ties go to the most recent turn: the charitable reading of a model that
        # is handed a whole transcript.
        answers = [
            Answer(context, tokens, reader.answer(question, context, prefer_last=True).text)
            for question in questions
        ]
        return Replayed(answers, {})
    if condition not in MEMORY_CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {', '.join(CONDITIONS)}")
    with tempfile.TemporaryDirectory(dir=workdir) as temporary:
        clock = ManualClock(conversation.turns(conversation.sessions[0])[0].timestamp)
        counter = itertools.count(1)
        system = MemorySystem(
            open_store(condition, Path(temporary), embedder),
            extractor=extractor,
            clock=clock,
            id_factory=lambda: f"mem_{next(counter):04d}",
        )
        try:
            decisions, forgotten = replay(
                conversation, system, clock, config.sweep, config.probe_delay_days
            )
            answers = []
            for question in questions:
                recalled = system.recall(question, config.budget_tokens)
                picked = reader.answer(question, recalled.context)
                answers.append(Answer(recalled.context, recalled.tokens, picked.text))
            memories = len(system.store.list_records())
        finally:
            system.close()
    return Replayed(
        answers, decisions, memories, len(forgotten.expired), len(forgotten.consolidated)
    )


def run_scenario(
    scenario: Scenario,
    condition: str,
    config: EvalConfig | None = None,
    embedder: Embedder | str = "hash",
    extractor: Extractor | None = None,
    workdir: Path | None = None,
) -> ScenarioResult:
    replayed = answer_questions(
        scenario,
        [probe.question for probe in scenario.probes],
        condition,
        config,
        embedder,
        extractor,
        workdir,
    )
    probes: list[ProbeResult] = [
        grade_probe(probe, answer.context, answer.tokens, answer.text)
        for probe, answer in zip(scenario.probes, replayed.answers, strict=True)
    ]
    return ScenarioResult(
        scenario_id=scenario.id,
        split=scenario.split,
        condition=condition,
        probes=probes,
        write=None if condition in BASELINES else score_writes(scenario, replayed.decisions),
        memories=replayed.memories,
        expired=replayed.expired,
        summaries=replayed.summaries,
    )
