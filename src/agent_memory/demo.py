"""Demo: a preference stated in one session changes behaviour in a later one.

The agent is scripted. It answers one kind of question (road distance between two
cities, from a fixed table) and nothing else, so that the only thing that can
change its answer is what the memory system recalls.
"""

from __future__ import annotations

import itertools
import re
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from agent_memory.audit import AuditLog
from agent_memory.clock import ManualClock
from agent_memory.factory import open_store
from agent_memory.memory import MemorySystem
from agent_memory.models import Turn
from agent_memory.textutil import contains_phrase

Emit = Callable[[str], None]

ROAD_KM = {frozenset({"Lisbon", "Porto"}): 313, frozenset({"Lisbon", "Faro"}): 278}
_DISTANCE = re.compile(r"how far is it from (\w+) to (\w+)", re.IGNORECASE)
KM_PER_MILE = 1.609344
BUDGET = 64


class ScriptedAgent:
    """Defaults to miles and a chatty style unless recalled memory says otherwise."""

    def __init__(self, memory: MemorySystem | None) -> None:
        self._memory = memory

    def context_for(self, message: str) -> str:
        return "" if self._memory is None else self._memory.recall(message, BUDGET).context

    def respond(self, message: str) -> str:
        match = _DISTANCE.search(message)
        if match is None:
            return "Noted."
        origin, destination = match.group(1).title(), match.group(2).title()
        kilometres = ROAD_KM.get(frozenset({origin, destination}))
        if kilometres is None:
            return f"I do not have a distance for {origin} to {destination}."
        context = self.context_for(message)
        use_kilometres = contains_phrase(context, "kilometres") and not contains_phrase(
            context, "miles"
        )
        brief = contains_phrase(context, "one sentence")
        amount = (
            f"{kilometres} kilometres"
            if use_kilometres
            else f"{kilometres / KM_PER_MILE:.0f} miles"
        )
        answer = f"{origin} to {destination} is about {amount} by road."
        if brief:
            return answer
        return (
            f"{answer} That is the usual motorway route. Let me know if you want the rail option."
        )


def _session(
    emit: Emit, system: MemorySystem, clock: ManualClock, session_id: str, messages: list[str]
) -> None:
    agent = ScriptedAgent(system)
    baseline = ScriptedAgent(None)
    for index, message in enumerate(messages):
        emit(f"user> {message}")
        is_question = _DISTANCE.search(message) is not None
        if is_question:
            recalled = system.recall(message, BUDGET)
            emit(f"  [recall] {len(recalled.items)} memories, {recalled.tokens} approximate tokens")
            for item in recalled.items:
                emit(f"           - {item.record.text}")
        emit(f"agent (with memory)> {agent.respond(message)}")
        if is_question:
            emit(f"agent (no memory)>   {baseline.respond(message)}")
        report = system.observe(
            Turn(
                session_id=session_id, index=index, role="user", text=message, timestamp=clock.now()
            )
        )
        for decision in report.decisions:
            text = decision.candidate.text if decision.candidate else ""
            emit(f"  [write] {decision.action} ({decision.reason}): {text}")
        clock.advance(seconds=60)


def run_demo(emit: Emit, root: Path | None = None) -> dict[str, str]:
    """Run three sessions against one store on disk. Returns the three answers."""
    with tempfile.TemporaryDirectory() as temporary:
        base = root or Path(temporary)
        clock = ManualClock(datetime(2026, 3, 2, 9, 0, tzinfo=UTC))
        counter = itertools.count(1)

        def open_system() -> MemorySystem:
            return MemorySystem(
                open_store("file", base),
                clock=clock,
                audit=AuditLog(base / "audit.jsonl", clock),
                id_factory=lambda: f"mem_{next(counter):04d}",
            )

        question = "How far is it from Lisbon to Porto?"
        emit("Scripted agent, file back end, rule-based extractor. No language model is used.")
        emit("")
        emit("== Session 1, 2026-03-02 ==")
        system = open_system()
        _session(
            emit,
            system,
            clock,
            "session-1",
            [
                "I live in Lisbon. Please always give distances in kilometres, "
                "and keep your answers to one sentence.",
            ],
        )
        system.close()

        emit("")
        emit("== Session 2, 2026-03-20: the store is reopened from disk ==")
        clock.set(datetime(2026, 3, 20, 9, 0, tzinfo=UTC))
        system = open_system()
        with_memory = ScriptedAgent(system).respond(question)
        without_memory = ScriptedAgent(None).respond(question)
        _session(emit, system, clock, "session-2", [question])
        system.close()

        emit("")
        emit("== Session 3, 2026-04-10: the preference is corrected ==")
        clock.set(datetime(2026, 4, 10, 9, 0, tzinfo=UTC))
        system = open_system()
        _session(
            emit,
            system,
            clock,
            "session-3",
            ["Actually, from now on give me distances in miles.", question],
        )
        after_correction = ScriptedAgent(system).respond(question)

        emit("")
        emit("== The corrected memory as stored on disk ==")
        record = system.store.find_by_key("user.pref.distance")
        if record is not None:
            path = next((base / "memories" / "procedural").glob(f"*--{record.id}.md"))
            emit(path.read_text(encoding="utf-8").rstrip())
        audit = system.audit
        if audit is not None:
            check = audit.verify()
            emit("")
            emit(f"== Audit log: {check.entries} entries, hash chain valid: {check.ok} ==")
        system.close()
    return {
        "with_memory": with_memory,
        "without_memory": without_memory,
        "after_correction": after_correction,
    }
