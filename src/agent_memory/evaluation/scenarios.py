"""Authored multi-session scenarios with gold labels.

A scenario carries three kinds of gold: `durable` snippets on user turns (the
keep labels for candidate memories), `gold` answers for probe questions, and
`stale` values that must not be offered once a fact has been corrected.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_memory.models import Turn
from agent_memory.textutil import contains_phrase

ProbeKind = Literal["fact", "updated", "preference", "episodic"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScenarioTurn(_Model):
    user: str | None = None
    assistant: str | None = None
    durable: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_speaker(self) -> ScenarioTurn:
        if (self.user is None) == (self.assistant is None):
            raise ValueError("a turn has exactly one of 'user' or 'assistant'")
        for snippet in self.durable:
            if self.user is None or snippet not in self.user:
                raise ValueError(f"durable snippet is not a substring of its turn: {snippet!r}")
        return self

    @property
    def role(self) -> Literal["user", "assistant"]:
        return "user" if self.user is not None else "assistant"

    @property
    def text(self) -> str:
        return self.user if self.user is not None else (self.assistant or "")


class Session(_Model):
    id: str
    date: date
    turns: list[ScenarioTurn]


class Probe(_Model):
    id: str
    kind: ProbeKind
    question: str
    gold: list[str] = Field(min_length=1)
    stale: list[str] = Field(default_factory=list)


class Conversation(_Model):
    """Sessions without any gold label: what a system under test is allowed to see."""

    id: str
    sessions: list[Session] = Field(min_length=2)
    probe_date: date | None = None

    def asked_at(self, delay_days: int = 1) -> datetime:
        """When the probes are asked: `delay_days` after the last session."""
        day = self.probe_date or (self.sessions[-1].date + timedelta(days=delay_days))
        return datetime.combine(day, time(9, 0), tzinfo=UTC)

    def turns(self, session: Session) -> list[Turn]:
        """Turns are one minute apart from 09:00 so that order is unambiguous."""
        start = datetime.combine(session.date, time(9, 0), tzinfo=UTC)
        return [
            Turn(
                session_id=session.id,
                index=index,
                role=turn.role,
                text=turn.text,
                timestamp=start + timedelta(minutes=index),
            )
            for index, turn in enumerate(session.turns)
        ]


class Scenario(Conversation):
    split: Literal["dev", "heldout"]
    persona: str
    probes: list[Probe] = Field(min_length=1)

    def unlabelled(self) -> Conversation:
        """The same sessions with the keep labels removed."""
        return Conversation(
            id=self.id,
            probe_date=self.probe_date,
            sessions=[
                Session(
                    id=session.id,
                    date=session.date,
                    turns=[
                        ScenarioTurn(user=turn.user, assistant=turn.assistant)
                        for turn in session.turns
                    ],
                )
                for session in self.sessions
            ],
        )

    @model_validator(mode="after")
    def _gold_is_grounded(self) -> Scenario:
        """Every gold and stale value must have been said by the user, so the
        full-history condition is always able to support the answer."""
        said = " \n ".join(t.text for s in self.sessions for t in s.turns if t.role == "user")
        for probe in self.probes:
            for value in [*probe.gold, *probe.stale]:
                if not contains_phrase(said, value):
                    raise ValueError(
                        f"{self.id}/{probe.id}: {value!r} never appears in a user turn"
                    )
            if probe.kind == "updated" and not probe.stale:
                raise ValueError(f"{self.id}/{probe.id}: an updated probe needs a stale value")
        return self


def load_scenario(path: Path) -> Scenario:
    return Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_scenarios(directory: Path) -> list[Scenario]:
    scenarios = [load_scenario(path) for path in sorted(directory.glob("*.yaml"))]
    identifiers = [scenario.id for scenario in scenarios]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("scenario ids must be unique")
    return scenarios


def default_scenario_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "scenarios"
