"""Clocks are injected everywhere so decay, recency and supersession are testable."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class ManualClock:
    """A clock that only moves when told to; the evaluation replays sessions with it."""

    def __init__(self, start: datetime) -> None:
        self._now = ensure_utc(start)

    def now(self) -> datetime:
        return self._now

    def set(self, moment: datetime) -> None:
        self._now = ensure_utc(moment)

    def advance(self, *, days: float = 0.0, seconds: float = 0.0) -> None:
        self._now += timedelta(days=days, seconds=seconds)


def ensure_utc(moment: datetime) -> datetime:
    """Hand-edited files often carry naive timestamps; they are read as UTC."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)
