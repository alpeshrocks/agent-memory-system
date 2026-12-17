"""The extractor proposes; the write policy disposes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from agent_memory.models import ExtractionResult, Turn


class Extractor(Protocol):
    name: str

    def extract(self, turn: Turn, known_keys: Sequence[str] = ()) -> ExtractionResult:
        """Propose candidates for one turn.

        `known_keys` lets an extractor reuse the key of an existing memory, which is
        what turns a correction into a supersession instead of a second record.
        """
        ...
