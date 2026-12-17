"""Token accounting for the recall budget.

No model tokenizer is available offline, so the budget uses the common
four-characters-per-token heuristic. Every figure produced with it is reported
as approximate tokens. A real tokenizer can be injected through the protocol.
"""

from __future__ import annotations

import math
from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class ApproxTokenCounter:
    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self._chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return math.ceil(len(text) / self._chars_per_token)
