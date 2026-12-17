"""Loader and runner for the LongMemEval benchmark file format.

LongMemEval (Wu et al., ICLR 2025) is a list of items, each with a question, a
gold answer and a "haystack" of dated chat sessions. This module reads that
format and replays each haystack through the memory system. The dataset is not
bundled or downloaded here; the tests use a synthetic fixture in the same shape.

Two metrics need no judge model and are reported: evidence-session recall (did
recall surface a memory written from a session that holds the answer) and a
containment proxy for answer support. The benchmark's own answer accuracy needs
a language model as reader and judge and is not computed here.
"""

from __future__ import annotations

import itertools
import json
import re
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_memory.clock import ManualClock
from agent_memory.embedding import Embedder
from agent_memory.factory import open_store
from agent_memory.memory import MemorySystem
from agent_memory.models import Turn
from agent_memory.textutil import contains_phrase
from agent_memory.tokens import ApproxTokenCounter

_DATE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\D+(\d{1,2}):(\d{2}))?")


class HaystackTurn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["user", "assistant"]
    content: str
    has_answer: bool = False


class LongMemEvalItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    haystack_session_ids: list[str]
    haystack_dates: list[str]
    haystack_sessions: list[list[HaystackTurn]]
    answer_session_ids: list[str] = Field(default_factory=list)

    @field_validator("answer", mode="before")
    @classmethod
    def _answer_as_text(cls, value: Any) -> str:
        return str(value)

    @property
    def is_abstention(self) -> bool:
        return self.question_id.endswith("_abs")


def parse_date(text: str) -> datetime:
    """Dates look like `2023/05/20 (Sat) 02:21`; the weekday is ignored."""
    match = _DATE.search(text)
    if match is None:
        raise ValueError(f"unrecognised LongMemEval date: {text!r}")
    year, month, day = (int(match.group(i)) for i in (1, 2, 3))
    hour = int(match.group(4) or 0)
    minute = int(match.group(5) or 0)
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def load_longmemeval(path: Path) -> list[LongMemEvalItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("a LongMemEval file is a JSON list of items")
    items = [LongMemEvalItem.model_validate(entry) for entry in payload]
    for item in items:
        sizes = {
            len(item.haystack_session_ids),
            len(item.haystack_dates),
            len(item.haystack_sessions),
        }
        if len(sizes) != 1:
            raise ValueError(f"{item.question_id}: haystack lists differ in length")
    return items


class ItemResult(BaseModel):
    question_id: str
    question_type: str
    abstention: bool
    tokens_injected: int
    memories: int
    answer_contained: bool
    evidence_session_recalled: bool | None


def _history(item: LongMemEvalItem) -> str:
    lines = [
        f"- [{date} {turn.role}] {turn.content}"
        for date, session in zip(item.haystack_dates, item.haystack_sessions, strict=True)
        for turn in session
    ]
    return "\n".join(lines)


def run_item(
    item: LongMemEvalItem,
    condition: str,
    embedder: Embedder | str = "hash",
    budget_tokens: int = 256,
) -> ItemResult:
    if condition in {"none", "full_history"}:
        context = _history(item) if condition == "full_history" else ""
        return ItemResult(
            question_id=item.question_id,
            question_type=item.question_type,
            abstention=item.is_abstention,
            tokens_injected=ApproxTokenCounter().count(context),
            memories=0,
            answer_contained=contains_phrase(context, item.answer),
            evidence_session_recalled=None,
        )
    order = sorted(
        range(len(item.haystack_sessions)), key=lambda i: parse_date(item.haystack_dates[i])
    )
    with tempfile.TemporaryDirectory() as temporary:
        clock = ManualClock(
            parse_date(item.haystack_dates[order[0]]) if order else parse_date(item.question_date)
        )
        counter = itertools.count(1)
        system = MemorySystem(
            open_store(condition, Path(temporary), embedder),
            clock=clock,
            id_factory=lambda: f"mem_{next(counter):05d}",
        )
        try:
            for position in order:
                start = parse_date(item.haystack_dates[position])
                clock.set(start)
                system.sweep()
                for index, turn in enumerate(item.haystack_sessions[position]):
                    moment = start + timedelta(seconds=index)
                    clock.set(moment)
                    system.observe(
                        Turn(
                            session_id=item.haystack_session_ids[position],
                            index=index,
                            role=turn.role,
                            text=turn.content,
                            timestamp=moment,
                        )
                    )
            clock.set(max(parse_date(item.question_date), clock.now()))
            system.sweep()
            recalled = system.recall(item.question, budget_tokens)
            sessions = {scored.record.provenance.session_id for scored in recalled.items}
            evidence = set(item.answer_session_ids)
            return ItemResult(
                question_id=item.question_id,
                question_type=item.question_type,
                abstention=item.is_abstention,
                tokens_injected=recalled.tokens,
                memories=len(system.store.list_records()),
                answer_contained=contains_phrase(recalled.context, item.answer),
                evidence_session_recalled=bool(sessions & evidence) if evidence else None,
            )
        finally:
            system.close()


def summarise_items(results: Sequence[ItemResult]) -> dict[str, Any]:
    answerable = [r for r in results if not r.abstention]
    with_evidence = [r for r in answerable if r.evidence_session_recalled is not None]

    def rate(values: list[bool]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    by_type: dict[str, dict[str, Any]] = {}
    for kind in sorted({r.question_type for r in answerable}):
        subset = [r for r in answerable if r.question_type == kind]
        by_type[kind] = {
            "n": len(subset),
            "answer_contained": rate([r.answer_contained for r in subset]),
        }
    return {
        "items": len(results),
        "abstention_items_excluded": len(results) - len(answerable),
        "answer_contained": rate([r.answer_contained for r in answerable]),
        "evidence_session_recall": rate([bool(r.evidence_session_recalled) for r in with_evidence]),
        "tokens_injected_mean": (
            round(sum(r.tokens_injected for r in results) / len(results), 2) if results else None
        ),
        "by_question_type": by_type,
    }


def run_longmemeval(
    path: Path,
    condition: str,
    embedder: Embedder | str = "hash",
    budget_tokens: int = 256,
    limit: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    items = load_longmemeval(path)
    if limit is not None:
        items = items[:limit]
    results = [run_item(item, condition, embedder, budget_tokens) for item in items]
    summary = {
        "benchmark": "LongMemEval",
        "file": path.name,
        "condition": condition,
        "budget_tokens": budget_tokens,
        "extractor": "rules",
        "note": "answer_contained is a substring proxy, not the benchmark's judged accuracy",
        **summarise_items(results),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{condition}.json").write_text(
            json.dumps(
                {"summary": summary, "items": [r.model_dump() for r in results]},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    return summary
