"""Markdown with YAML front matter, written for people and read tolerantly.

The file is the user's to edit. Anything a hand edit can plausibly break is
repaired with a default; only a file with no usable body is refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agent_memory.clock import ensure_utc
from agent_memory.models import HistoryEntry, MemoryRecord, MemoryType, Provenance

_DELIMITER = "---"
_KNOWN = {
    "id",
    "type",
    "key",
    "value",
    "importance",
    "created_at",
    "updated_at",
    "version",
    "source",
    "entities",
    "supersedes",
    "confirmed",
    "history",
}


class FrontMatterError(ValueError):
    """The file cannot be read as a memory; the message is shown by `agentmem doctor`."""


@dataclass(frozen=True)
class ParsedFile:
    record: MemoryRecord
    notes: tuple[str, ...]


def split_front_matter(raw: str) -> tuple[dict[str, Any], str, list[str]]:
    notes: list[str] = []
    text = raw.lstrip("﻿")
    lines = text.splitlines()
    if not lines or lines[0].strip() != _DELIMITER:
        return {}, text.strip(), ["no front matter; defaults used"]
    for position in range(1, len(lines)):
        if lines[position].strip() == _DELIMITER:
            header = "\n".join(lines[1:position])
            body = "\n".join(lines[position + 1 :]).strip()
            try:
                loaded = yaml.safe_load(header) if header.strip() else {}
            except yaml.YAMLError as error:
                raise FrontMatterError(f"front matter is not valid YAML: {error}") from error
            if loaded is None:
                loaded = {}
            if not isinstance(loaded, dict):
                raise FrontMatterError("front matter must be a mapping")
            return {str(k): v for k, v in loaded.items()}, body, notes
    raise FrontMatterError("front matter is not closed with '---'")


def _as_datetime(value: Any, fallback: datetime, notes: list[str], label: str) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    if isinstance(value, str):
        try:
            return ensure_utc(datetime.fromisoformat(value.strip()))
        except ValueError:
            notes.append(f"{label} is not a timestamp; file time used")
            return fallback
    if value is not None:
        notes.append(f"{label} is not a timestamp; file time used")
    return fallback


def _as_float(value: Any, default: float, notes: list[str]) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        if value is not None:
            notes.append("importance is not a number; default used")
        return default
    if math.isnan(number):
        notes.append("importance is not a number; default used")
        return default
    if not 0.0 <= number <= 1.0:
        notes.append("importance outside 0..1; clamped")
        return min(1.0, max(0.0, number))
    return number


def _as_int(value: Any, default: int) -> int:
    try:
        return max(default, int(value))
    except (TypeError, ValueError):
        return default


def _as_text_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _provenance(value: Any, fallback_time: datetime, notes: list[str]) -> Provenance:
    source = value if isinstance(value, dict) else {}
    return Provenance(
        session_id=str(source.get("session", "manual")),
        turn_index=_as_int(source.get("turn"), 0),
        extractor=str(source.get("extractor", "manual")),
        observed_at=_as_datetime(source.get("observed_at"), fallback_time, notes, "observed_at"),
    )


def _history(value: Any, fallback_time: datetime, notes: list[str]) -> list[HistoryEntry]:
    entries: list[HistoryEntry] = []
    if not isinstance(value, list):
        return entries
    for item in value:
        if not isinstance(item, dict) or not str(item.get("text", "")).strip():
            notes.append("a history entry without text was ignored")
            continue
        valid_from = _as_datetime(item.get("valid_from"), fallback_time, notes, "valid_from")
        entries.append(
            HistoryEntry(
                value=None if item.get("value") is None else str(item["value"]),
                text=str(item["text"]).strip(),
                version=_as_int(item.get("version"), 1),
                valid_from=valid_from,
                valid_to=_as_datetime(item.get("valid_to"), fallback_time, notes, "valid_to"),
                provenance=_provenance(item.get("source"), valid_from, notes),
            )
        )
    return entries


def parse_memory_file(
    path: Path, raw: str, file_time: datetime, default_type: MemoryType
) -> ParsedFile:
    meta, body, notes = split_front_matter(raw)
    if not body:
        raise FrontMatterError("the file has no body text")
    try:
        memory_type = MemoryType(str(meta.get("type", default_type.value)).strip().lower())
    except ValueError:
        notes.append("unknown type; the directory decides")
        memory_type = default_type
    identifier = str(meta.get("id") or "").strip() or path.stem.rsplit("--", 1)[-1]
    if "id" not in meta:
        notes.append("no id; derived from the file name")
    created = _as_datetime(meta.get("created_at"), file_time, notes, "created_at")
    updated = _as_datetime(meta.get("updated_at"), max(created, file_time), notes, "updated_at")
    raw_value = meta.get("value")
    try:
        record = MemoryRecord(
            id=identifier,
            type=memory_type,
            text=" ".join(body.split()),
            key=None if meta.get("key") is None else str(meta["key"]),
            value=None if raw_value is None else str(raw_value),
            importance=_as_float(meta.get("importance"), 0.5, notes),
            created_at=created,
            updated_at=updated,
            provenance=_provenance(meta.get("source"), created, notes),
            confirmed=(
                _provenance(meta["confirmed"], updated, notes)
                if isinstance(meta.get("confirmed"), dict)
                else None
            ),
            version=_as_int(meta.get("version"), 1),
            history=_history(meta.get("history"), created, notes),
            supersedes=_as_text_list(meta.get("supersedes")),
            entities=_as_text_list(meta.get("entities")),
            extra={k: v for k, v in meta.items() if k not in _KNOWN},
        )
    except ValidationError as error:
        raise FrontMatterError(f"record is invalid: {error.errors()[0]['msg']}") from error
    return ParsedFile(record=record, notes=tuple(notes))


def _source(provenance: Provenance) -> dict[str, Any]:
    return {
        "session": provenance.session_id,
        "turn": provenance.turn_index,
        "extractor": provenance.extractor,
        "observed_at": provenance.observed_at.isoformat(),
    }


def render_memory_file(record: MemoryRecord) -> str:
    meta: dict[str, Any] = {
        "id": record.id,
        "type": record.type.value,
        "key": record.key,
        "value": record.value,
        "importance": round(record.importance, 4),
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
        "version": record.version,
        "source": _source(record.provenance),
    }
    if record.entities:
        meta["entities"] = list(record.entities)
    if record.confirmed is not None:
        meta["confirmed"] = _source(record.confirmed)
    if record.supersedes:
        meta["supersedes"] = list(record.supersedes)
    if record.history:
        meta["history"] = [
            {
                "value": entry.value,
                "text": entry.text,
                "version": entry.version,
                "valid_from": entry.valid_from.isoformat(),
                "valid_to": entry.valid_to.isoformat(),
                "source": _source(entry.provenance),
            }
            for entry in record.history
        ]
    meta.update(record.extra)
    header = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000).strip()
    return f"{_DELIMITER}\n{header}\n{_DELIMITER}\n\n{record.text}\n"
