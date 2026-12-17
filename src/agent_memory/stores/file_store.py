"""File back end: one Markdown file per memory, grouped in a directory per type.

The directory is the source of truth and is re-read on every operation, so an
edit made in a text editor is visible to the next recall without a reload step.
"""

from __future__ import annotations

import fcntl
import logging
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agent_memory.models import MemoryRecord, MemoryType
from agent_memory.stores.base import (
    DuplicateKeyError,
    NotFoundError,
    SearchHit,
    VersionConflictError,
    sort_hits,
    sort_records,
)
from agent_memory.stores.frontmatter import FrontMatterError, parse_memory_file, render_memory_file
from agent_memory.textutil import LexicalIndex, content_terms, slugify

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileProblem:
    path: Path
    message: str


@dataclass(frozen=True)
class _Loaded:
    record: MemoryRecord
    path: Path


def searchable_terms(record: MemoryRecord) -> list[str]:
    """Body, key words, value and entities; shared with the graph back end."""
    key_words = (record.key or "").replace(".", " ").replace("_", " ")
    return content_terms(" ".join([record.text, key_words, record.value or "", *record.entities]))


class FileStore:
    name = "file"

    def __init__(self, root: Path) -> None:
        self._root = root
        for memory_type in MemoryType:
            (root / memory_type.value).mkdir(parents=True, exist_ok=True)
        self._lock_path = root / ".lock"
        self._cache: dict[Path, tuple[int, int, _Loaded | FileProblem, tuple[str, ...]]] = {}
        self._problems: list[FileProblem] = []

    @property
    def root(self) -> Path:
        return self._root

    @contextmanager
    def _locked(self, mode: int = fcntl.LOCK_EX) -> Iterator[None]:
        """One writer at a time across processes.

        Readers take the lock shared. They do not need it for consistency (writes
        are atomic renames), but a reader that waits for the writer in progress
        sees that write, so an optimistic retry does not lose the same race again.
        """
        with open(self._lock_path, "a+") as handle:
            fcntl.flock(handle.fileno(), mode)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _snapshot(self) -> list[_Loaded]:
        with self._locked(fcntl.LOCK_SH):
            return self._scan()

    def _scan(self) -> list[_Loaded]:
        problems: list[FileProblem] = []
        loaded: list[_Loaded] = []
        seen_ids: dict[str, Path] = {}
        live: set[Path] = set()
        for memory_type in MemoryType:
            for path in sorted((self._root / memory_type.value).glob("*.md")):
                if path.name.startswith("."):
                    continue
                live.add(path)
                entry = self._read(path, memory_type)
                if entry is None:
                    continue
                item, notes = entry
                if isinstance(item, FileProblem):
                    problems.append(item)
                    continue
                problems.extend(FileProblem(path, note) for note in notes)
                if item.record.id in seen_ids:
                    other = seen_ids[item.record.id].name
                    problems.append(FileProblem(path, f"duplicate id, also in {other}; ignored"))
                    continue
                seen_ids[item.record.id] = path
                loaded.append(item)
        for stale in set(self._cache) - live:
            del self._cache[stale]
        loaded = self._drop_duplicate_keys(loaded, problems)
        self._problems = problems
        return loaded

    def _read(
        self, path: Path, memory_type: MemoryType
    ) -> tuple[_Loaded | FileProblem, tuple[str, ...]] | None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        cached = self._cache.get(path)
        if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2], cached[3]
        item: _Loaded | FileProblem
        notes: tuple[str, ...] = ()
        try:
            raw = path.read_text(encoding="utf-8")
            file_time = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
            parsed = parse_memory_file(path, raw, file_time, memory_type)
            item, notes = _Loaded(parsed.record, path), parsed.notes
        except FileNotFoundError:
            return None
        except (FrontMatterError, UnicodeDecodeError) as error:
            logger.warning("skipping unreadable memory file %s: %s", path.name, error)
            item = FileProblem(path, str(error))
        self._cache[path] = (stat.st_mtime_ns, stat.st_size, item, notes)
        return item, notes

    @staticmethod
    def _drop_duplicate_keys(loaded: list[_Loaded], problems: list[FileProblem]) -> list[_Loaded]:
        """A hand-copied file can duplicate a key; the newest wins and the rest are reported."""
        winners: dict[str, _Loaded] = {}
        for item in loaded:
            key = item.record.key
            if key is None:
                continue
            current = winners.get(key)
            if current is None or (item.record.updated_at, item.record.id) > (
                current.record.updated_at,
                current.record.id,
            ):
                winners[key] = item
        kept: list[_Loaded] = []
        for item in loaded:
            key = item.record.key
            if key is not None and winners[key] is not item:
                problems.append(FileProblem(item.path, f"duplicate key {key!r}; newer file wins"))
                continue
            kept.append(item)
        return kept

    def problems(self) -> list[FileProblem]:
        self._snapshot()
        return list(self._problems)

    def _write(self, record: MemoryRecord, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".md")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(render_memory_file(record))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _path_for(self, record: MemoryRecord) -> Path:
        stem = slugify(record.key or record.text)
        return self._root / record.type.value / f"{stem}--{record.id}.md"

    def add(self, record: MemoryRecord) -> MemoryRecord:
        with self._locked():
            loaded = self._scan()
            if any(item.record.id == record.id for item in loaded):
                raise DuplicateKeyError(f"id {record.id} already exists")
            if record.key is not None and any(item.record.key == record.key for item in loaded):
                raise DuplicateKeyError(f"key {record.key!r} already exists")
            self._write(record, self._path_for(record))
        return record

    def get(self, memory_id: str) -> MemoryRecord | None:
        for item in self._snapshot():
            if item.record.id == memory_id:
                return item.record
        return None

    def find_by_key(self, key: str) -> MemoryRecord | None:
        for item in self._snapshot():
            if item.record.key == key:
                return item.record
        return None

    def update(self, record: MemoryRecord, expected_version: int) -> MemoryRecord:
        with self._locked():
            loaded = self._scan()
            current = next((item for item in loaded if item.record.id == record.id), None)
            if current is None:
                raise NotFoundError(record.id)
            if current.record.version != expected_version:
                raise VersionConflictError(
                    f"{record.id}: expected version {expected_version}, found {current.record.version}"
                )
            if record.key is not None and any(
                item.record.key == record.key and item.record.id != record.id for item in loaded
            ):
                raise DuplicateKeyError(f"key {record.key!r} already exists")
            target = current.path
            if record.type is not current.record.type:
                target = self._path_for(record)
            self._write(record, target)
            if target != current.path:
                current.path.unlink(missing_ok=True)
        return record

    def delete(self, memory_id: str) -> bool:
        with self._locked():
            for item in self._scan():
                if item.record.id == memory_id:
                    item.path.unlink(missing_ok=True)
                    self._cache.pop(item.path, None)
                    return True
        return False

    def list_records(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]:
        records = [item.record for item in self._snapshot()]
        if memory_type is not None:
            records = [record for record in records if record.type is memory_type]
        return sort_records(records)

    def search(self, query: str, limit: int) -> list[SearchHit]:
        records = [item.record for item in self._snapshot()]
        index = LexicalIndex([searchable_terms(record) for record in records])
        query_terms = content_terms(query)
        hits = [
            SearchHit(record, score)
            for position, record in enumerate(records)
            if (score := index.score(query_terms, position)) > 0.0
        ]
        return sort_hits(hits, limit)

    def close(self) -> None:
        self._cache.clear()
