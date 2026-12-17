"""Record storage shared by the SQLite back ends.

Each record is one row holding the validated JSON document plus the columns the
store needs to enforce invariants: a unique key and the version used for
optimistic concurrency.
"""

from __future__ import annotations

import fcntl
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from agent_memory.models import MemoryRecord, MemoryType
from agent_memory.stores.base import (
    DuplicateKeyError,
    NotFoundError,
    VersionConflictError,
    sort_records,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    key TEXT,
    version INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS memories_key ON memories(key) WHERE key IS NOT NULL;
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class SqliteRecordStore:
    """Not a complete back end: subclasses add an index and `search`."""

    def __init__(self, path: Path, extra_schema: str = "") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        # Switching a new file to WAL and creating the schema are not covered by
        # SQLite's busy handler, so two processes opening a fresh store at the same
        # moment could fail with "database is locked". A file lock serialises opening.
        with open(path.with_name(path.name + ".open-lock"), "a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                self._connection = sqlite3.connect(path, timeout=30.0, isolation_level=None)
                self._connection.execute("PRAGMA busy_timeout=30000")
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute("PRAGMA foreign_keys=ON")
                self._connection.execute("PRAGMA secure_delete=ON")
                self._connection.executescript(_SCHEMA + extra_schema)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """`BEGIN IMMEDIATE` takes the write lock up front, so the version check and
        the row change are one atomic step even with a second process writing."""
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield self._connection
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise
        else:
            self._connection.execute("COMMIT")

    def _after_add(self, connection: sqlite3.Connection, record: MemoryRecord) -> None:
        """Hook for the index kept by a subclass; runs inside the write transaction."""

    def _after_update(self, connection: sqlite3.Connection, record: MemoryRecord) -> None:
        self._after_add(connection, record)

    def _prepare(self, record: MemoryRecord) -> None:
        """Hook for work that must not hold the write lock, such as embedding."""

    def add(self, record: MemoryRecord) -> MemoryRecord:
        self._prepare(record)
        with self._write() as connection:
            try:
                connection.execute(
                    "INSERT INTO memories (id, type, key, version, payload) VALUES (?, ?, ?, ?, ?)",
                    (
                        record.id,
                        record.type.value,
                        record.key,
                        record.version,
                        record.model_dump_json(),
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise DuplicateKeyError(f"{record.key or record.id} already exists") from error
            self._after_add(connection, record)
        return record

    def update(self, record: MemoryRecord, expected_version: int) -> MemoryRecord:
        self._prepare(record)
        with self._write() as connection:
            try:
                cursor = connection.execute(
                    "UPDATE memories SET type = ?, key = ?, version = ?, payload = ? "
                    "WHERE id = ? AND version = ?",
                    (
                        record.type.value,
                        record.key,
                        record.version,
                        record.model_dump_json(),
                        record.id,
                        expected_version,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise DuplicateKeyError(f"key {record.key!r} already exists") from error
            if cursor.rowcount == 0:
                row = connection.execute(
                    "SELECT version FROM memories WHERE id = ?", (record.id,)
                ).fetchone()
                if row is None:
                    raise NotFoundError(record.id)
                raise VersionConflictError(
                    f"{record.id}: expected version {expected_version}, found {row[0]}"
                )
            self._after_update(connection, record)
        return record

    def delete(self, memory_id: str) -> bool:
        with self._write() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._after_delete(connection)
        if cursor.rowcount:
            # Truncating the write-ahead log removes the last copy of the deleted row.
            self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return bool(cursor.rowcount)

    def _after_delete(self, connection: sqlite3.Connection) -> None:
        """Hook for index clean-up beyond what foreign keys cascade."""

    def get(self, memory_id: str) -> MemoryRecord | None:
        row = self._connection.execute(
            "SELECT payload FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return None if row is None else MemoryRecord.model_validate_json(row[0])

    def find_by_key(self, key: str) -> MemoryRecord | None:
        row = self._connection.execute(
            "SELECT payload FROM memories WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else MemoryRecord.model_validate_json(row[0])

    def list_records(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]:
        if memory_type is None:
            rows = self._connection.execute("SELECT payload FROM memories").fetchall()
        else:
            rows = self._connection.execute(
                "SELECT payload FROM memories WHERE type = ?", (memory_type.value,)
            ).fetchall()
        return sort_records([MemoryRecord.model_validate_json(row[0]) for row in rows])

    def get_meta(self, name: str) -> str | None:
        row = self._connection.execute("SELECT value FROM meta WHERE name = ?", (name,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, name: str, value: str) -> None:
        self._connection.execute(
            "INSERT INTO meta (name, value) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
            (name, value),
        )

    def close(self) -> None:
        self._connection.close()
