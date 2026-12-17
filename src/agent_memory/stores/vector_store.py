"""Vector back end: records and their embeddings in one SQLite file.

Search is an exact cosine scan. A personal memory holds hundreds to thousands of
records, where a scan over normalised float32 vectors costs well under a
millisecond per thousand rows and has no recall loss to tune.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from agent_memory.embedding import Embedder, Vectors
from agent_memory.models import MemoryRecord
from agent_memory.stores.base import SearchHit, StoreError, sort_hits
from agent_memory.stores.sqlite_base import SqliteRecordStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
"""


class EmbedderMismatchError(StoreError):
    """The file was built with another embedder; vectors are not comparable."""


class VectorStore(SqliteRecordStore):
    name = "vector"

    def __init__(self, path: Path, embedder: Embedder) -> None:
        super().__init__(path, _SCHEMA)
        self._embedder = embedder
        self._pending: dict[str, tuple[str, bytes]] = {}
        stored = self.get_meta("embedder")
        signature = f"{embedder.name}/{embedder.dimension}"
        if stored is None:
            self.set_meta("embedder", signature)
        elif stored != signature:
            raise EmbedderMismatchError(
                f"store was built with {stored}, not {signature}; run `agentmem reindex`"
            )

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def _prepare(self, record: MemoryRecord) -> None:
        vector = self._embedder.embed([record.text])[0]
        self._pending[record.id] = (record.text, vector.astype(np.float32).tobytes())

    def _after_add(self, connection: sqlite3.Connection, record: MemoryRecord) -> None:
        text, blob = self._pending.pop(record.id)
        if text != record.text:
            raise StoreError("embedding was prepared for different text")
        connection.execute(
            "INSERT INTO embeddings (memory_id, vector) VALUES (?, ?) "
            "ON CONFLICT(memory_id) DO UPDATE SET vector = excluded.vector",
            (record.id, blob),
        )

    def _matrix(self) -> tuple[list[str], Vectors]:
        rows = self._connection.execute(
            "SELECT memory_id, vector FROM embeddings ORDER BY memory_id"
        ).fetchall()
        identifiers = [str(row[0]) for row in rows]
        if not rows:
            return identifiers, np.zeros((0, self._embedder.dimension), dtype=np.float32)
        matrix = np.vstack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
        return identifiers, matrix

    def search(self, query: str, limit: int) -> list[SearchHit]:
        identifiers, matrix = self._matrix()
        if not identifiers:
            return []
        similarities = matrix @ self._embedder.embed_query(query)
        hits: list[SearchHit] = []
        for identifier, similarity in zip(identifiers, similarities.tolist(), strict=True):
            record = self.get(identifier)
            if record is not None and similarity > 0.0:
                hits.append(SearchHit(record, float(similarity)))
        return sort_hits(hits, limit)

    def has_embedding(self, memory_id: str) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM embeddings WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return row is not None

    def reindex(self, embedder: Embedder) -> int:
        """Re-embed every record, for example after switching the embedding model."""
        records = self.list_records()
        vectors = embedder.embed([record.text for record in records])
        with self._write() as connection:
            connection.execute("DELETE FROM embeddings")
            connection.executemany(
                "INSERT INTO embeddings (memory_id, vector) VALUES (?, ?)",
                [
                    (record.id, vectors[i].astype(np.float32).tobytes())
                    for i, record in enumerate(records)
                ],
            )
            connection.execute(
                "INSERT INTO meta (name, value) VALUES ('embedder', ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (f"{embedder.name}/{embedder.dimension}",),
            )
        self._embedder = embedder
        return len(records)
