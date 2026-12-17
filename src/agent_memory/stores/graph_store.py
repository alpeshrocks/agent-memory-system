"""Knowledge-graph back end: entities and relations with validity intervals.

SQLite was chosen over NetworkX because the graph has to be durable, shared by
two processes and filtered by time, all of which are one indexed SQL query here
and would each need extra machinery around an in-memory graph. A keyed record
becomes the relation (subject, predicate, object); a correction closes the old
relation's interval and opens a new one, so "what was true on a date" is a query.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from agent_memory.clock import ensure_utc
from agent_memory.models import MemoryRecord
from agent_memory.stores.base import SearchHit, sort_hits
from agent_memory.stores.file_store import searchable_terms
from agent_memory.stores.sqlite_base import SqliteRecordStore
from agent_memory.textutil import LexicalIndex, content_terms, normalise, stem, tokenize

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    label TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS relations (
    id INTEGER PRIMARY KEY,
    memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    subject INTEGER NOT NULL REFERENCES entities(id),
    predicate TEXT NOT NULL,
    object INTEGER NOT NULL REFERENCES entities(id),
    valid_from TEXT NOT NULL,
    valid_to TEXT
);
CREATE INDEX IF NOT EXISTS relations_memory ON relations(memory_id);
CREATE INDEX IF NOT EXISTS relations_object ON relations(object);
"""

MENTIONS = "mentions"

# Query words that name a predicate without sharing a stem with it. The table is
# the graph's schema vocabulary; it is small on purpose and listed in DESIGN.md.
_ALIAS_WORDS: dict[str, str] = {
    "location": "city town live lives based located home where resides",
    "employer": "company work works employed firm organisation organization",
    "role": "job title position profession occupation",
    "name": "called named",
    "diet": "eat eats food meal dietary",
    "allergy": "allergic allergen avoid",
}
PREDICATE_ALIASES: dict[str, frozenset[str]] = {
    predicate: frozenset(stem(word) for word in words.split())
    for predicate, words in _ALIAS_WORDS.items()
}
EXPANSION_WEIGHT = 0.5
EXPANSION_THRESHOLD = 0.34


@dataclass(frozen=True)
class Fact:
    subject: str
    predicate: str
    object: str
    valid_from: datetime
    valid_to: datetime | None
    memory_id: str


def split_key(key: str) -> tuple[str, str]:
    subject, _, predicate = key.partition(".")
    return (subject, predicate) if predicate else ("user", subject)


def expand_query(query: str) -> list[str]:
    stems = {stem(token) for token in tokenize(query)}
    terms = content_terms(query)
    for predicate, aliases in PREDICATE_ALIASES.items():
        if stems & aliases:
            terms.append(stem(predicate))
    return terms


class GraphStore(SqliteRecordStore):
    name = "graph"

    def __init__(self, path: Path) -> None:
        super().__init__(path, _SCHEMA)

    def _entity(self, connection: sqlite3.Connection, label: str) -> int:
        name = normalise(label).strip(" .,!?")
        connection.execute(
            "INSERT INTO entities (name, label) VALUES (?, ?) ON CONFLICT(name) DO NOTHING",
            (name, label.strip()),
        )
        row = connection.execute("SELECT id FROM entities WHERE name = ?", (name,)).fetchone()
        return int(row[0])

    def _after_add(self, connection: sqlite3.Connection, record: MemoryRecord) -> None:
        """Relations are rebuilt from the record, so they can never drift from it."""
        connection.execute("DELETE FROM relations WHERE memory_id = ?", (record.id,))
        rows: list[tuple[str, int, str, int, str, str | None]] = []
        subject_label = "user"
        if record.key is not None:
            subject_label, predicate = split_key(record.key)
            subject = self._entity(connection, subject_label)
            for entry in record.history:
                if entry.value:
                    rows.append(
                        (
                            record.id,
                            subject,
                            predicate,
                            self._entity(connection, entry.value),
                            entry.valid_from.isoformat(),
                            entry.valid_to.isoformat(),
                        )
                    )
            if record.value:
                rows.append(
                    (
                        record.id,
                        subject,
                        predicate,
                        self._entity(connection, record.value),
                        record.provenance.observed_at.isoformat(),
                        None,
                    )
                )
        subject = self._entity(connection, subject_label)
        for label in record.entities:
            rows.append(
                (
                    record.id,
                    subject,
                    MENTIONS,
                    self._entity(connection, label),
                    record.provenance.observed_at.isoformat(),
                    None,
                )
            )
        connection.executemany(
            "INSERT INTO relations (memory_id, subject, predicate, object, valid_from, valid_to) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )

    def _after_delete(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            "DELETE FROM entities WHERE id NOT IN "
            "(SELECT subject FROM relations UNION SELECT object FROM relations)"
        )

    def facts(self, as_of: datetime | None = None, include_mentions: bool = False) -> list[Fact]:
        """Relations valid at `as_of`, or the currently valid ones when it is omitted."""
        query = (
            "SELECT s.label, r.predicate, o.label, r.valid_from, r.valid_to, r.memory_id "
            "FROM relations r JOIN entities s ON s.id = r.subject JOIN entities o ON o.id = r.object"
        )
        facts: list[Fact] = []
        for row in self._connection.execute(query).fetchall():
            valid_from = datetime.fromisoformat(row[3])
            valid_to = None if row[4] is None else datetime.fromisoformat(row[4])
            if row[1] == MENTIONS and not include_mentions:
                continue
            if as_of is None:
                if valid_to is not None:
                    continue
            else:
                moment = ensure_utc(as_of)
                if valid_from > moment or (valid_to is not None and moment >= valid_to):
                    continue
            facts.append(Fact(row[0], row[1], row[2], valid_from, valid_to, row[5]))
        return sorted(facts, key=lambda f: (f.subject, f.predicate, f.valid_from, f.object))

    def _shared_entities(self) -> dict[str, set[str]]:
        """memory id -> ids of memories that share a currently valid object entity."""
        rows = self._connection.execute(
            "SELECT a.memory_id, b.memory_id FROM relations a JOIN relations b "
            "ON a.object = b.object AND a.memory_id != b.memory_id "
            "WHERE a.valid_to IS NULL AND b.valid_to IS NULL"
        ).fetchall()
        linked: dict[str, set[str]] = {}
        for left, right in rows:
            linked.setdefault(str(left), set()).add(str(right))
        return linked

    def search(self, query: str, limit: int) -> list[SearchHit]:
        records = self.list_records()
        if not records:
            return []
        index = LexicalIndex([searchable_terms(record) for record in records])
        terms = expand_query(query)
        direct = {
            record.id: index.score(terms, position) for position, record in enumerate(records)
        }
        linked = self._shared_entities()
        hits: list[SearchHit] = []
        for record in records:
            neighbours = [
                direct.get(other, 0.0)
                for other in sorted(linked.get(record.id, ()))
                if direct.get(other, 0.0) >= EXPANSION_THRESHOLD
            ]
            boost = EXPANSION_WEIGHT * max(neighbours, default=0.0)
            score = min(1.0, max(direct[record.id], boost))
            if score > 0.0:
                hits.append(SearchHit(record, score))
        return sort_hits(hits, limit)
