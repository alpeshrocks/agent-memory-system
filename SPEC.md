# Specification: agent memory system

Project 7 of the portfolio. Package `agent_memory`, command line `agentmem`.

## 1. Purpose

A long-term memory library that lets an agent carry facts, preferences and task
history across sessions, with explicit, inspectable policies for what is written,
what is recalled and what is forgotten. The repository exists to compare memory
architectures with evidence: the same write, recall and forget policies run over
interchangeable back ends, and the comparison is measured on authored
multi-session scenarios.

## 2. Scope

In scope:

- A typed memory model with three memory types and provenance.
- A `MemoryStore` protocol with three back ends: Markdown files, SQLite with
  embeddings, and a SQLite knowledge graph with temporal validity.
- A post-turn write policy (extract, filter, deduplicate, supersede, record
  provenance), a recall policy (relevance, recency, importance, token budget) and
  a forget policy (decay, explicit deletion, consolidation).
- Inspection tools: a command line and an append-only audit log.
- A privacy filter, an MCP server and optimistic concurrency for two writers.
- An offline evaluation over 20 authored scenarios and a loader and runner for
  the LongMemEval public benchmark.
- An adapter and suite for the portfolio evaluation harness (Project 1).

Out of scope:

- Any claim about end-task answer accuracy with a real language model. The code
  path for a model-backed extractor exists and is unit tested against a fake
  transport, but no paid API is called in this build.
- Multi-user tenancy, authentication and encryption at rest.
- Approximate nearest-neighbour indexes. Search is exact because a personal
  memory holds thousands of records, not millions.

## 3. Functional requirements

| ID | Requirement |
| --- | --- |
| F1 | Records are typed `semantic`, `episodic` or `procedural` and carry provenance (session and turn), creation and update times, importance, a version, a bounded history of earlier values and supersession links. |
| F2 | One `MemoryStore` protocol is implemented by every back end; policies depend only on the protocol. |
| F3 | The file back end stores one Markdown file per record with YAML front matter. Hand edits, missing fields, unknown fields and files with no front matter are tolerated; unreadable files are reported, never fatal. |
| F4 | The vector back end stores records and embeddings in SQLite and searches by cosine similarity. Embedders are pluggable: a local ONNX model through `fastembed`, and a deterministic hashing embedder for tests. |
| F5 | The graph back end stores entities and relations with validity intervals in SQLite and answers both current and "as of" queries. |
| F6 | The write policy runs after each turn: an `Extractor` proposes candidates; a durability filter drops ephemeral, hedged and trivial content; a privacy filter drops forbidden categories; deduplication merges restatements; provenance is recorded. |
| F7 | Two extractors implement the protocol: a rule-based one (used for every measured result) and one backed by the Anthropic SDK with structured output. |
| F8 | A corrected fact replaces the old value in place. The old value moves to a history list of bounded length. For any key there is at most one record, and recall never returns a stale value. |
| F9 | Recall scores candidates by a documented weighted sum of relevance, recency and importance, breaks ties deterministically and fills a token budget. |
| F10 | Forgetting: exponential decay with an injected clock expires weak records; explicit deletion removes the record, its history and its embedding; old episodes are consolidated into summaries through a `Summariser` protocol. |
| F11 | Every read and write is appended to a hash-chained audit log that never contains memory content. |
| F12 | The command line lists, shows, adds, edits, deletes, searches and recalls memories, runs the forget sweep, verifies the audit log and runs the evaluation, the benchmark runner and the demo. |
| F13 | The privacy filter blocks configured categories at write time and reports the category, never the content. |
| F14 | The library is exposed as an MCP server with tools for observing a turn, recalling, listing, reading, updating and deleting. |
| F15 | Concurrent writers are handled with optimistic concurrency on record versions; a conflict is retried against the fresh record and resolved deterministically. |
| F16 | The evaluation runs the conditions `none`, `full_history`, `file`, `vector` and `graph` over the authored scenarios and reports answer-support rate, updated-fact accuracy, stale-leak rate, tokens injected and write precision with bootstrap confidence intervals. |
| F17 | A loader and one-command runner accept the LongMemEval file format. |
| F18 | A harness `Agent` replays a scenario under a selected condition; a custom check returns `passed` plus `tokens_injected` and `stale_leak`. |
| F19 | A demo shows a preference stated in one session changing the behaviour of a scripted agent in a later session. |

## 4. Non-functional requirements

- Deterministic: injected clocks, injected identifier factories, fixed seeds and
  documented tie-breaking. On one machine the same inputs produce the same
  results files.
- Offline: tests, demo and all measured results need no key and no network. The
  local embedding model is the one exception; it is downloaded once and its
  results are labelled, and every condition can also run with the hashing embedder.
- Typed Python 3.12, `mypy --strict` clean, `ruff` clean.
- No real personal data. Every persona and conversation is invented.
- Core package imports and passes its unit tests without the harness, the MCP
  SDK, `fastembed` or the Anthropic SDK installed; each is an optional extra.

## 5. Interfaces

### 5.1 Store protocol

```python
class MemoryStore(Protocol):
    name: str

    def add(self, record: MemoryRecord) -> MemoryRecord: ...
    def get(self, memory_id: str) -> MemoryRecord | None: ...
    def find_by_key(self, key: str) -> MemoryRecord | None: ...
    def update(self, record: MemoryRecord, expected_version: int) -> MemoryRecord: ...
    def delete(self, memory_id: str) -> bool: ...
    def list_records(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]: ...
    def search(self, query: str, limit: int) -> list[SearchHit]: ...
    def close(self) -> None: ...
```

`add` raises `DuplicateKeyError` when the key already exists. `update` raises
`VersionConflictError` when `expected_version` is not the stored version.

### 5.2 Policy protocols

```python
class Extractor(Protocol):
    name: str

    def extract(self, turn: Turn, known_keys: Sequence[str] = ()) -> ExtractionResult: ...


class Embedder(Protocol):
    name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...
    def embed_query(self, text: str) -> NDArray[np.float32]: ...


class Summariser(Protocol):
    def summarise(self, episodes: Sequence[MemoryRecord]) -> str: ...


class Clock(Protocol):
    def now(self) -> datetime: ...
```

### 5.3 Facade

```python
system = MemorySystem(store, extractor=RuleBasedExtractor(), clock=clock, audit=audit)
report = system.observe(Turn(session_id="s1", index=0, role="user", text="...", timestamp=now))
context = system.recall("question", budget_tokens=64)
system.forget(memory_id)
system.sweep()
```

### 5.4 Command line

```text
agentmem [--backend file|vector|graph] [--root DIR] [--embedder hash|fastembed] COMMAND
  list | show ID | add TEXT | edit ID | delete ID | search QUERY | recall QUERY
  observe TEXT [--session S --turn N --at TIME] | sweep | audit [--verify] | doctor
  facts [--as-of TIME] | reindex
  eval run|report|suite | bench longmemeval --data FILE | demo [--out FILE] | mcp
```

### 5.5 MCP tools

`memory_observe`, `memory_recall`, `memory_list`, `memory_get`, `memory_update`,
`memory_delete`. Session identity is an ordinary tool argument, which matches the
stateless model of the 2026-07-28 revision.

### 5.6 Harness

`--agent agent_memory.evals_adapter:make_agent --agent-arg condition=vector`,
suite `evals/suites/memory_scenarios`, check
`agent_memory.evals_adapter:check_scenario`.

## 6. Data models

- `MemoryRecord`: `id`, `type`, `key`, `value`, `text`, `importance`,
  `created_at`, `updated_at`, `provenance`, `confirmed` (the latest restatement
  of the current value, when there is one), `version`, `history`, `supersedes`,
  `entities`, `extra` (unknown front-matter keys, preserved).
- `Provenance`: `session_id`, `turn_index`, `extractor`, `observed_at`.
- `HistoryEntry`: `value`, `text`, `version`, `valid_from`, `valid_to`, `provenance`.
- `Turn`: `session_id`, `index`, `role`, `text`, `timestamp`.
- `MemoryCandidate`: `type`, `key`, `value`, `text`, `importance`, `quote`,
  `replaces_value`, `retracts`, `hedged`, `ephemeral`.
- `RecallResult`: ranked `ScoredMemory` items, rendered `context`, `tokens`.
- `Scenario`: persona, split (`dev` or `heldout`), sessions of turns with
  `durable` snippets (the gold keep labels), and probes with `gold` and `stale`
  values. `Conversation` is the same sessions with every label removed; it is
  what the harness agent is given.

## 7. Acceptance tests mapped to "Done when"

| Done when | Acceptance test |
| --- | --- |
| The comparison table is in the README | `make results` writes `results/summary.json` and `results/summary.md`; the README table is copied from that file and `tests/test_readme_numbers.py` checks that it matches. |
| The write and forget policies are documented with their trade-offs | `DESIGN.md` sections "Write policy" and "Forget policy"; behaviour pinned by `tests/test_write_policy.py` and `tests/test_forget.py`. |
| A demo shows a preference stated in one session changing behaviour in a later one | `make demo` writes `docs/demo.txt`; `tests/test_demo.py` asserts that the answer in session two differs with and without memory. |
| Runs through the Project 1 harness | `evals run --suite evals/suites/memory_scenarios --agent agent_memory.evals_adapter:make_agent --agent-arg condition=...` for each condition, summaries stored under `results/harness/`. |
| Public benchmark | `agentmem bench longmemeval --data FILE` exists and is tested on a synthetic fixture in the same format; the real run is reported as not yet run. |
