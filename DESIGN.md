# Design

This document records the decisions behind the memory system, the alternatives
that were considered, what was verified against outside sources during the
build, and the failures that changed the design. Numbers quoted here come from
`results/summary.md`, which `make results` writes.

## 1. The shape of the system

```text
turn -> Extractor -> WritePolicy -> MemoryStore <- RecallPolicy <- query
                        |               ^
                 PrivacyFilter      ForgetPolicy (decay, consolidation, delete)
                        |
                    AuditLog (wraps the store: every read and write)
```

Three policies (write, recall, forget) sit outside the store and depend only on
the eight-method `MemoryStore` protocol. A back end is storage plus one search
method. That split is the point of the repository: the same policies run over a
Markdown directory, a SQLite file with embeddings and a SQLite graph, so a
difference between back ends in the results is a difference in storage and
search, not in policy.

Alternative considered: let each back end own its write and forget logic, as most
memory libraries do. That makes each back end easier to optimise and makes any
comparison between them meaningless. Rejected.

## 2. The record and the supersession invariant

A `MemoryRecord` has a type (`semantic`, `episodic`, `procedural`), free text, an
optional `key` and `value`, importance, provenance (session, turn, extractor,
time said), a version, a bounded `history` of earlier values and a `supersedes`
list (used by consolidation summaries).

**One record per key, updated in place.** When "I live in Porto" follows "I live
in Lisbon", the record for `user.location` gets the new text and value, and the
old statement moves to `history` with the interval it was valid for. Search
indexes only the current text, so a superseded value is not retrievable by
construction rather than by a filter.

Alternatives considered:

- Append a new record and mark the old one invalid. This keeps an immutable log,
  which is attractive, but every reader must then remember to filter, and a
  vector index keeps the old embedding. The failure mode is the exact one this
  project is about: the stale value comes back next to the current one.
- Append and let recency ranking hide the old value. This is what the
  full-history baseline amounts to. It leaked a stale value on every updated
  probe in the evaluation (stale leak 1.00).

**Which value is current is decided by when it was said, not when the write
arrived.** Each write carries the time of the turn it came from, and
`Provenance.order_key()` (time, session, turn) orders competing values. Two
sessions that write out of order converge on the same current value. A value
that arrives late and is older than the current one goes straight to history.

**History is exact for in-order delivery and best effort otherwise.** The
property tests in `tests/test_supersede_properties.py` check, on all three back
ends: one record per key; the current value is the latest stated, for any
arrival order; no stale value appears in recall or search; replaying an
in-order log changes nothing; replaying any log keeps the current values. What
is not promised is that history entries are identical across arrival orders:
history is bounded (three entries by default), so a full event log is not
available to rebuild it from.

**Scope of the invariant.** It is a statement about keys. A stale value can still
reach a prompt in two ways, and both show up in the measured stale leak of 0.11:

- Inside the free text of a different memory. "Keep any editor tips
  Vim-friendly" survives the switch to Helix, because the write policy does not
  rewrite memories the user did not address. Rewriting them would need a model's
  judgement; a rule that did it would corrupt more than it fixed.
- When the extractor misses the correction. The old value then simply remains
  current. Three of the four stale leaks in the file condition are this case.

## 3. Back ends

### File store

One Markdown file per record under `<root>/<type>/<slug>--<id>.md`, YAML front
matter, body text is the memory. A person can read, edit, copy and delete files.

- The parser repairs what it can (missing fields, a wrong type, a bad timestamp,
  no front matter at all) and reports the rest. `agentmem doctor` lists every
  note. Unknown front-matter keys are preserved in `extra`.
- Writes are a temporary file, `fsync`, then `rename`, under an exclusive
  `flock`. Readers take the lock shared (see section 9 for why).
- A cache keyed by modification time and size avoids re-parsing unchanged files.
- Search is lexical: IDF-weighted coverage of the query's stemmed terms.

Alternative considered: one file per memory type, as some agent tools do.
Easier to read top to bottom, but every write rewrites the whole file and a
concurrent edit by a person is lost. Rejected.

### Vector store

SQLite holds the records as JSON and one embedding per record. Search is an
exact cosine scan in NumPy.

- Exact search, because a personal memory holds hundreds or thousands of
  records. An approximate index would add a dependency and a recall error for no
  measurable gain at that size.
- The store records which embedder built it and refuses to open with another
  one (`EmbedderMismatchError`); `agentmem reindex` re-embeds.
- Two embedders: `fastembed` with `BAAI/bge-small-en-v1.5` (384 dimensions,
  ONNX, CPU), and a deterministic hashing embedder (signed hashing of stems and
  character trigrams) so that tests and one measured arm need no download.

### Graph store

Entities and relations with validity intervals, in SQLite. A keyed record
`user.employer = Kestrel Labs` becomes the relation
`(user) --employer--> (Kestrel Labs)` valid from the time it was said; each
history entry becomes a closed interval. `facts(as_of=...)` answers "where did
the user live in January". Relations are rebuilt from the record inside the same
transaction as every write, so they cannot drift from it.

Search is lexical plus two graph steps: a small alias table maps question words
to predicates ("company", "work" to `employer`), and one hop of expansion adds
memories that share an entity with a strong hit, at half weight.

**SQLite or NetworkX.** NetworkX would give graph algorithms for free, but it is
an in-memory structure: it needs its own persistence, its own locking for two
processes, and its own way to delete without leaving a trace. The queries this
system asks are one-hop and temporal, which are two joins and a range test.
SQLite gives transactions, a second writer and `secure_delete` with the same
code path as the vector store. SQLite was chosen.

Honest result: on the authored scenarios the graph back end scores within one
probe of the file back end (answer support 0.62 for both). Its distinguishing
feature, temporal queries, is not something the probes ask about, so the
evaluation does not credit it.

## 4. Write policy

Runs after every user turn.

1. **Extract.** An `Extractor` proposes `MemoryCandidate`s with a type, text, an
   optional key and value, importance and flags (`hedged`, `ephemeral`,
   `retracts`, `replaces_value`).
2. **Privacy.** A candidate in a blocked category is rejected before anything
   else looks at it. The decision carries the category, never the text.
3. **Durability.** Hedged ("I might"), ephemeral ("today"), low-importance,
   trivial and over-long candidates are rejected, each with a named reason.
4. **Resolve.** Find the record the candidate is about: by the value it says it
   replaces, then by key, then (for a retraction) by term coverage, then by
   near-duplicate text. Then add, merge a restatement, supersede, or file an
   older value into history.
5. **Record provenance** and, on a version conflict, decide again against the
   fresh record.

Trade-offs taken:

- **Precision over recall.** A wrong memory is repeated to the user in every
  later session; a missing one costs a question. The rule-based extractor stores
  only what matches a pattern. Measured on held-out scenarios: write precision
  0.96, write recall 0.48.
- **Only user turns are a source.** An assistant turn can contain a guess, and
  storing a guess as a fact about the user is how a memory poisons itself.
- **Restatements refresh, they do not duplicate.** Saying a fact again resets
  its decay and raises its importance to the larger of the two.
- **No propagation.** A correction changes the record it is about and no other.
  This is the source of the "Vim-friendly" leak described above.
- **Hedges are dropped, not stored with low confidence.** A confidence field
  would have to be surfaced at recall time to be of any use, and a short
  context line has no room to carry it reliably.

### The two extractors

`RuleBasedExtractor` is a first-match-wins rule list over clauses, in three
groups (procedural, semantic, episodic), with a lexicon of lead-ins, hedges and
time markers. It is deterministic and free, and every measured number in this
repository uses it.

`AnthropicExtractor` sends one request per user turn. It asks for JSON matching
a schema through `output_config.format`, uses adaptive thinking at low effort,
puts the cache breakpoint on the system prompt, checks `stop_reason` before
trusting the text, and maps each failure to a typed `ExtractionResult.error`:
a memory pass that runs after a turn must never take that turn down. The default
model is `claude-haiku-5-5`, because extraction is a high-volume worker role;
`AGENTMEM_EXTRACTOR_MODEL` overrides it. It has never been run against the real
API in this build. Its tests use a fake HTTP transport.

## 5. Recall policy

```text
score = 0.60 * relevance + 0.25 * recency + 0.15 * importance
```

- **Relevance** is the back end's search score, min-max normalised over the
  candidate set. Normalisation is what lets one formula serve three back ends:
  lexical coverage spans 0 to 1, while bge cosine similarities sit in a narrow
  band (0.72 for a matching pair against 0.61 for an unrelated one, measured
  while building).
- **Recency** is `0.5 ** (age / half_life)` with a half-life per type: 180 days
  semantic, 365 procedural, 30 episodic.
- **Importance** comes from the extractor (0 to 1).
- Relevance dominates on purpose. Recency and importance order near-ties; at
  these weights neither can lift an irrelevant memory over a relevant one.
- **Procedural memories are always candidates.** "Always give distances in
  kilometres" shares no word with "How far is it from Lisbon to Porto?".
  Standing instructions apply whatever the question is about, so they enter with
  relevance zero and are placed below real matches.
- **Token budget.** Items are taken in score order; one that does not fit is
  skipped and the next smaller one is tried. The header line is counted.
- **Deterministic tie-breaking:** score, then importance, then update time, then
  identifier.
- Tokens are approximated as four characters each. Every token figure in the
  results is in those units, and the tables say so.

The weights were set by reasoning, checked on the eight development scenarios
and not tuned further. They are constructor arguments.

## 6. Forget policy

Three mechanisms.

- **Decay.** `strength = importance * 0.5 ** (age / half_life)`, with age
  measured from the last time the memory was stated or restated. A record below
  0.05 is deleted by `sweep()`. Importance of 0.9 or more pins a record.
  Reading a memory does not refresh it: a sweep after a busy day of recalls
  gives the same result as a sweep after a quiet one, and recall stays a pure
  read.
- **Consolidation.** Episodes older than 21 days are grouped by calendar month.
  A group of two or more is replaced by one summary record that lists what it
  absorbed in `supersedes`. The `Summariser` protocol has one offline
  implementation, which is extractive: it keeps the most important distinct
  episodes verbatim up to a character budget and states how many it dropped. An
  offline summariser that paraphrased would invent detail.
- **Hard deletion.** `forget(id)` removes the record, its history, its embedding
  and its graph relations, and any summary that absorbed it. SQLite runs with
  `secure_delete=ON` and the write-ahead log is truncated after a delete; a test
  scans the raw bytes of every file for a marker string.

Trade-offs, with what was measured:

- **Decay is the wrong default at small scale.** A scenario leaves about 5.5
  memories. Asking the probes 90 days after the last session instead of one day
  after drops answer support for episodic probes from 0.74 to 0.11 (file
  condition), and removes 0.8 memories and 2 tokens per scenario. Decay earns
  its keep when a store has thousands of episodes competing for a budget, which
  no scenario here has. The half-lives are constructor arguments, and
  `sweep()` is only ever called explicitly.
- **Consolidation never fired in the evaluation.** The rule-based extractor
  stored few episodes (about one per scenario), and no sweep found a calendar
  month with two that were old enough, so "summaries written" is 0.0 in every
  row of the ablation. Consolidation is covered by unit tests only, and no
  measured number says anything about it.
- **Deletion is hard, with no undo.** A user who asks for something to be
  forgotten is better served by a store that can prove it is gone than by a
  recycle bin. The cost is that a mistaken `forget_matching` cannot be reversed,
  so it uses a high match threshold (0.6 term coverage).

## 7. Audit log

Every store operation goes through `AuditedStore`, which appends one JSON line:
sequence number, time, operation, actor, session, memory id, small details, the
hash of the previous line and its own hash.

- It records identifiers and counts, never memory text and never a query (a
  12-character fingerprint of the query is logged, so repeats can be seen). A
  log that copied content would be a second, unfilterable store and would defeat
  hard deletion.
- The hash chain makes edits and removed lines detectable with
  `agentmem audit --verify`. It is tamper-evident, not tamper-proof: someone who
  can write the file can rebuild the whole chain. Anchoring the head hash
  somewhere else is the missing piece.

## 8. Privacy filter

Categories `credentials`, `payment_card`, `government_id` and `bank_account` are
blocked by default; `health` and `contact` are opt-in. Detection is regular
expressions plus checksums (Luhn for cards, mod-97 for IBANs) to keep ordinary
digit strings from matching. It is enforced inside the write policy, so the
command line, the MCP server and manual edits all pass through it.

It is a pattern filter and it will miss what it has no pattern for, for example
a password given without the word "password". It reduces what a memory holds;
it is not a data-loss-prevention system. Every test value is synthetic.

## 9. Concurrency

Optimistic concurrency on the record version. `update(record, expected_version)`
fails with `VersionConflictError` if another writer got there first; the write
policy then re-reads and decides again, because the right action may have
changed (a restatement may now be a supersession). Up to 32 attempts, with a
short random pause between them.

Tested with two real processes per back end
(`tests/test_concurrency.py`): 80 read-modify-write increments lose none, and
two sessions interleaving 40 statements about one key end with one record, the
latest statement current and exactly one `added` decision.

Pessimistic locking around the whole read-decide-write step was the alternative.
It is simpler, but it would hold a lock across the extractor call, which for the
model-backed extractor is a network request.

## 10. MCP server

Built on the official Python SDK (`mcp` 2.3.0, class `MCPServer`). Six tools:
`memory_observe`, `memory_recall`, `memory_list`, `memory_get`, `memory_update`,
`memory_delete`, each with a typed output model and tool annotations.

Verified during the build, on the specification site's changelog and by running
the installed SDK:

- The 2026-07-28 revision is stateless: no `initialize` handshake and no
  `Mcp-Session-Id`; `server/discover` replaces negotiation, and each request
  carries the protocol version in `_meta`. The previous revision is 2025-11-25.
- `mcp.types.LATEST_PROTOCOL_VERSION` in SDK 2.3.0 is `2026-07-28`, and an
  in-process `Client(server)` reports that version. A test asserts both.
- Tool results carry `structuredContent`; an exception raised in a tool comes
  back as a result with `isError` set, not as a protocol error. Tests cover
  both.
- `tools/list` should return a deterministic order. Tools are registered in a
  fixed order and a test checks it twice.

Design consequences: a stateless protocol suits a memory service. The
conversation a turn belongs to is an ordinary `session_id` argument, and every
call stands alone. Tools are `async` so they run on the event-loop thread, which
keeps the SQLite connection on the thread that opened it.

Both transports that matter here are tested: the in-process client, and
`agentmem mcp` started as a separate process and driven over stdio by the SDK's
client. Not verified: the server has not been connected to a third-party MCP
host.

## 11. Other things verified on the web or by running them

- **fastembed 0.10.0**: `TextEmbedding(model_name, cache_dir, threads)`,
  `passage_embed` and `query_embed`; `BAAI/bge-small-en-v1.5` returns 384-d
  float32 vectors; the download is about 64 MB.
- **Anthropic SDK 2.21.0**: `output_config={"effort": ..., "format": {"type":
  "json_schema", "schema": ...}}` and `thinking={"type": "adaptive"}` are
  accepted by `messages.create`; the client takes a custom `http_client`, which
  is how the tests inject a fake transport.
- **LongMemEval**: file names, item fields, the six question types and the
  `_abs` suffix that marks abstention questions were read from the project's
  repository; both the repository and the dataset card
  (`xiaowu0162/longmemeval-cleaned`) state the MIT licence. LoCoMo was the
  alternative; it is CC BY-NC 4.0, and LongMemEval's `knowledge-update` question
  type matches what this project measures, so LongMemEval was chosen.

## 12. Evaluation design

**Scenarios.** Twenty authored conversations of two to four sessions, each with
an invented persona. User turns carry `durable` snippets (the keep labels).
Probes carry `gold` answers and, for updated facts, `stale` values. The loader
rejects a scenario whose gold or stale value was never said by the user.

**Development and held-out splits.** Scenarios s01 to s08 were used to write and
tune the extraction rules. Scenarios s09 to s20 were written before tuning and
were first run after the rules were finished. The gap is the headline finding:
write recall 0.97 on development scenarios against 0.48 on held-out ones.

**What changed after the first held-out run.** Disclosed in full, because a
held-out set is only as good as the discipline around it:

- One wording fix in the extractor: "Do not adding disclaimers" became "Stop
  adding disclaimers". Every rate metric was identical before and after.
- A fix to entity extraction (a sentence-initial capitalised word was treated as
  an entity). Held-out metrics were identical before and after.
- The write-policy and concurrency fixes in section 13. The comparison was
  re-run before and after each; all metrics were identical to four decimals on
  both splits, because scenario turns arrive in order and from one writer.
- No scenario, label, probe, weight, threshold or half-life was changed.

**Metrics.**

- *Answer support*: the gold string is present in the injected context.
- *Updated-fact accuracy*: for updated probes, the current value is present and
  no stale value is.
- *Stale leak*: for updated probes, a stale value is present.
- *Tokens injected*: approximate tokens of context per probe.
- *Write precision and recall*: stored memories judged against the keep labels.
  A memory counts as a keep only if it came from the labelled sentence and its
  text shares terms with the label.
- *Reader accuracy*: an extractive reader picks the context line that best
  matches the question; correct when that line holds the gold value and no
  stale one. It cannot reason or combine lines. It stands in for a model only
  in the sense of showing what the context makes easy.

Intervals are a cluster bootstrap over scenarios (2,000 resamples, seed 0):
probes in one scenario share a conversation and are not independent.

**What the numbers do not show.**

- Write precision and recall use labels written by the scenario author, who
  also wrote the rules. They are not independent human judgements.
- Nothing here measures the accuracy of answers from a real model. That
  experiment is not yet run.
- Full history at 363 tokens is a small transcript. The token argument for
  memory grows with conversation length, and these scenarios are short.
- Twenty scenarios give wide intervals. Differences between the memory back
  ends are within those intervals, except against the two baselines.

**Oracle write.** A second run stores the keep snippets verbatim, with no keys.
It separates the two things the main run confounds. With extraction taken out,
answer support rises to 0.78 (file) and 0.96 (bge vectors), so extraction recall
is the bottleneck in the main run, and lexical retrieval is the bottleneck for
the file store. And with no keys nothing is superseded, so the stale leak rises
from 0.11 to between 0.80 and 0.89: that difference is what supersession buys.

## 13. Failures found while building

Each of these was a real failure, found by a test or a measurement, and each has
a test or a table that would show it again.

1. **The rules do not generalise.** Write recall 0.97 on the scenarios the rules
   were tuned on, 0.48 on the held-out ones; answer support 0.92 against 0.41
   (file condition). Precision held (0.97 and 0.96). A rule list captures the
   phrasings its author thought of. This is the case for the model-backed
   extractor, and it is the reason the held-out table is the one to read.
2. **A restated value lost to a late, older correction.** Found by the property
   tests: "Lisbon" on day 0, "Lisbon" again on day 2, then a day-1 "Porto"
   arriving late made Porto current, because a restatement did not move the
   time the value was last stated. Fixed by recording the latest restatement
   (`confirmed`) and ordering against it. Regression test:
   `test_restated_value_is_not_displaced_by_a_late_older_correction`.
3. **A second write in the same instant was dropped as a replay.** Replay
   detection compared provenance only, so two different values with the same
   session, turn and time looked like one write delivered twice. It now compares
   the value as well. Test:
   `test_two_values_from_one_instant_are_a_correction_not_a_replay`.
4. **A writer starved under contention.** In the two-process test on the file
   store, one session's write was rejected after eight conflicts in a row.
   Readers did not take the lock, so a retry usually read while the other
   process was mid-write and lost the same race again. Readers now take the
   lock shared, retries pause for a random few milliseconds, and the limit is 32.
5. **"database is locked" on first open.** Seen once when two processes opened
   a new SQLite store at the same moment; it did not recur in eight targeted
   repeats before the change. The likely cause is that switching a new file to
   WAL mode and creating the schema are not covered by SQLite's busy handler.
   Opening is now serialised with a file lock. This fix addresses the likely
   cause; the fault was not reproduced on demand.
6. **The write-precision metric was too generous.** It first credited any memory
   whose source sentence overlapped a keep label, including one that kept the
   wrong half of the sentence. It now also requires the stored text to share
   terms with the label.
7. **A stale value inside another memory's text.** Described in section 2. Not
   fixed. It is one of the four stale leaks in the file condition.
8. **Forgetting hurts at this scale and consolidation was never exercised.**
   Described in section 6.
9. **Lexical search misses paraphrase.** "What kitchen appliance did the user
   buy in February?" does not retrieve "On 2026-02-20, user bought a pressure
   cooker." from the file store: "buy" and "bought" do not share a stem, and
   neither "appliance" nor "February" appears in the memory. The bge vector
   store retrieves it. With extraction taken out, the file store supports 0.78
   of probes and bge vectors 0.96.

## 14. With more time

- Run the model-backed extractor on the held-out scenarios and on LongMemEval,
  and report its write recall and cost beside the rules.
- Answer the probes with a real model, to turn answer support into answer
  accuracy.
- Hybrid search in the file and graph stores (lexical plus embeddings).
- Propagate a correction to other memories that mention the old value, as a
  model-backed pass with a human-readable diff.
- Anchor the audit log's head hash outside the file.
- Scenarios long enough for decay and consolidation to matter, and probes that
  ask "as of" questions, which the graph store can answer and nothing measures.
