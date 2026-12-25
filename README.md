# agent-memory-system

<!-- badges -->
[![ci](https://github.com/alpeshrocks/agent-memory-system/actions/workflows/ci.yml/badge.svg)](https://github.com/alpeshrocks/agent-memory-system/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![types](https://img.shields.io/badge/mypy-strict-blue)
![lint](https://img.shields.io/badge/lint-ruff-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

Long-term memory for agents with explicit write, recall and forget policies over three interchangeable back ends (Markdown files, SQLite vectors, a temporal SQLite graph), compared on 20 authored multi-session scenarios.

## Results

<!-- results:begin -->
Write precision and write recall are scored against the keep labels written by the scenario author, not by independent human judges. Answer support means the gold answer string is present in the injected context; reader accuracy is the extractive reader picking a line that holds it. End-task answer accuracy with a real model: not yet run.

**Main comparison, all 20 scenarios.** Measured. Memory-layer metrics with the rule-based extractor and an extractive offline reader; no language model is involved. 20 authored scenarios, 117 probes. Recall budget 64 approximate tokens (4 characters per token). Mean with a 95 percent bootstrap interval over scenarios (2,000 resamples, seed 0).

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No memory | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | n/a | n/a | 0.00 [0.00, 0.00] |
| Full history in context | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 362.8 [351.3, 375.1] | n/a | n/a | 0.68 [0.60, 0.75] |
| File memory (Markdown, lexical) | 0.62 [0.49, 0.74] | 0.54 [0.37, 0.71] | 0.11 [0.03, 0.22] | 31.8 [27.0, 36.2] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.61 [0.48, 0.73] |
| Vector memory (hashing embedder) | 0.67 [0.55, 0.78] | 0.54 [0.35, 0.72] | 0.11 [0.03, 0.22] | 47.3 [43.6, 50.8] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.61 [0.49, 0.72] |
| Vector memory (bge-small-en-v1.5) | 0.72 [0.60, 0.82] | 0.63 [0.44, 0.79] | 0.11 [0.03, 0.22] | 54.4 [52.2, 56.3] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.67 [0.55, 0.77] |
| Graph memory (SQLite, temporal) | 0.62 [0.50, 0.75] | 0.54 [0.37, 0.71] | 0.11 [0.03, 0.22] | 32.2 [27.3, 36.7] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.61 [0.49, 0.73] |

**Held-out scenarios only.** These 12 scenarios were written before the extraction rules were tuned and were never used to tune them. This is the table to read. Measured. Memory-layer metrics with the rule-based extractor and an extractive offline reader; no language model is involved. 12 authored scenarios, 69 probes. Recall budget 64 approximate tokens (4 characters per token). Mean with a 95 percent bootstrap interval over scenarios (2,000 resamples, seed 0).

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No memory | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | n/a | n/a | 0.00 [0.00, 0.00] |
| Full history in context | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 348.6 [339.7, 357.5] | n/a | n/a | 0.67 [0.57, 0.78] |
| File memory (Markdown, lexical) | 0.41 [0.32, 0.51] | 0.29 [0.14, 0.45] | 0.14 [0.00, 0.30] | 25.2 [20.6, 29.2] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.41 [0.32, 0.51] |
| Vector memory (hashing embedder) | 0.46 [0.39, 0.55] | 0.33 [0.14, 0.53] | 0.14 [0.00, 0.30] | 42.1 [38.6, 45.7] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.42 [0.33, 0.52] |
| Vector memory (bge-small-en-v1.5) | 0.52 [0.43, 0.61] | 0.43 [0.21, 0.64] | 0.14 [0.00, 0.30] | 52.9 [49.7, 56.2] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.49 [0.40, 0.59] |
| Graph memory (SQLite, temporal) | 0.41 [0.32, 0.51] | 0.29 [0.14, 0.45] | 0.14 [0.00, 0.30] | 25.7 [20.8, 29.9] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.41 [0.32, 0.51] |

**Oracle write: retrieval with the extractor taken out.** Measured. The extractor is replaced by one that proposes exactly the authored keep snippets, verbatim and without keys, so nothing is superseded. The write policy still applies its filters and deduplication, which is why write recall can fall just short of 1.00. Same budget, reader and bootstrap as the main comparison.

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| File memory (Markdown, lexical) | 0.78 [0.67, 0.87] | 0.00 [0.00, 0.00] | 0.80 [0.64, 0.94] | 23.6 [20.3, 26.6] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.68 [0.59, 0.76] |
| Vector memory (hashing embedder) | 0.89 [0.82, 0.95] | 0.03 [0.00, 0.09] | 0.89 [0.78, 0.97] | 53.0 [50.8, 54.9] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.70 [0.63, 0.77] |
| Vector memory (bge-small-en-v1.5) | 0.96 [0.91, 0.99] | 0.14 [0.05, 0.26] | 0.86 [0.74, 0.95] | 59.1 [58.8, 59.5] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.78 [0.70, 0.85] |
| Graph memory (SQLite, temporal) | 0.78 [0.67, 0.87] | 0.00 [0.00, 0.00] | 0.80 [0.64, 0.94] | 24.1 [20.7, 27.3] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.68 [0.59, 0.76] |

**Forgetting sweep on and off, file memory.** Measured. Rule-based extractor, all scenarios, means only. The last three columns are means per scenario: memories in the store when the probes are asked, memories removed by decay, and consolidation summaries written.

| Days after last session | Forgetting sweep | Answer support | Support: episodic | Tokens injected | Memories kept | Expired | Summaries written |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |
| 1 | off | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |
| 90 | on | 0.51 | 0.11 | 29.9 | 4.8 | 0.8 | 0.0 |
| 90 | off | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |
| 365 | on | 0.50 | 0.05 | 29.4 | 4.7 | 0.9 | 0.0 |
| 365 | off | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |

**The same conditions through the evaluation harness.** Measured. Each condition is one `evals run` of agent-eval-harness 0.1.0 over `evals/suites/memory_scenarios` (20 tasks, one trial each, budget 64). A scenario passes when every one of its probes is supported and none shows a stale value. Success rate carries the harness's Wilson interval. The other columns are means of per-scenario rates with the harness's bootstrap interval, so they differ slightly from the pooled rates in the main comparison.

| Condition | Harness agent | Scenarios passed | Success rate | Answer support | Stale leak | Tokens injected |
| --- | --- | --- | --- | --- | --- | --- |
| No memory | `memory-none` | 0/20 | 0.00 [0.00, 0.16] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| Full history in context | `memory-full-history` | 0/20 | 0.00 [0.00, 0.16] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 362.1 [351.4, 374.4] |
| File memory (Markdown, lexical) | `memory-file` | 4/20 | 0.20 [0.08, 0.42] | 0.61 [0.48, 0.74] | 0.12 [0.02, 0.25] | 31.7 [27.1, 36.2] |
| Vector memory (hashing embedder) | `memory-vector-hash` | 6/20 | 0.30 [0.15, 0.52] | 0.66 [0.54, 0.79] | 0.12 [0.02, 0.25] | 47.3 [43.7, 51.0] |
| Vector memory (bge-small-en-v1.5) | `memory-vector-fastembed` | 7/20 | 0.35 [0.18, 0.57] | 0.71 [0.59, 0.83] | 0.12 [0.02, 0.25] | 54.4 [52.2, 56.3] |
| Graph memory (SQLite, temporal) | `memory-graph` | 5/20 | 0.25 [0.11, 0.47] | 0.62 [0.49, 0.76] | 0.12 [0.02, 0.25] | 32.1 [27.5, 36.8] |
<!-- results:end -->

What the tables say:

- **Supersession works where the extractor sees the correction.** Putting the whole history in context supports every answer and leaks a stale value on every updated probe (stale leak 1.00). Keyed memory cuts that to 0.11 while injecting 9 to 15 percent of the tokens. The oracle-write run, which stores the same sentences without keys, leaks on 0.80 to 0.89 of updated probes: that gap is what supersession buys.
- **The rule-based extractor does not generalise.** Write recall is 0.97 on the eight scenarios the rules were tuned on and 0.48 on the twelve held-out ones, while precision stays at 0.96. Answer support on held-out scenarios is 0.41 to 0.52. Extraction recall, not the back end, limits the main result.
- **Back ends differ in retrieval, and only modestly at this scale.** With extraction taken out, bge vectors support 0.96 of probes and lexical file search 0.78. In the main run the intervals of the four memory conditions overlap.
- **The forgetting defaults cost more than they save here.** Asked 90 days after the last session, episodic support falls from 0.74 to 0.11, with 0.8 memories expired per scenario. Consolidation never fired in the evaluation ("Summaries written" is 0.0 in every row); it is covered by unit tests only.

All tables, including budget and horizon sweeps and per-kind breakdowns, are in [results/summary.md](results/summary.md). Per-scenario results are in [results/scenarios](results/scenarios), and the harness run summaries and `evals diff` reports in [results/harness](results/harness).

### Projected results (not yet measured)

Nothing in this section was produced by a run. No paid API was called in this build.

- **Answer accuracy with a real model.** Not yet run. The measured tables stop at whether the right text reached the context.
- **Model-backed extractor.** `AnthropicExtractor` is implemented and unit tested against a fake HTTP transport. Its write precision, write recall and effect on answer support are not yet run. Projected cost of one pass over the 20 scenarios with `claude-haiku-5-5`: about 0.05 US dollars. Arithmetic: 213 user turns; per call roughly 400 tokens of system prompt, 200 of output schema and 57 of user message (all at 4 characters per token), giving about 140,000 input tokens; an assumed 300 output tokens per call, giving 63,900; priced at 0.10 and 0.50 US dollars per million tokens from the portfolio contract's pricing table, with no cache hits assumed.
- **LongMemEval.** The loader and one-command runner are implemented and tested on a four-item synthetic file in the published format. The benchmark itself was not downloaded and has not been run. To run it: download `longmemeval_s_cleaned.json` from the dataset card and run `uv run agentmem --embedder fastembed bench longmemeval --data longmemeval_s_cleaned.json --condition vector`. The runner reports a substring proxy (`answer_contained`), not the benchmark's judged accuracy.

## Demo

A preference stated in session one changes what a scripted agent says in session two, after the store has been closed and reopened from disk. Captured by `make demo`; the full transcript, with the stored Markdown file, is in [docs/demo.txt](docs/demo.txt).

<!-- demo:begin -->
```text
Scripted agent, file back end, rule-based extractor. No language model is used.

== Session 1, 2026-03-02 ==
user> I live in Lisbon. Please always give distances in kilometres, and keep your answers to one sentence.
agent (with memory)> Noted.
  [write] added (new): User lives in Lisbon.
  [write] added (new): Always give distances in kilometres.
  [write] added (new): Keep answers to one sentence.

== Session 2, 2026-03-20: the store is reopened from disk ==
user> How far is it from Lisbon to Porto?
  [recall] 3 memories, 29 approximate tokens
           - User lives in Lisbon.
           - Always give distances in kilometres.
           - Keep answers to one sentence.
agent (with memory)> Lisbon to Porto is about 313 kilometres by road.
agent (no memory)>   Lisbon to Porto is about 194 miles by road. That is the usual motorway route. Let me know if you want the rail option.

== Session 3, 2026-04-10: the preference is corrected ==
user> Actually, from now on give me distances in miles.
agent (with memory)> Noted.
  [write] superseded (corrected): Give them distances in miles.
user> How far is it from Lisbon to Porto?
  [recall] 3 memories, 28 approximate tokens
           - User lives in Lisbon.
           - Give them distances in miles.
           - Keep answers to one sentence.
agent (with memory)> Lisbon to Porto is about 194 miles by road.
agent (no memory)>   Lisbon to Porto is about 194 miles by road. That is the usual motorway route. Let me know if you want the rail option.
```
<!-- demo:end -->

## Architecture

```mermaid
flowchart LR
    turn[Conversation turn] --> extractor
    subgraph write [Write policy]
        extractor[Extractor<br/>rules or Anthropic] --> privacy[Privacy filter]
        privacy --> durable[Durability filter]
        durable --> resolve[Dedup and supersede]
    end
    resolve --> audited
    query[Query] --> recall[Recall policy<br/>relevance, recency, importance<br/>token budget]
    recall --> audited
    forget[Forget policy<br/>decay, consolidation, hard delete] --> audited
    audited[Audited store] --> log[(Audit log<br/>hash-chained JSONL)]
    audited --> protocol{MemoryStore protocol}
    protocol --> files[(File store<br/>Markdown and front matter)]
    protocol --> vectors[(Vector store<br/>SQLite and embeddings)]
    protocol --> graphdb[(Graph store<br/>SQLite, temporal relations)]
    recall --> context[Context for the prompt]
    cli[agentmem CLI] --> audited
    mcp[MCP server] --> audited
```

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make setup      # uv sync with the embeddings, llm and mcp extras
make check      # ruff, mypy --strict, pytest
make demo       # writes docs/demo.txt
make results    # writes results/summary.json and results/summary.md (several minutes)
```

`make results` downloads the bge-small ONNX model once (about 64 MB, into `.cache/fastembed`). Add `--no-fastembed` to `agentmem eval run` to stay fully offline; `uv run pytest -m "not network"` does the same for the tests.

Use it from the command line:

```bash
uv run agentmem observe "I live in Lisbon. Always give distances in kilometres."
uv run agentmem observe "I moved to Porto."
uv run agentmem list
uv run agentmem recall "Which city does the user live in?" --budget 64
uv run agentmem show <id>          # provenance and history
uv run agentmem audit --verify
uv run agentmem --backend graph observe "I work at Kestrel Labs."   # each back end has its own store
uv run agentmem --backend graph facts                              # add --as-of 2026-01-20 for a past date
uv run agentmem mcp                # MCP server on stdio
```

The file back end keeps memories under `.agentmem/memories/` as Markdown that can be edited by hand; `agentmem doctor` reports anything it had to repair.

Use it as a library:

```python
from datetime import UTC, datetime
from pathlib import Path

from agent_memory.factory import open_store
from agent_memory.memory import MemorySystem
from agent_memory.models import Turn

memory = MemorySystem(open_store("file", Path(".agentmem")))
memory.observe(
    Turn(
        session_id="s1",
        index=0,
        role="user",
        text="I live in Lisbon.",
        timestamp=datetime.now(UTC),
    )
)
print(memory.recall("Where does the user live?", budget_tokens=64).context)
```

Run the conditions through the evaluation harness (needs the sibling `agent-eval-harness` repository checked out next to this one):

```bash
make setup-evals
make harness    # six `evals run` invocations, `evals compare`, three `evals diff` reports
```

One condition by hand:

```bash
uv run evals run --suite evals/suites/memory_scenarios \
  --agent agent_memory.evals_adapter:make_agent --agent-arg condition=vector --agent-arg embedder=fastembed
```

## Design decisions

The full reasoning, with alternatives, is in [DESIGN.md](DESIGN.md). In short:

- **Policies live outside the stores.** Write, recall and forget depend only on an eight-method protocol, so the three back ends are compared under identical policies.
- **One record per key, updated in place.** A corrected value replaces the old one; the old one moves to a short history that search never indexes. A stale value is unreachable by construction, not by a filter.
- **Time said beats time written.** Competing values are ordered by when the user said them, so two sessions writing out of order converge on the same current value. Property tests check this on all three back ends.
- **Precision over recall when writing.** A wrong memory is repeated in every later session. Hedged, ephemeral and trivial statements are dropped; only user turns are a source.
- **Recall is `0.60 relevance + 0.25 recency + 0.15 importance`**, with relevance min-max normalised so one formula serves lexical and cosine scores, standing instructions always considered, a token budget, and deterministic tie-breaking.
- **Forgetting is explicit.** Decay runs only when `sweep()` is called, with an injected clock. Deletion is hard: record, history, embedding and graph relations, verified by scanning the files on disk.
- **The audit log holds identifiers, never content.** It is hash-chained, so edits are detectable.
- **Privacy is enforced at write time.** Credentials, card numbers, government identifiers and bank details are refused before they reach any store, through every entry point.
- **MCP server on the 2026-07-28 revision**, which is stateless: the session is an ordinary tool argument.

## Limitations

- Every measured number uses the rule-based extractor and an extractive reader. No language model was run.
- Write precision and recall are scored against labels written by the scenario author, who also wrote the rules.
- The rule-based extractor misses about half of what is worth keeping in conversations it was not tuned on, and its rewriting into the third person is mechanical: the demo stores "Give them distances in miles."
- The supersession guarantee is per key. A stale value can still surface inside the free text of another memory, or when the extractor misses the correction.
- Twenty short scenarios give wide intervals, and a full transcript of about 360 tokens is small; the token saving grows with conversation length, which was not measured.
- The graph store's temporal queries are implemented and tested, but no probe asks an "as of" question, so the evaluation does not credit them.
- Consolidation was never triggered by the evaluation.
- The privacy filter is pattern-based and will miss what it has no pattern for.
- Token counts are an approximation (4 characters per token).
- File locking uses `fcntl`, so the stores run on macOS and Linux, not Windows.
- The Docker image is defined but was not built in this build.

## Roadmap

- Run the model-backed extractor on the held-out scenarios and report its recall and cost beside the rules.
- Answer the probes with a real model to turn answer support into answer accuracy.
- Run LongMemEval.
- Hybrid lexical and embedding search for the file and graph stores.
- Longer scenarios in which decay and consolidation have work to do, and probes that ask "as of" questions.
- Anchor the audit log's head hash outside the log file.

## Credits and licences

- This repository: MIT, see [LICENSE](LICENSE).
- [fastembed](https://github.com/qdrant/fastembed) (Apache-2.0) runs the embedding model; [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) is downloaded at run time and is not redistributed here.
- [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (MIT) and the [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) (MIT) are optional dependencies.
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (MIT, repository and dataset card): only its file format is used. No benchmark data is included; the test fixture is synthetic.
- Every persona and conversation in `scenarios/` is invented. No real personal data is used anywhere.

Cost of this build: zero API spend.

## Part of a portfolio

This is one of eight repositories that form a single system, with the evaluation harness as
the spine. Each stands alone; cloned side by side, they connect.

| # | Repository | Role |
| --- | --- | --- |
| 1 | [agent-eval-harness](https://github.com/alpeshrocks/agent-eval-harness) | The spine: runs any agent on task suites and scores it with confidence intervals |
| 2 | [coding-agent-from-scratch](https://github.com/alpeshrocks/coding-agent-from-scratch) | Framework-free coding agent: loop, tools, sandbox, compaction |
| 3 | [fpga-toolchain-mcp](https://github.com/alpeshrocks/fpga-toolchain-mcp) | MCP server for lint, simulation, synthesis and place-and-route |
| 4 | [durable-agent-orchestrator](https://github.com/alpeshrocks/durable-agent-orchestrator) | Crash-safe multi-agent workflows with human gates |
| 5 | [pytorch-gpt-tool-calling](https://github.com/alpeshrocks/pytorch-gpt-tool-calling) | Transformer from scratch plus a tool-calling fine-tune |
| 6 | [agentic-rag-ablation-benchmark](https://github.com/alpeshrocks/agentic-rag-ablation-benchmark) | Agentic retrieval with a stage-by-stage ablation |
| 7 | **agent-memory-system** (this repository) | Long-term memory with write, recall and forget policies |
| 8 | [prompt-injection-redteam-guardrails](https://github.com/alpeshrocks/prompt-injection-redteam-guardrails) | Prompt-injection evaluation suite and defence matrix |

Overview, master plan and shared engineering standards: [agentic-ai-portfolio-overview](https://github.com/alpeshrocks/agentic-ai-portfolio-overview).

This repository works on its own: `make setup && make check` needs no sibling. The
connection to the rest of the system is an optional extra that resolves sibling folders,
so clone them into the same parent directory:

```bash
git clone https://github.com/alpeshrocks/agent-eval-harness ../agent-eval-harness
uv sync --extra evals
```

The `integration` workflow does the same on GitHub: it checks the siblings out side by
side and runs the tests that go through the real harness. The interface between the
repositories is frozen in the harness's [CONTRACT.md](https://github.com/alpeshrocks/agent-eval-harness/blob/main/docs/CONTRACT.md).
