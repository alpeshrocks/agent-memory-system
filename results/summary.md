# Measured results

Write precision and write recall are scored against the keep labels written by the scenario author, not by independent human judges. Answer support means the gold answer string is present in the injected context; reader accuracy is the extractive reader picking a line that holds it. End-task answer accuracy with a real model: not yet run.

## Main comparison, all scenarios

Measured. Memory-layer metrics with the rule-based extractor and an extractive offline reader; no language model is involved. 20 authored scenarios, 117 probes. Recall budget 64 approximate tokens (4 characters per token). Mean with a 95 percent bootstrap interval over scenarios (2,000 resamples, seed 0).

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No memory | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | n/a | n/a | 0.00 [0.00, 0.00] |
| Full history in context | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 362.8 [351.3, 375.1] | n/a | n/a | 0.68 [0.60, 0.75] |
| File memory (Markdown, lexical) | 0.62 [0.49, 0.74] | 0.54 [0.37, 0.71] | 0.11 [0.03, 0.22] | 31.8 [27.0, 36.2] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.61 [0.48, 0.73] |
| Vector memory (hashing embedder) | 0.67 [0.55, 0.78] | 0.54 [0.35, 0.72] | 0.11 [0.03, 0.22] | 47.3 [43.6, 50.8] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.61 [0.49, 0.72] |
| Vector memory (bge-small-en-v1.5) | 0.72 [0.60, 0.82] | 0.63 [0.44, 0.79] | 0.11 [0.03, 0.22] | 54.4 [52.2, 56.3] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.67 [0.55, 0.77] |
| Graph memory (SQLite, temporal) | 0.62 [0.50, 0.75] | 0.54 [0.37, 0.71] | 0.11 [0.03, 0.22] | 32.2 [27.3, 36.7] | 0.97 [0.93, 1.00] | 0.68 [0.55, 0.79] | 0.61 [0.49, 0.73] |

## Held-out scenarios (written before, and never used for, rule tuning)

Measured. Memory-layer metrics with the rule-based extractor and an extractive offline reader; no language model is involved. 12 authored scenarios, 69 probes. Recall budget 64 approximate tokens (4 characters per token). Mean with a 95 percent bootstrap interval over scenarios (2,000 resamples, seed 0).

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No memory | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | n/a | n/a | 0.00 [0.00, 0.00] |
| Full history in context | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 348.6 [339.7, 357.5] | n/a | n/a | 0.67 [0.57, 0.78] |
| File memory (Markdown, lexical) | 0.41 [0.32, 0.51] | 0.29 [0.14, 0.45] | 0.14 [0.00, 0.30] | 25.2 [20.6, 29.2] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.41 [0.32, 0.51] |
| Vector memory (hashing embedder) | 0.46 [0.39, 0.55] | 0.33 [0.14, 0.53] | 0.14 [0.00, 0.30] | 42.1 [38.6, 45.7] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.42 [0.33, 0.52] |
| Vector memory (bge-small-en-v1.5) | 0.52 [0.43, 0.61] | 0.43 [0.21, 0.64] | 0.14 [0.00, 0.30] | 52.9 [49.7, 56.2] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.49 [0.40, 0.59] |
| Graph memory (SQLite, temporal) | 0.41 [0.32, 0.51] | 0.29 [0.14, 0.45] | 0.14 [0.00, 0.30] | 25.7 [20.8, 29.9] | 0.96 [0.89, 1.00] | 0.48 [0.39, 0.57] | 0.41 [0.32, 0.51] |

## Development scenarios (used to tune the extraction rules; optimistic)

Measured. Memory-layer metrics with the rule-based extractor and an extractive offline reader; no language model is involved. 8 authored scenarios, 48 probes. Recall budget 64 approximate tokens (4 characters per token). Mean with a 95 percent bootstrap interval over scenarios (2,000 resamples, seed 0).

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No memory | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | n/a | n/a | 0.00 [0.00, 0.00] |
| Full history in context | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 383.2 [368.2, 404.4] | n/a | n/a | 0.69 [0.58, 0.79] |
| File memory (Markdown, lexical) | 0.92 [0.81, 0.98] | 0.93 [0.81, 1.00] | 0.07 [0.00, 0.19] | 41.2 [37.4, 44.9] | 0.97 [0.94, 1.00] | 0.97 [0.93, 1.00] | 0.90 [0.81, 0.96] |
| Vector memory (hashing embedder) | 0.96 [0.88, 1.00] | 0.86 [0.67, 1.00] | 0.07 [0.00, 0.19] | 54.8 [51.8, 56.9] | 0.97 [0.94, 1.00] | 0.97 [0.93, 1.00] | 0.88 [0.75, 0.98] |
| Vector memory (bge-small-en-v1.5) | 1.00 [1.00, 1.00] | 0.93 [0.81, 1.00] | 0.07 [0.00, 0.19] | 56.5 [55.5, 57.8] | 0.97 [0.94, 1.00] | 0.97 [0.93, 1.00] | 0.92 [0.85, 0.96] |
| Graph memory (SQLite, temporal) | 0.94 [0.83, 1.00] | 0.93 [0.81, 1.00] | 0.07 [0.00, 0.19] | 41.5 [37.5, 45.2] | 0.97 [0.94, 1.00] | 0.97 [0.93, 1.00] | 0.90 [0.81, 0.98] |

## Answer support by probe kind, all scenarios

Measured. Same run as the main comparison; means only.

| Condition | Support: fact | Support: updated | Support: preference | Support: episodic |
| --- | --- | --- | --- | --- |
| No memory | 0.00 | 0.00 | 0.00 | 0.00 |
| Full history in context | 1.00 | 1.00 | 1.00 | 1.00 |
| File memory (Markdown, lexical) | 0.49 | 0.57 | 0.77 | 0.74 |
| Vector memory (hashing embedder) | 0.62 | 0.57 | 0.77 | 0.79 |
| Vector memory (bge-small-en-v1.5) | 0.68 | 0.66 | 0.77 | 0.84 |
| Graph memory (SQLite, temporal) | 0.51 | 0.57 | 0.77 | 0.74 |

## Oracle write: retrieval with the extractor taken out

Measured. The extractor is replaced by one that proposes exactly the authored keep snippets, verbatim and without keys, so nothing is superseded. The write policy still applies its filters and deduplication, which is why write recall can fall just short of 1.00. Same budget, reader and bootstrap as the main comparison.

| Condition | Answer support | Updated-fact accuracy | Stale leak | Tokens injected | Write precision | Write recall | Reader accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| File memory (Markdown, lexical) | 0.78 [0.67, 0.87] | 0.00 [0.00, 0.00] | 0.80 [0.64, 0.94] | 23.6 [20.3, 26.6] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.68 [0.59, 0.76] |
| Vector memory (hashing embedder) | 0.89 [0.82, 0.95] | 0.03 [0.00, 0.09] | 0.89 [0.78, 0.97] | 53.0 [50.8, 54.9] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.70 [0.63, 0.77] |
| Vector memory (bge-small-en-v1.5) | 0.96 [0.91, 0.99] | 0.14 [0.05, 0.26] | 0.86 [0.74, 0.95] | 59.1 [58.8, 59.5] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.78 [0.70, 0.85] |
| Graph memory (SQLite, temporal) | 0.78 [0.67, 0.87] | 0.00 [0.00, 0.00] | 0.80 [0.64, 0.94] | 24.1 [20.7, 27.3] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.68 [0.59, 0.76] |

## Answer support by recall budget (approximate tokens)

Measured. Rule-based extractor, all scenarios, means only.

| Condition | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| File memory (Markdown, lexical) | 0.21 | 0.61 | 0.62 | 0.62 | 0.62 |
| Vector memory (hashing embedder) | 0.22 | 0.64 | 0.67 | 0.67 | 0.67 |
| Vector memory (bge-small-en-v1.5) | 0.21 | 0.67 | 0.72 | 0.72 | 0.72 |
| Graph memory (SQLite, temporal) | 0.21 | 0.62 | 0.62 | 0.62 | 0.62 |

Tokens actually injected at each budget:

| Condition | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| File memory (Markdown, lexical) | 6.0 | 22.3 | 31.8 | 33.0 | 33.0 |
| Vector memory (hashing embedder) | 10.0 | 24.4 | 47.3 | 53.0 | 53.0 |
| Vector memory (bge-small-en-v1.5) | 11.6 | 26.4 | 54.4 | 74.1 | 74.1 |
| Graph memory (SQLite, temporal) | 6.5 | 22.5 | 32.2 | 33.6 | 33.6 |

## Answer support by days between the last session and the probes

Measured. Rule-based extractor, all scenarios, forgetting sweep on, means only. The second table is the same run restricted to episodic probes.

| Condition | 1 | 30 | 90 | 180 | 365 |
| --- | --- | --- | --- | --- | --- |
| File memory (Markdown, lexical) | 0.62 | 0.62 | 0.51 | 0.50 | 0.50 |
| Vector memory (hashing embedder) | 0.67 | 0.67 | 0.56 | 0.55 | 0.55 |
| Vector memory (bge-small-en-v1.5) | 0.72 | 0.72 | 0.59 | 0.58 | 0.58 |
| Graph memory (SQLite, temporal) | 0.62 | 0.62 | 0.52 | 0.51 | 0.51 |

| Condition | 1 | 30 | 90 | 180 | 365 |
| --- | --- | --- | --- | --- | --- |
| File memory (Markdown, lexical) | 0.74 | 0.74 | 0.11 | 0.05 | 0.05 |
| Vector memory (hashing embedder) | 0.79 | 0.79 | 0.11 | 0.05 | 0.05 |
| Vector memory (bge-small-en-v1.5) | 0.84 | 0.84 | 0.11 | 0.05 | 0.05 |
| Graph memory (SQLite, temporal) | 0.74 | 0.74 | 0.11 | 0.05 | 0.05 |

## Forgetting sweep on and off

Measured. Rule-based extractor, all scenarios, means only. The last three columns are means per scenario: memories in the store when the probes are asked, memories removed by decay, and consolidation summaries written.

File memory (Markdown, lexical):

| Days after last session | Forgetting sweep | Answer support | Support: episodic | Tokens injected | Memories kept | Expired | Summaries written |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |
| 1 | off | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |
| 90 | on | 0.51 | 0.11 | 29.9 | 4.8 | 0.8 | 0.0 |
| 90 | off | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |
| 365 | on | 0.50 | 0.05 | 29.4 | 4.7 | 0.9 | 0.0 |
| 365 | off | 0.62 | 0.74 | 31.8 | 5.5 | 0.0 | 0.0 |

Vector memory (hashing embedder):

| Days after last session | Forgetting sweep | Answer support | Support: episodic | Tokens injected | Memories kept | Expired | Summaries written |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on | 0.67 | 0.79 | 47.3 | 5.5 | 0.0 | 0.0 |
| 1 | off | 0.67 | 0.79 | 47.3 | 5.5 | 0.0 | 0.0 |
| 90 | on | 0.56 | 0.11 | 40.3 | 4.8 | 0.8 | 0.0 |
| 90 | off | 0.67 | 0.79 | 47.2 | 5.5 | 0.0 | 0.0 |
| 365 | on | 0.55 | 0.05 | 39.9 | 4.7 | 0.9 | 0.0 |
| 365 | off | 0.67 | 0.79 | 47.3 | 5.5 | 0.0 | 0.0 |

Vector memory (bge-small-en-v1.5):

| Days after last session | Forgetting sweep | Answer support | Support: episodic | Tokens injected | Memories kept | Expired | Summaries written |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on | 0.72 | 0.84 | 54.4 | 5.5 | 0.0 | 0.0 |
| 1 | off | 0.72 | 0.84 | 54.4 | 5.5 | 0.0 | 0.0 |
| 90 | on | 0.59 | 0.11 | 50.7 | 4.8 | 0.8 | 0.0 |
| 90 | off | 0.72 | 0.84 | 54.4 | 5.5 | 0.0 | 0.0 |
| 365 | on | 0.58 | 0.05 | 50.2 | 4.7 | 0.9 | 0.0 |
| 365 | off | 0.72 | 0.84 | 54.6 | 5.5 | 0.0 | 0.0 |

Graph memory (SQLite, temporal):

| Days after last session | Forgetting sweep | Answer support | Support: episodic | Tokens injected | Memories kept | Expired | Summaries written |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on | 0.62 | 0.74 | 32.2 | 5.5 | 0.0 | 0.0 |
| 1 | off | 0.62 | 0.74 | 32.2 | 5.5 | 0.0 | 0.0 |
| 90 | on | 0.52 | 0.11 | 30.0 | 4.8 | 0.8 | 0.0 |
| 90 | off | 0.62 | 0.74 | 32.2 | 5.5 | 0.0 | 0.0 |
| 365 | on | 0.51 | 0.05 | 29.7 | 4.7 | 0.9 | 0.0 |
| 365 | off | 0.62 | 0.74 | 32.2 | 5.5 | 0.0 | 0.0 |

## The same conditions through the evaluation harness

Measured. Each condition is one `evals run` of agent-eval-harness 0.1.0 over `evals/suites/memory_scenarios` (20 tasks, one trial each, budget 64). A scenario passes when every one of its probes is supported and none shows a stale value. Success rate carries the harness's Wilson interval. The other columns are means of per-scenario rates with the harness's bootstrap interval, so they differ slightly from the pooled rates in the main comparison.

| Condition | Harness agent | Scenarios passed | Success rate | Answer support | Stale leak | Tokens injected |
| --- | --- | --- | --- | --- | --- | --- |
| No memory | `memory-none` | 0/20 | 0.00 [0.00, 0.16] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| Full history in context | `memory-full-history` | 0/20 | 0.00 [0.00, 0.16] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 362.1 [351.4, 374.4] |
| File memory (Markdown, lexical) | `memory-file` | 4/20 | 0.20 [0.08, 0.42] | 0.61 [0.48, 0.74] | 0.12 [0.02, 0.25] | 31.7 [27.1, 36.2] |
| Vector memory (hashing embedder) | `memory-vector-hash` | 6/20 | 0.30 [0.15, 0.52] | 0.66 [0.54, 0.79] | 0.12 [0.02, 0.25] | 47.3 [43.7, 51.0] |
| Vector memory (bge-small-en-v1.5) | `memory-vector-fastembed` | 7/20 | 0.35 [0.18, 0.57] | 0.71 [0.59, 0.83] | 0.12 [0.02, 0.25] | 54.4 [52.2, 56.3] |
| Graph memory (SQLite, temporal) | `memory-graph` | 5/20 | 0.25 [0.11, 0.47] | 0.62 [0.49, 0.76] | 0.12 [0.02, 0.25] | 32.1 [27.5, 36.8] |
