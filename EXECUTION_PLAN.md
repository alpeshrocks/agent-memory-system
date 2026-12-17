# Execution plan

Status values: `done`, `partial` (with the reason), `not done` (with the reason).
The status column is updated at the end of the build from what actually exists.

## Milestones

| # | Milestone | Deliverables | Verification command | Status |
| --- | --- | --- | --- | --- |
| 1 | Specification | `SPEC.md`, this plan | read the files | done |
| 2 | Scaffold | `pyproject.toml`, lock file, ruff, mypy and pytest configuration, Makefile, CI workflow, Dockerfile, pre-commit, licence | `make setup && make check` | partial: everything is in place and `make check` passes; the Docker image is defined but was not built, because no Docker daemon was available in this build |
| 3 | Data model and store protocol | `models.py`, `clock.py`, `tokens.py`, `textutil.py`, `stores/base.py` | `uv run pytest tests/test_textutil.py tests/test_store_contract.py` | done (verified by `tests/test_textutil.py` and `tests/test_store_contract.py`; there is no separate `test_models.py`) |
| 4 | File back end | Markdown files with front matter, tolerant parser, lexical search, file locking | `uv run pytest tests/test_file_store.py` | done |
| 5 | Vector back end | SQLite store, hashing embedder, `fastembed` embedder | `uv run pytest tests/test_vector_store.py` | done (embedder tests live in `tests/test_vector_store.py`; the `fastembed` test is marked `network`) |
| 6 | Write policy | Rule-based extractor, durability filter, deduplication, supersession, provenance | `uv run pytest tests/test_extract_rules.py tests/test_write_policy.py` | done |
| 7 | Model-backed extractor | Anthropic SDK extractor with structured output, tested with a fake transport | `uv run pytest tests/test_llm_extractor.py` | done as code and tests (`tests/test_llm_extractor.py`); never run against the real API |
| 8 | Recall policy | Weighted scoring, token budget, deterministic ties | `uv run pytest tests/test_recall.py` | done |
| 9 | Forget policy | Decay, hard deletion, consolidation with a summariser | `uv run pytest tests/test_forget.py` | done; consolidation is covered by unit tests only, the evaluation never triggered it |
| 10 | Audit log and command line | Hash-chained log, `agentmem` commands | `uv run pytest tests/test_audit.py tests/test_cli.py` | done |
| 11 | Supersession invariant | Property tests across every back end | `uv run pytest tests/test_supersede_properties.py` | done |
| 12 | Stretch: graph back end | Entities, relations, validity intervals, "as of" queries | `uv run pytest tests/test_graph_store.py` | done |
| 13 | Stretch: privacy filter | Category detectors enforced at write time | `uv run pytest tests/test_privacy.py` | done |
| 14 | Stretch: concurrency | Optimistic versions, two real processes | `uv run pytest tests/test_concurrency.py` | done |
| 15 | Stretch: MCP server | Tools over the official SDK, in-process and stdio client tests | `uv run pytest tests/test_mcp_server.py` | done; tested in process and over stdio with the SDK's client, not with a third-party host |
| 16 | Scenarios and evaluation | 20 scenarios, conditions, metrics, bootstrap, report | `make results` | done |
| 17 | Public benchmark runner | LongMemEval loader and runner, synthetic fixture | `uv run pytest tests/test_longmemeval.py` | done as code and tests on a synthetic fixture; the benchmark itself is not yet run |
| 18 | Demo | Scripted two-session agent, transcript | `make demo` | done |
| 19 | Documentation | `README.md`, `DESIGN.md` from measured artefacts | `uv run pytest tests/test_readme_numbers.py` | done |
| 20 | Harness integration | Adapter, suite, one `evals run` invocation per condition, `evals diff` | `make harness` | done: six `evals run` invocations (the four conditions, with two embedders for vector, plus graph), `evals compare` and three `evals diff` reports under `results/harness/` |

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| The rule-based extractor is tuned on the same scenarios it is scored on, which would make write precision meaningless. | Scenarios are split into a development set and a held-out set before any tuning. Rules are tuned on the development set only and both sets are reported separately. |
| The local embedding model cannot be downloaded. | The hashing embedder runs every condition offline. The `fastembed` path is tested behind a `network` marker and the table states which embedder produced each row. |
| The MCP Python SDK changed between major versions. | Verify the installed version by introspection and by the published documentation before writing the server; record what was verified in `DESIGN.md`. |
| The harness is not ready or differs from the contract. | Adapter imports are guarded; integration tests are marked `integration`; integration is the last milestone and is reported plainly if it cannot run. |
| File locking differs across platforms. | Locking uses `fcntl.flock`, which covers macOS and Linux, the two platforms of the build and the container. Windows is listed as a limitation. |
| A substring metric over-credits long contexts. | Report tokens injected next to every support figure and report stale-leak separately, so the full-history condition cannot look better than it is. |
| Shared machine. | Thread caps for ONNX Runtime; property tests use bounded example counts; pytest runs without xdist. |
