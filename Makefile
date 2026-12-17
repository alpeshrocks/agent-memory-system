# Thread caps keep the ONNX embedding model polite on a shared machine.
export OMP_NUM_THREADS ?= 2
export TOKENIZERS_PARALLELISM ?= false

EXTRAS := --extra embeddings --extra llm --extra mcp
SUITE := evals/suites/memory_scenarios
AGENT := agent_memory.evals_adapter:make_agent
RUNS := runs/harness
HARNESS := results/harness

.PHONY: setup setup-evals lint format typecheck test check results report demo suite harness docker-build clean

setup:  ## install everything except the sibling evaluation harness
	uv sync $(EXTRAS)

setup-evals:  ## also install ../agent-eval-harness (must be checked out next to this repository)
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check . --fix
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

results:  ## every measured table in the README: results/summary.json, results/summary.md
	uv run agentmem eval run --out results

report:  ## re-render results/summary.md from the JSON artefacts
	uv run agentmem eval report --out results

demo:  ## two-session preference demo, captured to docs/demo.txt
	uv run agentmem demo --out docs/demo.txt

suite:  ## regenerate the evaluation-harness suite from scenarios/
	uv run agentmem eval suite --suite-dir $(SUITE)

harness: suite  ## the conditions as separate `evals run` invocations, compared with `evals diff`
	rm -rf $(RUNS) && mkdir -p $(HARNESS)
	uv run evals validate --suite $(SUITE)
	uv run evals run --suite $(SUITE) --agent $(AGENT) --agent-arg condition=none --run-id none --out $(RUNS) --quiet
	uv run evals run --suite $(SUITE) --agent $(AGENT) --agent-arg condition=full_history --run-id full_history --out $(RUNS) --quiet
	uv run evals run --suite $(SUITE) --agent $(AGENT) --agent-arg condition=file --run-id file --out $(RUNS) --quiet
	uv run evals run --suite $(SUITE) --agent $(AGENT) --agent-arg condition=vector --agent-arg embedder=hash --run-id vector_hash --out $(RUNS) --quiet
	uv run evals run --suite $(SUITE) --agent $(AGENT) --agent-arg condition=vector --agent-arg embedder=fastembed --run-id vector_bge --out $(RUNS) --quiet --workers 1
	uv run evals run --suite $(SUITE) --agent $(AGENT) --agent-arg condition=graph --run-id graph --out $(RUNS) --quiet
	for run in none full_history file vector_hash vector_bge graph; do \
		mkdir -p $(HARNESS)/$$run && cp $(RUNS)/$$run/summary.json $(RUNS)/$$run/run.json $(HARNESS)/$$run/ ; \
	done
	uv run evals compare $(RUNS)/none $(RUNS)/full_history $(RUNS)/file $(RUNS)/vector_hash $(RUNS)/vector_bge $(RUNS)/graph --out $(HARNESS)/compare.md
	uv run evals diff $(RUNS)/full_history $(RUNS)/file --out $(HARNESS)/diff_full_history_vs_file.md
	uv run evals diff $(RUNS)/file $(RUNS)/vector_bge --out $(HARNESS)/diff_file_vs_vector_bge.md
	uv run evals diff $(RUNS)/file $(RUNS)/graph --out $(HARNESS)/diff_file_vs_graph.md
	uv run agentmem eval report --out results > /dev/null

docker-build:
	docker build -t agent-memory-system .

clean:
	rm -rf .mypy_cache .pytest_cache .ruff_cache .hypothesis runs
