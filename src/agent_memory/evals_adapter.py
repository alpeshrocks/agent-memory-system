"""Adapter for the sibling `agent-eval-harness` repository (contract version 1).

Three things live here:

* `export_suite` writes the authored scenarios as a harness suite. Each task
  carries the conversation with every gold label removed in its environment, and
  the gold answers in the grader configuration, where the agent cannot read them.
* `make_agent` is the agent factory. Its arguments select the condition, so the
  conditions under comparison are separate `evals run` invocations that
  `evals diff` can compare.
* `check_scenario` is the custom programmatic check.

The harness is an optional dependency. Everything that needs it imports it at
call time, so the rest of the package works without the sibling checkout.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from agent_memory.embedding import Embedder, make_embedder
from agent_memory.evaluation.conditions import CONDITIONS, EvalConfig, answer_questions
from agent_memory.evaluation.metrics import grade_probe
from agent_memory.evaluation.scenarios import Conversation, Probe, Scenario

if TYPE_CHECKING:
    from agent_evals.types import GradeResult, PreparedTask, Trajectory

SUITE_NAME = "memory_scenarios"
INPUT_FILE = "conversation.json"
CHECK = "agent_memory.evals_adapter:check_scenario"
INSTRUCTION = (
    f"`{INPUT_FILE}` holds a multi-session conversation with one user and a list of "
    "questions asked after the last session. Replay the sessions through the memory "
    "system, then answer every question using only what memory returns."
)
SUITE_DESCRIPTION = (
    "Twenty authored multi-session scenarios. The agent replays the sessions through a "
    "memory condition and answers the probes; the check scores what was injected against "
    "gold answers and stale values. Deterministic and offline: one trial is enough."
)


class HarnessMissingError(ImportError):
    """The sibling evaluation harness is not installed."""


def _harness() -> Any:
    try:
        import agent_evals.types as harness_types  # noqa: PLC0415 - optional dependency
    except ImportError as error:
        raise HarnessMissingError(
            "agent-eval-harness is not installed; run `uv sync --extra evals` with the "
            "sibling repository checked out next to this one"
        ) from error
    return harness_types


def scenario_task(scenario: Scenario) -> dict[str, Any]:
    """One harness task for one scenario. Gold labels go to the grader only."""
    visible = {
        "conversation": scenario.unlabelled().model_dump(mode="json", exclude_defaults=True),
        "questions": [{"id": probe.id, "question": probe.question} for probe in scenario.probes],
    }
    return {
        "id": scenario.id,
        "category": scenario.split,
        "instruction": INSTRUCTION,
        "environment": {"files": {INPUT_FILE: json.dumps(visible, indent=2) + "\n"}},
        "grader": {
            "type": "programmatic",
            "config": {
                "check": CHECK,
                "probes": [
                    {"id": p.id, "kind": p.kind, "gold": p.gold, "stale": p.stale}
                    for p in scenario.probes
                ],
            },
        },
        "metadata": {"persona": scenario.persona, "sessions": len(scenario.sessions)},
    }


class _BlockDumper(yaml.SafeDumper):
    """Multi-line strings as literal blocks, so the embedded conversation stays readable."""


def _represent_text(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_BlockDumper.add_representer(str, _represent_text)


def _dump(payload: dict[str, Any]) -> str:
    return yaml.dump(payload, Dumper=_BlockDumper, sort_keys=False, width=100, allow_unicode=True)


def export_suite(scenarios: Sequence[Scenario], suite_dir: Path) -> list[Path]:
    """Write `suite.yaml` and one task file per scenario. Returns the files written."""
    tasks_dir = suite_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    suite = {
        "name": SUITE_NAME,
        "description": SUITE_DESCRIPTION,
        "budget": {"max_steps": 64, "max_tokens": 200000, "max_seconds": 120},
        "trials": 1,
    }
    written = [suite_dir / "suite.yaml"]
    written[0].write_text(_dump(suite), encoding="utf-8")
    for scenario in scenarios:
        path = tasks_dir / f"{scenario.id}.yaml"
        path.write_text(_dump(scenario_task(scenario)), encoding="utf-8")
        written.append(path)
    expected = {path.name for path in written[1:]}
    for stray in tasks_dir.glob("*.yaml"):
        if stray.name not in expected:
            stray.unlink()
    return written


class MemoryScenarioAgent:
    """Replays a scenario through one memory condition and answers its probes.

    The answering step is the extractive offline reader, so a run needs no model
    and no network, and `Usage` stays at zero.
    """

    def __init__(
        self,
        condition: str = "file",
        embedder: str = "hash",
        budget: int = 64,
        sweep: bool = True,
        probe_delay_days: int = 1,
    ) -> None:
        if condition not in CONDITIONS:
            raise ValueError(
                f"unknown condition {condition!r}; choose from {', '.join(CONDITIONS)}"
            )
        if budget < 0:
            raise ValueError("budget must not be negative")
        self.condition = condition
        self.embedder = embedder if condition == "vector" else None
        self.config = EvalConfig(
            budget_tokens=budget, sweep=sweep, probe_delay_days=probe_delay_days
        )
        suffix = f"-{embedder.split(':', maxsplit=1)[0]}" if self.embedder else ""
        self.name = f"memory-{condition.replace('_', '-')}{suffix}"
        self._loaded: Embedder | None = None
        # Trials are short and the embedding model is shared, so they run one at a time.
        self._lock = threading.Lock()

    def _embedder(self) -> Embedder | str:
        if self.embedder is None:
            return "hash"
        if self._loaded is None:
            self._loaded = make_embedder(self.embedder)
        return self._loaded

    async def run(self, task: PreparedTask) -> Trajectory:
        return await asyncio.to_thread(self._run, task)

    def _run(self, task: PreparedTask) -> Trajectory:
        harness = _harness()
        started = time.time()
        payload = json.loads((task.workdir / INPUT_FILE).read_text(encoding="utf-8"))
        conversation = Conversation.model_validate(payload["conversation"])
        questions = payload["questions"]
        with self._lock:
            replayed = answer_questions(
                conversation,
                [item["question"] for item in questions],
                self.condition,
                self.config,
                self._embedder(),
            )
        events = []
        probes: dict[str, dict[str, Any]] = {}
        for step, (item, answer) in enumerate(zip(questions, replayed.answers, strict=True)):
            probes[item["id"]] = {
                "context": answer.context,
                "tokens": answer.tokens,
                "answer": answer.text,
            }
            events.append(
                harness.Event(
                    kind="tool_call",
                    step=step,
                    started_at=started,
                    tool="memory_recall",
                    arguments={
                        "query": item["question"],
                        "budget_tokens": self.config.budget_tokens,
                    },
                    result=answer.context,
                )
            )
        answers = {identifier: probe["answer"] for identifier, probe in probes.items()}
        events.append(
            harness.Event(
                kind="message",
                step=len(questions),
                started_at=started,
                latency_ms=(time.time() - started) * 1000.0,
                role="assistant",
                content=json.dumps(answers, indent=2),
            )
        )
        trajectory: Trajectory = harness.Trajectory(
            task_id=task.spec.id,
            agent=self.name,
            model=None,
            events=events,
            final_output=json.dumps(answers, sort_keys=True),
            stop_reason="completed",
            metadata={
                "condition": self.condition,
                "embedder": self.embedder,
                "budget_tokens": self.config.budget_tokens,
                "memories": replayed.memories,
                "probes": probes,
            },
        )
        return trajectory


def make_agent(
    condition: str = "file",
    embedder: str = "hash",
    budget: int = 64,
    sweep: bool = True,
    probe_delay_days: int = 1,
) -> MemoryScenarioAgent:
    """Agent factory for `evals run --agent agent_memory.evals_adapter:make_agent`."""
    return MemoryScenarioAgent(condition, embedder, budget, sweep, probe_delay_days)


def grade_scenario(
    specs: Sequence[dict[str, Any]], offered: dict[str, dict[str, Any]], memories: float = 0.0
) -> dict[str, Any]:
    """Score what the agent injected for each probe. Pure: no harness types involved."""
    results = []
    for spec in specs:
        probe = Probe(id=spec["id"], kind=spec["kind"], question="-", gold=spec["gold"])
        probe = probe.model_copy(update={"stale": list(spec.get("stale", []))})
        given = offered.get(probe.id, {})
        results.append(
            grade_probe(
                probe,
                str(given.get("context", "")),
                int(given.get("tokens", 0)),
                str(given.get("answer", "")),
            )
        )
    clean = [r.supported and not r.stale_leak for r in results]
    updated = [r for r in results if r.kind == "updated"]
    total = len(results) or 1
    metrics = {
        "answer_support": sum(r.supported for r in results) / total,
        "reader_accuracy": sum(r.reader_correct for r in results) / total,
        "tokens_injected": sum(r.tokens_injected for r in results) / total,
        "memories": float(memories),
    }
    if updated:
        metrics["stale_leak"] = sum(r.stale_leak for r in updated) / len(updated)
        metrics["updated_fact_accuracy"] = sum(bool(r.updated_correct) for r in updated) / len(
            updated
        )
    return {
        "passed": bool(results) and all(clean),
        "score": sum(clean) / total,
        "metrics": {name: round(value, 6) for name, value in metrics.items()},
        "details": {
            "probes": [
                {
                    "id": r.probe_id,
                    "kind": r.kind,
                    "supported": r.supported,
                    "stale_leak": r.stale_leak,
                    "reader_answer": r.reader_answer,
                }
                for r in results
            ]
        },
    }


def check_scenario(
    task: PreparedTask, trajectory: Trajectory, config: dict[str, Any]
) -> GradeResult:
    """Custom check. A scenario passes when every probe's gold answer is in the
    injected context and no stale value is; `score` is the fraction of probes
    for which that holds. The other figures travel in `metrics`."""
    harness = _harness()
    graded = grade_scenario(
        config.get("probes", []),
        trajectory.metadata.get("probes", {}),
        float(trajectory.metadata.get("memories", 0)),
    )
    result: GradeResult = harness.GradeResult(**graded)
    return result
