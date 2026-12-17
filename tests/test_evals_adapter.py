from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agent_memory.evals_adapter import (
    CHECK,
    INPUT_FILE,
    export_suite,
    grade_scenario,
    make_agent,
    scenario_task,
)
from agent_memory.evaluation.conditions import EvalConfig, run_scenario
from agent_memory.evaluation.scenarios import Scenario, default_scenario_dir, load_scenarios

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "evals" / "suites" / "memory_scenarios"
SCENARIOS = load_scenarios(default_scenario_dir())
S01 = SCENARIOS[0]


def test_the_agent_never_sees_a_gold_label() -> None:
    for scenario in SCENARIOS:
        task = scenario_task(scenario)
        visible = json.loads(task["environment"]["files"][INPUT_FILE])
        assert set(visible) == {"conversation", "questions"}
        assert all(set(question) == {"id", "question"} for question in visible["questions"])
        for session in visible["conversation"]["sessions"]:
            assert all(set(turn) <= {"user", "assistant"} for turn in session["turns"])
        assert task["grader"]["config"]["check"] == CHECK
        graded = task["grader"]["config"]["probes"]
        assert [probe["id"] for probe in graded] == [probe.id for probe in scenario.probes]
        assert task["category"] == scenario.split


def test_committed_suite_matches_the_scenarios(tmp_path: Path) -> None:
    """`agentmem eval suite` regenerates the suite; this fails when someone forgets."""
    fresh = export_suite(SCENARIOS, tmp_path)
    assert len(fresh) == 21
    for path in fresh:
        committed = SUITE / path.relative_to(tmp_path)
        assert committed.read_text() == path.read_text(), f"stale: {committed}"
    assert sorted(p.name for p in (SUITE / "tasks").glob("*.yaml")) == sorted(
        f"{scenario.id}.yaml" for scenario in SCENARIOS
    )
    suite = yaml.safe_load((SUITE / "suite.yaml").read_text())
    assert (suite["name"], suite["trials"]) == ("memory_scenarios", 1)


def test_export_removes_tasks_for_deleted_scenarios(tmp_path: Path) -> None:
    export_suite(SCENARIOS[:2], tmp_path)
    export_suite(SCENARIOS[:1], tmp_path)
    assert [p.name for p in (tmp_path / "tasks").glob("*.yaml")] == [f"{S01.id}.yaml"]


def test_grading_passes_only_when_every_probe_is_clean() -> None:
    specs = [
        {"id": "p1", "kind": "updated", "gold": ["Lisbon"], "stale": ["Porto"]},
        {"id": "p2", "kind": "fact", "gold": ["Biscuit"], "stale": []},
    ]
    clean = {
        "p1": {
            "context": "- User lives in Lisbon.",
            "tokens": 6,
            "answer": "User lives in Lisbon.",
        },
        "p2": {
            "context": "- User's dog is Biscuit.",
            "tokens": 8,
            "answer": "User's dog is Biscuit.",
        },
    }
    graded = grade_scenario(specs, clean, memories=2)
    assert (graded["passed"], graded["score"]) == (True, 1.0)
    assert graded["metrics"] == {
        "answer_support": 1.0,
        "reader_accuracy": 1.0,
        "tokens_injected": 7.0,
        "memories": 2.0,
        "stale_leak": 0.0,
        "updated_fact_accuracy": 1.0,
    }

    leaky = {
        **clean,
        "p1": {
            "context": "- User lives in Lisbon.\n- User lived in Porto.",
            "tokens": 12,
            "answer": "",
        },
    }
    graded = grade_scenario(specs, leaky)
    assert (graded["passed"], graded["score"]) == (False, 0.5)
    assert graded["metrics"]["stale_leak"] == 1.0
    assert graded["metrics"]["answer_support"] == 1.0
    assert graded["details"]["probes"][0] == {
        "id": "p1",
        "kind": "updated",
        "supported": True,
        "stale_leak": True,
        "reader_answer": "",
    }

    missing = grade_scenario(specs, {})
    assert (missing["passed"], missing["score"]) == (False, 0.0)
    assert grade_scenario([], {})["passed"] is False
    no_updates = grade_scenario(specs[1:], clean)
    assert "stale_leak" not in no_updates["metrics"]


def test_agent_arguments_select_the_condition() -> None:
    assert make_agent().name == "memory-file"
    assert make_agent("full_history").name == "memory-full-history"
    assert make_agent("vector", "hash").name == "memory-vector-hash"
    assert (
        make_agent("vector", "fastembed:BAAI/bge-small-en-v1.5").name == "memory-vector-fastembed"
    )
    assert make_agent("graph", "hash").embedder is None
    assert make_agent(budget=128, sweep=False).config == EvalConfig(budget_tokens=128, sweep=False)
    with pytest.raises(ValueError, match="unknown condition"):
        make_agent("telepathy")
    with pytest.raises(ValueError, match="negative"):
        make_agent(budget=-1)


# --- everything below needs the sibling harness -------------------------------------------


def _prepared(scenario: Scenario, workdir: Path) -> object:
    types = pytest.importorskip("agent_evals.types")
    spec = types.Task.model_validate(scenario_task(scenario))
    for name, content in spec.environment.files.items():
        (workdir / name).write_text(content)
    return types.PreparedTask(spec=spec, workdir=workdir, trial=0, seed=0)


@pytest.mark.integration
@pytest.mark.parametrize("condition", ["none", "full_history", "file", "vector", "graph"])
def test_adapter_reproduces_the_built_in_runner(condition: str, tmp_path: Path) -> None:
    types = pytest.importorskip("agent_evals.types")
    from agent_memory.evals_adapter import check_scenario  # noqa: PLC0415

    agent = make_agent(condition)
    assert isinstance(agent, types.Agent)
    task = _prepared(S01, tmp_path)
    trajectory = asyncio.run(agent.run(task))  # type: ignore[arg-type]
    assert isinstance(trajectory, types.Trajectory)
    assert (trajectory.task_id, trajectory.agent, trajectory.stop_reason) == (
        S01.id,
        agent.name,
        "completed",
    )
    assert trajectory.usage.cost_usd == 0.0
    assert [event.kind for event in trajectory.events] == ["tool_call"] * len(S01.probes) + [
        "message"
    ]
    assert set(json.loads(trajectory.final_output)) == {probe.id for probe in S01.probes}

    grade = check_scenario(task, trajectory, task.spec.grader.config)  # type: ignore[arg-type,attr-defined]
    assert isinstance(grade, types.GradeResult)
    expected = run_scenario(S01, condition, EvalConfig(budget_tokens=64))
    probes = expected.probes
    assert grade.metrics["answer_support"] == pytest.approx(
        sum(p.supported for p in probes) / len(probes)
    )
    assert grade.metrics["tokens_injected"] == pytest.approx(
        sum(p.tokens_injected for p in probes) / len(probes), abs=1e-5
    )
    updated = [p for p in probes if p.kind == "updated"]
    assert grade.metrics["stale_leak"] == pytest.approx(
        sum(p.stale_leak for p in updated) / len(updated)
    )
    assert grade.passed == all(p.supported and not p.stale_leak for p in probes)
    assert [d["reader_answer"] for d in grade.details["probes"]] == [
        p.reader_answer for p in probes
    ]


@pytest.mark.integration
def test_suite_runs_through_the_real_evals_cli(tmp_path: Path) -> None:
    pytest.importorskip("agent_evals")
    evals = Path(sys.executable).parent / "evals"
    if not evals.exists():
        pytest.skip("the evals console script is not installed")
    base = [
        str(evals),
        "run",
        "--suite",
        str(SUITE),
        "--agent",
        "agent_memory.evals_adapter:make_agent",
    ]
    tail = ["--filter", "s01*", "--out", str(tmp_path), "--quiet"]
    for condition in ("file", "full_history"):
        done = subprocess.run(
            [*base, "--agent-arg", f"condition={condition}", "--run-id", condition, *tail],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr
    with_memory = json.loads((tmp_path / "file" / "summary.json").read_text())
    transcript = json.loads((tmp_path / "full_history" / "summary.json").read_text())
    assert with_memory["counts"]["completed"] == 1
    assert with_memory["counts"]["errored"] == 0
    assert with_memory["extra_metrics"]["tokens_injected"]["mean"] <= 64
    assert transcript["extra_metrics"]["stale_leak"]["mean"] == 1.0
    assert transcript["extra_metrics"]["tokens_injected"]["mean"] > 64
    assert transcript["counts"]["passed"] == 0
