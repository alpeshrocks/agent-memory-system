from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agent_memory.evaluation.conditions import (
    CONDITIONS,
    EvalConfig,
    GoldSnippetExtractor,
    render_history,
    run_scenario,
)
from agent_memory.evaluation.metrics import (
    METRICS,
    ProbeResult,
    ScenarioResult,
    WriteScore,
    bootstrap_ratio,
    grade_probe,
    summarise,
)
from agent_memory.evaluation.reader import ExtractiveReader
from agent_memory.evaluation.report import render_report
from agent_memory.evaluation.runner import Arm, default_arms, run_comparison
from agent_memory.evaluation.scenarios import (
    Probe,
    Scenario,
    default_scenario_dir,
    load_scenarios,
)
from agent_memory.textutil import contains_phrase

SCENARIOS = load_scenarios(default_scenario_dir())
BY_ID = {scenario.id: scenario for scenario in SCENARIOS}
S01 = BY_ID["s01_relocating_engineer"]


def test_the_suite_is_twenty_scenarios_with_a_held_out_split() -> None:
    assert len(SCENARIOS) == 20
    assert sum(1 for s in SCENARIOS if s.split == "dev") == 8
    assert sum(1 for s in SCENARIOS if s.split == "heldout") == 12
    assert all(len(s.sessions) >= 2 for s in SCENARIOS)
    kinds = {probe.kind for s in SCENARIOS for probe in s.probes}
    assert kinds == {"fact", "updated", "preference", "episodic"}


def test_every_gold_and_stale_value_is_grounded_in_what_the_user_said() -> None:
    for scenario in SCENARIOS:
        said = " ".join(t.text for s in scenario.sessions for t in s.turns if t.role == "user")
        for probe in scenario.probes:
            assert all(contains_phrase(said, value) for value in [*probe.gold, *probe.stale])
            if probe.kind == "updated":
                assert probe.stale, f"{scenario.id}/{probe.id} has no stale value"
        for session in scenario.sessions:
            for turn in session.turns:
                assert all(snippet in turn.text for snippet in turn.durable)


def test_scenario_validation_rejects_ungrounded_labels() -> None:
    raw = yaml.safe_load((default_scenario_dir() / "s01_relocating_engineer.yaml").read_text())
    broken = json.loads(json.dumps(raw))
    broken["probes"][0]["gold"] = ["Reykjavik"]
    with pytest.raises(ValidationError):
        Scenario.model_validate(broken)
    broken = json.loads(json.dumps(raw))
    broken["sessions"][0]["turns"][0]["durable"] = ["a sentence the user never said"]
    with pytest.raises(ValidationError):
        Scenario.model_validate(broken)
    broken = json.loads(json.dumps(raw))
    broken["sessions"][0]["turns"][0]["assistant"] = "both speakers"
    with pytest.raises(ValidationError):
        Scenario.model_validate(broken)


def test_probe_grading() -> None:
    probe = Probe(id="p", kind="updated", question="City?", gold=["Lisbon"], stale=["Porto"])
    good = grade_probe(
        probe, "Known about the user:\n- User lives in Lisbon.", 9, "User lives in Lisbon."
    )
    assert (good.supported, good.stale_leak, good.updated_correct, good.reader_correct) == (
        True,
        False,
        True,
        True,
    )
    both = grade_probe(
        probe, "- User lives in Lisbon.\n- User lived in Porto.", 12, "User lived in Porto."
    )
    assert (both.supported, both.stale_leak, both.updated_correct, both.reader_correct) == (
        True,
        True,
        False,
        False,
    )
    empty = grade_probe(probe, "", 0, "")
    assert (empty.supported, empty.updated_correct) == (False, False)
    fact = Probe(id="q", kind="fact", question="Dog?", gold=["Biscuit"])
    assert grade_probe(fact, "- User's dog is Biscuit.", 5, "").updated_correct is None


def test_reader_picks_the_best_matching_line() -> None:
    reader = ExtractiveReader()
    context = "Known about the user:\n- User lives in Lisbon.\n- User's dog is Biscuit."
    assert (
        reader.answer("What is the name of the user's dog?", context).text
        == "User's dog is Biscuit."
    )
    assert reader.answer("anything", "").text == ""
    tied = "- User lives in Lisbon.\n- User lives in Porto."
    assert reader.answer("Where does the user live?", tied).text == "User lives in Lisbon."
    assert (
        reader.answer("Where does the user live?", tied, prefer_last=True).text
        == "User lives in Porto."
    )


def _result(scenario: str, supported: list[bool]) -> ScenarioResult:
    probes = [
        ProbeResult(
            probe_id=f"p{i}", kind="fact", tokens_injected=10, supported=ok, stale_leak=False
        )
        for i, ok in enumerate(supported)
    ]
    return ScenarioResult(scenario_id=scenario, split="dev", condition="file", probes=probes)


def test_bootstrap_is_seeded_clustered_and_bounded() -> None:
    results = [
        _result("a", [True, True]),
        _result("b", [True, False]),
        _result("c", [False, False, False]),
    ]
    ratio = METRICS["answer_support"]
    first = bootstrap_ratio(results, ratio)
    assert first is not None
    assert first == bootstrap_ratio(results, ratio)
    assert first.mean == pytest.approx(3 / 7)
    assert 0.0 <= first.ci_low <= first.mean <= first.ci_high <= 1.0
    assert first.n == 3
    varied = [_result(f"s{n}", [n % 3 == 0, n % 4 == 0, n % 5 != 0]) for n in range(12)]
    assert bootstrap_ratio(varied, ratio, seed=1) != bootstrap_ratio(varied, ratio, seed=0)
    certain = bootstrap_ratio([_result("a", [True]), _result("b", [True])], ratio)
    assert certain is not None
    assert (certain.ci_low, certain.ci_high) == (1.0, 1.0)
    assert bootstrap_ratio([], ratio) is None
    assert bootstrap_ratio(results, METRICS["write_precision"]) is None


def test_summarise_reports_every_metric() -> None:
    result = _result("a", [True, False]).model_copy(
        update={
            "write": WriteScore(stored=4, stored_keep=3, keep_snippets=5, keep_snippets_covered=3)
        }
    )
    summary = summarise([result])
    assert set(summary) == set(METRICS)
    assert summary["write_precision"] == {"mean": 0.75, "ci_low": 0.75, "ci_high": 0.75, "n": 1}
    assert summary["write_recall"]["mean"] == 0.6  # type: ignore[index]
    assert summary["tokens_injected"]["mean"] == 10.0  # type: ignore[index]
    assert summary["updated_fact_accuracy"] is None


def test_baselines_bracket_the_memory_conditions() -> None:
    nothing = run_scenario(S01, "none")
    assert not any(p.supported for p in nothing.probes)
    assert all(p.tokens_injected == 0 for p in nothing.probes)
    assert nothing.write is None

    everything = run_scenario(S01, "full_history")
    assert all(p.supported for p in everything.probes)
    updated = [p for p in everything.probes if p.kind == "updated"]
    assert all(p.stale_leak and p.updated_correct is False for p in updated)
    assert "- [2026-01-05 user] Hi!" in render_history(S01)


@pytest.mark.parametrize("condition", ["file", "vector", "graph"])
def test_memory_conditions_replace_stale_values_within_budget(condition: str) -> None:
    result = run_scenario(S01, condition, EvalConfig(budget_tokens=64))
    assert result.condition == condition
    assert all(p.tokens_injected <= 64 for p in result.probes)
    by_id = {p.probe_id: p for p in result.probes}
    assert by_id["p1"].updated_correct is True  # Porto replaced by Lisbon
    assert by_id["p2"].updated_correct is True  # Kestrel Labs replaced by Pendle Works
    assert result.write is not None
    assert result.write.stored > 0
    assert result.write.stored_keep <= result.write.stored
    assert result.write.keep_snippets == sum(len(t.durable) for s in S01.sessions for t in s.turns)
    assert result == run_scenario(S01, condition, EvalConfig(budget_tokens=64))


def test_unknown_condition() -> None:
    assert CONDITIONS == ("none", "full_history", "file", "vector", "graph")
    with pytest.raises(ValueError, match="unknown condition"):
        run_scenario(S01, "telepathy")


def test_oracle_extractor_writes_exactly_the_labelled_snippets() -> None:
    result = run_scenario(S01, "file", extractor=GoldSnippetExtractor(S01))
    assert result.write is not None
    assert result.write.stored_keep == result.write.stored
    assert result.write.keep_snippets_covered == result.write.keep_snippets


def test_comparison_writes_artefacts_and_a_report(tmp_path: Path) -> None:
    assert [arm.label for arm in default_arms(True)] == [
        "none",
        "full_history",
        "file",
        "vector_hash",
        "vector_bge",
        "graph",
    ]
    arms = [Arm("none", "none"), Arm("full_history", "full_history"), Arm("file", "file")]
    summary = run_comparison(SCENARIOS[:2], arms, EvalConfig(budget_tokens=64), tmp_path)
    assert (summary["scenarios"], summary["extractor"], summary["reader"]) == (
        2,
        "rules",
        "extractive",
    )
    on_disk = json.loads((tmp_path / "summary.json").read_text())
    assert on_disk == json.loads(json.dumps(summary))
    per_arm = json.loads((tmp_path / "scenarios" / "file.json").read_text())
    assert [r["scenario_id"] for r in per_arm["results"]] == [s.id for s in SCENARIOS[:2]]
    assert on_disk["arms"]["full_history"]["all"]["stale_leak"]["mean"] == 1.0
    assert on_disk["arms"]["none"]["all"]["answer_support"]["mean"] == 0.0
    assert not list(tmp_path.glob("tmp*"))

    report = render_report(tmp_path)
    assert "rule-based extractor" in report
    assert "End-task answer accuracy with a real model: not yet run." in report
    assert "not by independent human judges" in report
    assert "| File memory (Markdown, lexical) |" in report
