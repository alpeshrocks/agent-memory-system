"""Run the comparison and write the artefacts behind every number in the README."""

from __future__ import annotations

import json
import logging
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_memory.embedding import Embedder, make_embedder
from agent_memory.evaluation.conditions import (
    BASELINES,
    EvalConfig,
    GoldSnippetExtractor,
    run_scenario,
)
from agent_memory.evaluation.metrics import ScenarioResult, summarise
from agent_memory.evaluation.scenarios import Scenario

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Arm:
    """One row of the comparison: a condition, and an embedder when it has one."""

    label: str
    condition: str
    embedder: str | None = None


def default_arms(with_fastembed: bool) -> list[Arm]:
    arms = [
        Arm("none", "none"),
        Arm("full_history", "full_history"),
        Arm("file", "file"),
        Arm("vector_hash", "vector", "hash"),
    ]
    if with_fastembed:
        arms.append(Arm("vector_bge", "vector", "fastembed"))
    arms.append(Arm("graph", "graph"))
    return arms


def run_arm(
    arm: Arm,
    scenarios: Sequence[Scenario],
    config: EvalConfig,
    workdir: Path | None = None,
    oracle_write: bool = False,
) -> list[ScenarioResult]:
    # One embedder per arm: the ONNX model is loaded once, not once per scenario.
    embedder: Embedder | str = make_embedder(arm.embedder) if arm.embedder else "hash"
    return [
        run_scenario(
            scenario,
            arm.condition,
            config,
            embedder,
            extractor=GoldSnippetExtractor(scenario) if oracle_write else None,
            workdir=workdir,
        )
        for scenario in scenarios
    ]


def summarise_arm(results: Sequence[ScenarioResult]) -> dict[str, object]:
    splits = sorted({result.split for result in results})
    return {
        "all": summarise(results),
        **{split: summarise([r for r in results if r.split == split]) for split in splits},
    }


def _dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def environment() -> dict[str, str]:
    return {"python": platform.python_version(), "machine": platform.machine()}


def run_comparison(
    scenarios: Sequence[Scenario],
    arms: Sequence[Arm],
    config: EvalConfig,
    out_dir: Path,
) -> dict[str, object]:
    """The main experiment. Writes one file per arm and `summary.json`."""
    summary: dict[str, object] = {
        "suite": "authored multi-session scenarios",
        "scenarios": len(scenarios),
        "probes": sum(len(s.probes) for s in scenarios),
        "splits": {
            split: {
                "scenarios": sum(1 for s in scenarios if s.split == split),
                "probes": sum(len(s.probes) for s in scenarios if s.split == split),
            }
            for split in sorted({s.split for s in scenarios})
        },
        "extractor": "rules",
        "reader": "extractive",
        "token_counter": "approximate, 4 characters per token",
        "budget_tokens": config.budget_tokens,
        "forgetting_sweep": config.sweep,
        "bootstrap": {"resamples": 2000, "seed": 0, "unit": "scenario", "level": 0.95},
        "environment": environment(),
        "arms": {},
    }
    arm_summaries: dict[str, object] = {}
    for arm in arms:
        logger.info("running arm %s", arm.label)
        results = run_arm(arm, scenarios, config, out_dir)
        _dump(
            out_dir / "scenarios" / f"{arm.label}.json",
            {
                "arm": arm.label,
                "condition": arm.condition,
                "embedder": arm.embedder,
                "budget_tokens": None if arm.condition in BASELINES else config.budget_tokens,
                "results": [result.model_dump() for result in results],
            },
        )
        arm_summaries[arm.label] = {
            "condition": arm.condition,
            "embedder": arm.embedder,
            **summarise_arm(results),
        }
    summary["arms"] = arm_summaries
    _dump(out_dir / "summary.json", summary)
    return summary


def run_budget_sweep(
    scenarios: Sequence[Scenario], arms: Sequence[Arm], budgets: Sequence[int], out_dir: Path
) -> dict[str, object]:
    """Support and tokens as the budget grows, for the memory arms only."""
    table: dict[str, dict[str, object]] = {}
    for arm in arms:
        if arm.condition in BASELINES:
            continue
        table[arm.label] = {}
        for budget in budgets:
            results = run_arm(arm, scenarios, EvalConfig(budget_tokens=budget), out_dir)
            table[arm.label][str(budget)] = summarise(results)
    payload: dict[str, object] = {"budgets": list(budgets), "arms": table}
    _dump(out_dir / "budget_sweep.json", payload)
    return payload


def run_forgetting_ablation(
    scenarios: Sequence[Scenario],
    arms: Sequence[Arm],
    delays: Sequence[int],
    budget: int,
    out_dir: Path,
) -> dict[str, object]:
    """The same runs with the decay and consolidation sweep switched off.

    One day after the last session nothing is old enough to forget, so the
    comparison is repeated at longer delays, where the sweep has work to do.
    """
    table: dict[str, dict[str, object]] = {}
    for arm in arms:
        if arm.condition in BASELINES:
            continue
        table[arm.label] = {}
        for delay in delays:
            on = EvalConfig(budget_tokens=budget, sweep=True, probe_delay_days=delay)
            off = EvalConfig(budget_tokens=budget, sweep=False, probe_delay_days=delay)
            table[arm.label][str(delay)] = {
                "sweep_on": summarise(run_arm(arm, scenarios, on, out_dir)),
                "sweep_off": summarise(run_arm(arm, scenarios, off, out_dir)),
            }
    payload: dict[str, object] = {
        "budget_tokens": budget,
        "delays_days": list(delays),
        "arms": table,
    }
    _dump(out_dir / "ablation_forgetting.json", payload)
    return payload


def run_oracle_write(
    scenarios: Sequence[Scenario], arms: Sequence[Arm], budget: int, out_dir: Path
) -> dict[str, object]:
    """Retrieval with the write step taken out: gold keep snippets stored verbatim."""
    table: dict[str, object] = {}
    for arm in arms:
        if arm.condition in BASELINES:
            continue
        results = run_arm(arm, scenarios, EvalConfig(budget), out_dir, oracle_write=True)
        table[arm.label] = summarise_arm(results)
    payload: dict[str, object] = {
        "budget_tokens": budget,
        "extractor": "gold_snippets (authored keep labels stored verbatim, no keys)",
        "arms": table,
    }
    _dump(out_dir / "oracle_write.json", payload)
    return payload


def run_horizon_sweep(
    scenarios: Sequence[Scenario],
    arms: Sequence[Arm],
    delays: Sequence[int],
    budget: int,
    out_dir: Path,
) -> dict[str, object]:
    """Ask the probes later and later after the last session, to see what decay removes."""
    table: dict[str, dict[str, object]] = {}
    for arm in arms:
        if arm.condition in BASELINES:
            continue
        table[arm.label] = {}
        for delay in delays:
            config = EvalConfig(budget_tokens=budget, probe_delay_days=delay)
            table[arm.label][str(delay)] = summarise(run_arm(arm, scenarios, config, out_dir))
    payload: dict[str, object] = {
        "budget_tokens": budget,
        "delays_days": list(delays),
        "arms": table,
    }
    _dump(out_dir / "horizon_sweep.json", payload)
    return payload
