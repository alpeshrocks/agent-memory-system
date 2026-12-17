"""Render the JSON artefacts as the Markdown tables that the README quotes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ARM_NAMES = {
    "none": "No memory",
    "full_history": "Full history in context",
    "file": "File memory (Markdown, lexical)",
    "vector_hash": "Vector memory (hashing embedder)",
    "vector_bge": "Vector memory (bge-small-en-v1.5)",
    "graph": "Graph memory (SQLite, temporal)",
}
MAIN_COLUMNS = (
    ("answer_support", "Answer support", 2),
    ("updated_fact_accuracy", "Updated-fact accuracy", 2),
    ("stale_leak", "Stale leak", 2),
    ("tokens_injected", "Tokens injected", 1),
    ("write_precision", "Write precision", 2),
    ("write_recall", "Write recall", 2),
    ("reader_accuracy", "Reader accuracy", 2),
)


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def cell(metric: dict[str, Any] | None, digits: int = 2, interval: bool = True) -> str:
    if metric is None:
        return "n/a"
    mean = f"{metric['mean']:.{digits}f}"
    if not interval:
        return mean
    return f"{mean} [{metric['ci_low']:.{digits}f}, {metric['ci_high']:.{digits}f}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _arms(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Arms in a fixed reading order: baselines first, then the back ends."""
    arms: dict[str, dict[str, Any]] = payload["arms"]
    known = [label for label in ARM_NAMES if label in arms]
    return [(label, arms[label]) for label in [*known, *sorted(set(arms) - set(known))]]


def main_table(summary: dict[str, Any], split: str = "all") -> str:
    rows = [
        [ARM_NAMES.get(label, label)]
        + [cell(arm[split].get(key), digits) for key, _, digits in MAIN_COLUMNS]
        for label, arm in _arms(summary)
        if split in arm
    ]
    return _table(["Condition", *(title for _, title, _ in MAIN_COLUMNS)], rows)


def kind_table(summary: dict[str, Any]) -> str:
    kinds = ("fact", "updated", "preference", "episodic")
    rows = [
        [ARM_NAMES.get(label, label)]
        + [cell(arm["all"].get(f"answer_support_{kind}"), interval=False) for kind in kinds]
        for label, arm in _arms(summary)
    ]
    return _table(["Condition", *(f"Support: {kind}" for kind in kinds)], rows)


def sweep_table(payload: dict[str, Any], points: list[str], metric: str, digits: int) -> str:
    rows = [
        [ARM_NAMES.get(label, label)]
        + [cell(arm[point].get(metric), digits, interval=False) for point in points]
        for label, arm in _arms(payload)
    ]
    return _table(["Condition", *points], rows)


ABLATION_COLUMNS = (
    ("answer_support", "Answer support", 2),
    ("answer_support_episodic", "Support: episodic", 2),
    ("tokens_injected", "Tokens injected", 1),
    ("memories_stored", "Memories kept", 1),
    ("memories_expired", "Expired", 1),
    ("summaries_written", "Summaries written", 1),
)


def ablation_table(payload: dict[str, Any], label: str) -> str:
    """One arm: a row per delay and sweep setting. Counts are means per scenario."""
    arm = payload["arms"][label]
    rows = []
    for delay in (str(d) for d in payload["delays_days"]):
        for mode in ("sweep_on", "sweep_off"):
            rows.append(
                [delay, "on" if mode == "sweep_on" else "off"]
                + [
                    cell(arm[delay][mode].get(key), digits, interval=False)
                    for key, _, digits in ABLATION_COLUMNS
                ]
            )
    header = ["Days after last session", "Forgetting sweep"]
    return _table([*header, *(title for _, title, _ in ABLATION_COLUMNS)], rows)


def harness_table(harness_dir: Path) -> tuple[str, str] | None:
    """A table from the run summaries that the evaluation harness wrote, if any."""
    rows = []
    version = ""
    for label, name in ARM_NAMES.items():
        summary = _load(harness_dir / label / "summary.json")
        run = _load(harness_dir / label / "run.json")
        if summary is None or run is None:
            continue
        version = str(run.get("harness_version", ""))
        rate = summary["metrics"]["success_rate"]
        extra = summary["extra_metrics"]
        counts = summary["counts"]
        rows.append(
            [
                name,
                f"`{run['agent']}`",
                f"{counts['passed']}/{counts['completed']}",
                f"{rate['mean']:.2f} [{rate['ci_low']:.2f}, {rate['ci_high']:.2f}]",
                cell(extra.get("answer_support")),
                cell(extra.get("stale_leak")),
                cell(extra.get("tokens_injected"), 1),
            ]
        )
    if not rows:
        return None
    header = [
        "Condition",
        "Harness agent",
        "Scenarios passed",
        "Success rate",
        "Answer support",
        "Stale leak",
        "Tokens injected",
    ]
    return _table(header, rows), version


def render_report(results_dir: Path) -> str:
    """Every table is preceded by a caption that states how the numbers were produced."""
    summary = _load(results_dir / "summary.json")
    if summary is None:
        raise FileNotFoundError(f"{results_dir / 'summary.json'} not found; run the evaluation")
    budget = summary["budget_tokens"]

    def caption(scenarios: int, probes: int) -> str:
        return (
            f"Measured. Memory-layer metrics with the rule-based extractor and an extractive "
            f"offline reader; no language model is involved. {scenarios} authored scenarios, "
            f"{probes} probes. Recall budget {budget} approximate tokens (4 characters per "
            f"token). Mean with a 95 percent bootstrap interval over scenarios (2,000 "
            f"resamples, seed 0)."
        )

    limits = (
        "Write precision and write recall are scored against the keep labels written by the "
        "scenario author, not by independent human judges. Answer support means the gold "
        "answer string is present in the injected context; reader accuracy is the extractive "
        "reader picking a line that holds it. End-task answer accuracy with a real model: "
        "not yet run."
    )
    parts = ["# Measured results", "", limits, "", "## Main comparison, all scenarios", ""]
    parts += [caption(summary["scenarios"], summary["probes"]), "", main_table(summary), ""]
    for split, title in (
        ("heldout", "Held-out scenarios (written before, and never used for, rule tuning)"),
        ("dev", "Development scenarios (used to tune the extraction rules; optimistic)"),
    ):
        counts = summary.get("splits", {}).get(split)
        if counts is None:
            continue
        parts += [f"## {title}", "", caption(counts["scenarios"], counts["probes"]), ""]
        parts += [main_table(summary, split), ""]
    parts += [
        "## Answer support by probe kind, all scenarios",
        "",
        "Measured. Same run as the main comparison; means only.",
        "",
        kind_table(summary),
        "",
    ]
    oracle = _load(results_dir / "oracle_write.json")
    if oracle is not None:
        parts += [
            "## Oracle write: retrieval with the extractor taken out",
            "",
            "Measured. The extractor is replaced by one that proposes exactly the authored "
            "keep snippets, verbatim and without keys, so nothing is superseded. The write "
            "policy still applies its filters and deduplication, which is why write recall can "
            "fall just short of 1.00. Same budget, reader and bootstrap as the main comparison.",
            "",
            main_table(oracle),
            "",
        ]
    budget_sweep = _load(results_dir / "budget_sweep.json")
    if budget_sweep is not None:
        points = [str(b) for b in budget_sweep["budgets"]]
        parts += [
            "## Answer support by recall budget (approximate tokens)",
            "",
            "Measured. Rule-based extractor, all scenarios, means only.",
            "",
            sweep_table(budget_sweep, points, "answer_support", 2),
            "",
            "Tokens actually injected at each budget:",
            "",
            sweep_table(budget_sweep, points, "tokens_injected", 1),
            "",
        ]
    horizon = _load(results_dir / "horizon_sweep.json")
    if horizon is not None:
        points = [str(d) for d in horizon["delays_days"]]
        parts += [
            "## Answer support by days between the last session and the probes",
            "",
            "Measured. Rule-based extractor, all scenarios, forgetting sweep on, means only. "
            "The second table is the same run restricted to episodic probes.",
            "",
            sweep_table(horizon, points, "answer_support", 2),
            "",
            sweep_table(horizon, points, "answer_support_episodic", 2),
            "",
        ]
    ablation = _load(results_dir / "ablation_forgetting.json")
    if ablation is not None:
        parts += [
            "## Forgetting sweep on and off",
            "",
            "Measured. Rule-based extractor, all scenarios, means only. The last three "
            "columns are means per scenario: memories in the store when the probes are "
            "asked, memories removed by decay, and consolidation summaries written.",
            "",
        ]
        for label, _ in _arms(ablation):
            parts += [f"{ARM_NAMES.get(label, label)}:", "", ablation_table(ablation, label), ""]
    harness = harness_table(results_dir / "harness")
    if harness is not None:
        table, version = harness
        parts += [
            "## The same conditions through the evaluation harness",
            "",
            f"Measured. Each condition is one `evals run` of agent-eval-harness {version} over "
            f"`evals/suites/memory_scenarios` ({summary['scenarios']} tasks, one trial each, "
            f"budget {budget}). A scenario passes when every one of its probes is supported "
            "and none shows a stale value. Success rate carries the harness's Wilson interval. "
            "The other columns are means of per-scenario rates with the harness's bootstrap "
            "interval, so they differ slightly from the pooled rates in the main comparison.",
            "",
            table,
            "",
        ]
    return "\n".join(parts)


def write_report(results_dir: Path) -> Path:
    path = results_dir / "summary.md"
    path.write_text(render_report(results_dir), encoding="utf-8")
    return path
