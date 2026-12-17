"""The README may only quote what the committed artefacts contain."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
SUMMARY = REPO / "results" / "summary.md"
DEMO = REPO / "docs" / "demo.txt"


def between(text: str, name: str) -> str:
    match = re.search(rf"<!-- {name}:begin -->\n(.*?)<!-- {name}:end -->", text, flags=re.S)
    assert match is not None, f"README has no {name} block"
    return match.group(1)


def test_every_results_table_row_comes_from_the_generated_summary() -> None:
    if not SUMMARY.exists():
        pytest.skip("results/summary.md has not been generated")
    measured = set(SUMMARY.read_text(encoding="utf-8").splitlines())
    rows = [line for line in between(README, "results").splitlines() if line.startswith("| ")]
    assert len(rows) > 30
    missing = [row for row in rows if row not in measured]
    assert missing == [], "README rows that `make results` / `make harness` did not produce"


def test_results_block_states_what_was_not_measured() -> None:
    block = between(README, "results")
    assert "not by independent human judges" in block
    assert "End-task answer accuracy with a real model: not yet run." in block
    assert block.count("Measured.") >= 5


def test_projected_figures_are_kept_out_of_the_measured_block() -> None:
    assert "### Projected results (not yet measured)" in README
    assert README.index("<!-- results:end -->") < README.index("### Projected results")
    assert "Projected" not in between(README, "results")


def test_demo_block_is_the_captured_transcript() -> None:
    if not DEMO.exists():
        pytest.skip("docs/demo.txt has not been captured")
    captured = DEMO.read_text(encoding="utf-8")
    block = between(README, "demo").strip().removeprefix("```text").removesuffix("```").strip()
    assert block
    assert block in captured


def test_relative_links_resolve() -> None:
    for target in re.findall(r"\]\((?!https?://)([^)#]+)\)", README):
        assert (REPO / target).exists(), target
