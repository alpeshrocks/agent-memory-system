from __future__ import annotations

from pathlib import Path

import pytest

from agent_memory.audit import AuditLog
from agent_memory.cli import main
from agent_memory.clock import SystemClock
from agent_memory.demo import ScriptedAgent, run_demo


def test_a_preference_from_session_one_changes_the_answer_in_session_two(tmp_path: Path) -> None:
    lines: list[str] = []
    answers = run_demo(lines.append, tmp_path)
    assert answers["with_memory"] == "Lisbon to Porto is about 313 kilometres by road."
    assert "194 miles" in answers["without_memory"]
    assert answers["with_memory"] != answers["without_memory"]
    assert answers["without_memory"].count(".") > 1  # the one-sentence preference is unknown too
    assert "194 miles" in answers["after_correction"]
    transcript = "\n".join(lines)
    assert "Session 1" in transcript
    assert "the store is reopened from disk" in transcript
    assert AuditLog(tmp_path / "audit.jsonl", SystemClock()).verify().ok


def test_scripted_agent_without_memory_uses_its_defaults() -> None:
    agent = ScriptedAgent(None)
    assert agent.context_for("How far is it from Lisbon to Porto?") == ""
    assert "miles" in agent.respond("How far is it from Lisbon to Porto?")
    assert agent.respond("Tell me a joke.")


def test_demo_command_writes_the_transcript(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "docs" / "demo.txt"
    assert main(["demo", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert out.read_text() == printed
    assert "313 kilometres" in printed
