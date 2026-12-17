"""The LongMemEval loader and runner on a tiny synthetic file in the published
format. The benchmark itself is not downloaded and has not been run."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_memory.cli import main
from agent_memory.evaluation.longmemeval import (
    load_longmemeval,
    parse_date,
    run_item,
    run_longmemeval,
    summarise_items,
)

FIXTURE = Path(__file__).parent / "fixtures" / "longmemeval_tiny.json"


def test_loader_reads_the_published_fields() -> None:
    items = load_longmemeval(FIXTURE)
    assert [item.question_id for item in items] == [
        "syn_0001",
        "syn_0002",
        "syn_0003_abs",
        "syn_0004",
    ]
    first = items[0]
    assert first.question_type == "knowledge-update"
    assert first.haystack_session_ids == ["sess_b", "sess_a", "sess_c"]
    assert first.haystack_sessions[0][0].has_answer is True
    assert first.haystack_sessions[0][1].has_answer is False
    assert first.answer_session_ids == ["sess_b"]
    assert [item.is_abstention for item in items] == [False, False, True, False]
    assert items[3].answer == "21"  # numeric answers are read as text


def test_dates() -> None:
    assert parse_date("2023/05/20 (Sat) 02:21") == datetime(2023, 5, 20, 2, 21, tzinfo=UTC)
    assert parse_date("2023-05-20") == datetime(2023, 5, 20, tzinfo=UTC)
    with pytest.raises(ValueError, match="unrecognised"):
        parse_date("last spring")


def test_loader_rejects_malformed_files(tmp_path: Path) -> None:
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"question_id": "x"}')
    with pytest.raises(ValueError, match="JSON list"):
        load_longmemeval(wrong)
    items = json.loads(FIXTURE.read_text())
    items[0]["haystack_dates"] = items[0]["haystack_dates"][:1]
    wrong.write_text(json.dumps(items))
    with pytest.raises(ValueError, match="differ in length"):
        load_longmemeval(wrong)


@pytest.mark.parametrize("condition", ["file", "vector", "graph"])
def test_sessions_are_replayed_in_date_order_so_the_update_wins(condition: str) -> None:
    item = load_longmemeval(FIXTURE)[0]
    result = run_item(item, condition, budget_tokens=64)
    assert result.answer_contained is True
    assert result.evidence_session_recalled is True
    assert result.memories == 2  # location (Riga superseded by Tallinn) and diet
    assert 0 < result.tokens_injected <= 64


def test_baselines() -> None:
    item = load_longmemeval(FIXTURE)[0]
    nothing = run_item(item, "none")
    assert (nothing.answer_contained, nothing.tokens_injected) == (False, 0)
    everything = run_item(item, "full_history")
    assert everything.answer_contained is True
    assert everything.evidence_session_recalled is None
    assert everything.tokens_injected > 64


def test_summary_excludes_abstention_and_reports_by_type(tmp_path: Path) -> None:
    summary = run_longmemeval(FIXTURE, "file", budget_tokens=64, out_dir=tmp_path)
    assert summary["benchmark"] == "LongMemEval"
    assert (summary["items"], summary["abstention_items_excluded"]) == (4, 1)
    assert summary["answer_contained"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["evidence_session_recall"] == 1.0
    assert summary["by_question_type"]["knowledge-update"] == {"n": 1, "answer_contained": 1.0}
    assert summary["by_question_type"]["temporal-reasoning"] == {"n": 1, "answer_contained": 0.0}
    assert "single-session-user" not in summary["by_question_type"]
    assert "proxy" in summary["note"]
    written = json.loads((tmp_path / "file.json").read_text())
    assert written["summary"] == summary
    assert len(written["items"]) == 4
    assert run_longmemeval(FIXTURE, "file", limit=1)["items"] == 1
    assert summarise_items([])["answer_contained"] is None


def test_one_command_runner(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "bench",
            "longmemeval",
            "--data",
            str(FIXTURE),
            "--condition",
            "graph",
            "--budget",
            "64",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["condition"], printed["items"]) == ("graph", 4)
    assert (tmp_path / "graph.json").exists()
