from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_memory.cli import main
from agent_memory.factory import BACKENDS


class Cli:
    def __init__(
        self, root: Path, capsys: pytest.CaptureFixture[str], backend: str = "file"
    ) -> None:
        self._base = ["--root", str(root), "--backend", backend]
        self._capsys = capsys

    def __call__(self, *argv: str, code: int = 0) -> str:
        assert main([*self._base, *argv]) == code
        return self._capsys.readouterr().out

    def json(self, *argv: str) -> object:
        assert main([*self._base, "--json", *argv]) == 0
        return json.loads(self._capsys.readouterr().out)


@pytest.fixture(params=BACKENDS)
def cli(request: pytest.FixtureRequest, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Cli:
    return Cli(tmp_path, capsys, request.param)


def test_empty_store(cli: Cli) -> None:
    assert cli("list") == "(no memories)\n"
    assert cli("search", "anything") == "(no matches)\n"
    assert "(nothing recalled)" in cli("recall", "anything")
    assert cli("show", "nope", code=1) == "no memory with id nope\n"
    assert cli("delete", "nope", code=1)


def test_observe_list_show_edit_delete(cli: Cli) -> None:
    out = cli(
        "observe",
        "I live in Lisbon. Always give distances in kilometres.",
        "--session",
        "s1",
        "--at",
        "2026-01-05T09:00:00+00:00",
    )
    assert "added (new)" in out
    assert "User lives in Lisbon." in out
    out = cli(
        "observe", "I moved to Porto.", "--session", "s2", "--at", "2026-02-05T09:00:00+00:00"
    )
    assert out.startswith("superseded (corrected)")
    assert cli("observe", "Thanks, that helps!") == "(nothing worth storing)\n"

    listed = cli.json("list")
    assert isinstance(listed, list)
    assert sorted(item["text"] for item in listed) == [
        "Always give distances in kilometres.",
        "User lives in Porto.",
    ]
    only = cli.json("list", "--type", "procedural")
    assert isinstance(only, list)
    assert len(only) == 1
    location = next(item for item in listed if item["key"] == "user.location")

    shown = cli("show", location["id"])
    assert "value:       Porto" in shown
    assert "source:      session s2, turn 0, extractor rules" in shown
    assert "history:     2026-01-05 to 2026-02-05: User lives in Lisbon." in shown

    recalled = cli("recall", "Which city does the user live in?", "--budget", "64")
    assert "- User lives in Porto." in recalled
    assert "Lisbon" not in recalled
    assert "Porto" in cli("search", "Porto")

    cli("edit", location["id"], "--text", "User lives in Faro.", "--value", "Faro")
    shown = cli("show", location["id"])
    assert "version:     3" in shown
    assert shown.count("history:") == 2

    cli("delete", location["id"])
    remaining = cli.json("list")
    assert isinstance(remaining, list)
    assert [item["key"] for item in remaining] == ["user.pref.distance"]


def test_manual_add_and_privacy_rejection(cli: Cli, tmp_path: Path) -> None:
    out = cli("add", "User keeps bees.", "--type", "semantic", "--importance", "0.8")
    assert out.startswith("added mem_")
    assert out.endswith("(new)\n")
    assert (
        cli("add", "My password is hunter2-synthetic", code=1) == "rejected (privacy:credentials)\n"
    )
    assert "hunter2" not in (tmp_path / "audit.jsonl").read_text()
    assert cli("add", "User saw a doctor about diabetes.").startswith("added")


def test_block_flag_extends_the_privacy_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["--root", str(tmp_path), "--block", "credentials,health"]
    assert main([*base, "add", "User was diagnosed with diabetes."]) == 1
    assert capsys.readouterr().out == "rejected (privacy:health)\n"
    assert main(["--root", str(tmp_path), "--block", "shoe_size", "list"]) == 2
    assert "unknown privacy categories" in capsys.readouterr().err


def test_audit_command(cli: Cli, tmp_path: Path) -> None:
    cli("observe", "I live in Lisbon.")
    cli("recall", "city")
    assert "hash chain valid" in cli("audit", "--verify")
    tail = cli("audit", "--tail", "3")
    assert len(tail.strip().splitlines()) == 3
    log = tmp_path / "audit.jsonl"
    lines = log.read_text().splitlines()
    log.write_text("\n".join([lines[0].replace("write_policy", "nobody"), *lines[1:]]) + "\n")
    assert "hash chain BROKEN at entry 1" in cli("audit", "--verify", code=1)


def test_sweep_command(cli: Cli) -> None:
    cli("observe", "I live in Lisbon.")
    assert cli("sweep") == "expired: 0\nsummaries written: 0\n"


def test_doctor_reports_hand_edit_problems(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = Cli(tmp_path, capsys)
    cli("add", "User keeps bees.")
    assert cli("doctor") == "all memory files read cleanly\n"
    (tmp_path / "memories" / "semantic" / "note.md").write_text("User owns a kayak.\n")
    (tmp_path / "memories" / "semantic" / "bad.md").write_text("---\nid: [x\n---\nbody\n")
    out = cli("doctor", code=1)
    assert "note.md" in out
    assert "bad.md" in out
    assert "User owns a kayak." in cli("list")


def test_graph_facts_and_backend_guards(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    graph = Cli(tmp_path, capsys, "graph")
    graph("observe", "I live in Lisbon.", "--at", "2026-01-05T09:00:00+00:00")
    graph("observe", "I moved to Porto.", "--session", "s2", "--at", "2026-02-05T09:00:00+00:00")
    assert graph("facts") == "user --location--> Porto  [2026-02-05 to now]\n"
    past = graph("facts", "--as-of", "2026-01-20T00:00:00+00:00")
    assert "user --location--> Lisbon  [2026-01-05 to 2026-02-05]" in past
    assert "Porto" not in past
    assert Cli(tmp_path, capsys, "file")("facts", code=2) == "facts needs --backend graph\n"
    assert Cli(tmp_path, capsys, "file")("reindex", code=2)


def test_vector_reindex(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vector = Cli(tmp_path, capsys, "vector")
    vector("add", "User keeps bees.")
    assert "1" in vector("reindex")


def test_bench_reports_a_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "longmemeval", "--data", str(tmp_path / "absent.json")]) == 2
    assert "not found" in capsys.readouterr().err
