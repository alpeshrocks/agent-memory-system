from __future__ import annotations

from pathlib import Path

import pytest

from agent_memory.models import MemoryType
from agent_memory.stores.file_store import FileStore
from agent_memory.stores.frontmatter import (
    FrontMatterError,
    parse_memory_file,
    render_memory_file,
    split_front_matter,
)
from tests.conftest import START, make_record


@pytest.fixture
def files(tmp_path: Path) -> FileStore:
    return FileStore(tmp_path)


def test_render_parse_roundtrip_keeps_every_field() -> None:
    record = make_record().model_copy(update={"entities": ["Lisbon"], "extra": {"note": "kept"}})
    parsed = parse_memory_file(Path("x--mem_a.md"), render_memory_file(record), START, record.type)
    assert parsed.record == record
    assert parsed.notes == ()


def test_file_is_plain_markdown_a_person_can_read(files: FileStore) -> None:
    files.add(make_record())
    path = next((files.root / "semantic").glob("*.md"))
    text = path.read_text()
    assert text.startswith("---\nid: mem_a\ntype: semantic\nkey: user.location\n")
    assert text.rstrip().endswith("User lives in Lisbon.")


def test_hand_edited_body_is_what_recall_sees(files: FileStore) -> None:
    files.add(make_record())
    path = next((files.root / "semantic").glob("*.md"))
    path.write_text(path.read_text().replace("User lives in Lisbon.", "User lives in Sintra."))
    assert files.get("mem_a").text == "User lives in Sintra."  # type: ignore[union-attr]
    assert files.search("Sintra", 3)[0].record.id == "mem_a"


def test_file_without_front_matter_is_accepted_with_defaults(files: FileStore) -> None:
    (files.root / "procedural" / "tone.md").write_text("Keep replies formal.\n")
    [record] = files.list_records(MemoryType.PROCEDURAL)
    assert record.id == "tone"
    assert record.type is MemoryType.PROCEDURAL
    assert record.version == 1
    assert any("no front matter" in problem.message for problem in files.problems())


def test_bad_values_are_repaired_not_fatal(files: FileStore) -> None:
    (files.root / "semantic" / "odd--mem_x.md").write_text(
        "---\nid: mem_x\ntype: nonsense\nimportance: very\ncreated_at: last tuesday\n"
        "version: two\nunknown_field: 7\nhistory:\n  - {value: old}\n---\nUser has a kayak.\n"
    )
    record = files.get("mem_x")
    assert record is not None
    assert record.type is MemoryType.SEMANTIC
    assert record.importance == 0.5
    assert record.version == 1
    assert record.extra == {"unknown_field": 7}
    assert record.history == []
    messages = " ".join(problem.message for problem in files.problems())
    assert "importance is not a number" in messages
    assert "not a timestamp" in messages


def test_unreadable_files_are_reported_and_skipped(files: FileStore) -> None:
    files.add(make_record())
    (files.root / "semantic" / "broken.md").write_text("---\nid: [unclosed\n---\nbody\n")
    (files.root / "semantic" / "empty.md").write_text("---\nid: e\n---\n")
    (files.root / "semantic" / "open.md").write_text("---\nid: never closed\nbody\n")
    assert [record.id for record in files.list_records()] == ["mem_a"]
    assert {problem.path.name for problem in files.problems()} == {
        "broken.md",
        "empty.md",
        "open.md",
    }


def test_copied_file_with_duplicate_id_or_key_is_ignored(files: FileStore) -> None:
    files.add(make_record())
    original = next((files.root / "semantic").glob("*.md"))
    (files.root / "semantic" / "zz-copy.md").write_text(original.read_text())
    (files.root / "semantic" / "zz-key.md").write_text(
        original.read_text()
        .replace("id: mem_a", "id: mem_other")
        .replace("2026-01-05", "2025-01-05")
    )
    assert [record.id for record in files.list_records()] == ["mem_a"]
    messages = [problem.message for problem in files.problems()]
    assert any("duplicate id" in message for message in messages)
    assert any("duplicate key" in message for message in messages)


def test_deleting_a_file_by_hand_removes_the_memory(files: FileStore) -> None:
    files.add(make_record())
    next((files.root / "semantic").glob("*.md")).unlink()
    assert files.list_records() == []


def test_type_change_moves_the_file(files: FileStore) -> None:
    record = files.add(make_record())
    files.update(
        record.model_copy(update={"type": MemoryType.PROCEDURAL, "version": 2}), expected_version=1
    )
    assert list((files.root / "semantic").glob("*.md")) == []
    assert len(list((files.root / "procedural").glob("*.md"))) == 1


def test_split_front_matter_errors() -> None:
    with pytest.raises(FrontMatterError, match="mapping"):
        split_front_matter("---\n- a\n- b\n---\nbody")
    meta, body, notes = split_front_matter("---\n---\nbody")
    assert (meta, body, notes) == ({}, "body", [])
