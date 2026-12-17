"""The MCP server through the official SDK's in-process client."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

mcp = pytest.importorskip("mcp")
pytest.importorskip("mcp.client.stdio")

from agent_memory.audit import AuditLog  # noqa: E402
from agent_memory.clock import ManualClock  # noqa: E402
from agent_memory.mcp_server import SERVER_NAME, build_server  # noqa: E402
from agent_memory.memory import MemorySystem  # noqa: E402
from agent_memory.stores.file_store import FileStore  # noqa: E402
from tests.conftest import START  # noqa: E402

TOOLS = [
    "memory_observe",
    "memory_recall",
    "memory_list",
    "memory_get",
    "memory_update",
    "memory_delete",
]


def run(root: Path, body: Callable[[Any, MemorySystem], Awaitable[None]]) -> None:
    async def main() -> None:
        clock = ManualClock(START)
        system = MemorySystem(
            FileStore(root / "memories"), clock=clock, audit=AuditLog(root / "audit.jsonl", clock)
        )
        async with mcp.Client(build_server(system)) as client:
            await body(client, system)

    asyncio.run(main())


async def observe(client: Any, text: str, session: str = "s1", index: int = 0, day: int = 5) -> Any:
    return await client.call_tool(
        "memory_observe",
        {
            "session_id": session,
            "turn_index": index,
            "text": text,
            "timestamp": f"2026-01-{day:02d}T09:00:00+00:00",
        },
    )


def test_server_speaks_the_2026_07_28_revision(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        assert mcp.types.LATEST_PROTOCOL_VERSION == "2026-07-28"
        assert client.server_info.name == SERVER_NAME
        assert client.protocol_version == "2026-07-28"

    run(tmp_path, body)


def test_tools_are_listed_in_a_fixed_order_with_schemas_and_annotations(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        first = (await client.list_tools()).tools
        second = (await client.list_tools()).tools
        assert [tool.name for tool in first] == TOOLS
        assert [tool.name for tool in second] == TOOLS
        by_name = {tool.name: tool for tool in first}
        for tool in first:
            assert tool.description
            assert tool.output_schema is not None
        assert by_name["memory_recall"].annotations.read_only_hint is True
        assert by_name["memory_delete"].annotations.destructive_hint is True
        assert by_name["memory_observe"].annotations.read_only_hint is False
        assert set(by_name["memory_observe"].input_schema["required"]) == {
            "session_id",
            "turn_index",
            "text",
        }

    run(tmp_path, body)


def test_observe_then_recall_roundtrip_with_supersession(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        first = await observe(client, "I live in Lisbon. Always give distances in kilometres.")
        assert first.is_error is False
        actions = [d["action"] for d in first.structured_content["decisions"]]
        assert actions == ["added", "added"]
        second = await observe(client, "I moved to Porto.", "s2", 0, 20)
        [decision] = second.structured_content["decisions"]
        assert (decision["action"], decision["reason"]) == ("superseded", "corrected")

        recalled = await client.call_tool(
            "memory_recall", {"query": "Which city does the user live in?", "budget_tokens": 64}
        )
        context = recalled.structured_content["context"]
        assert "Porto" in context
        assert "Lisbon" not in context
        assert recalled.structured_content["tokens"] <= 64

        detail = await client.call_tool("memory_get", {"memory_id": decision["memory_id"]})
        assert detail.structured_content["value"] == "Porto"
        assert [h["text"] for h in detail.structured_content["history"]] == [
            "User lives in Lisbon."
        ]
        assert detail.structured_content["source_session"] == "s2"

    run(tmp_path, body)


def test_list_update_delete(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        await observe(client, "I live in Lisbon. Always give distances in kilometres.")
        listed = await client.call_tool("memory_list", {"memory_type": "procedural"})
        [memory] = listed.structured_content["memories"]
        assert memory["text"] == "Always give distances in kilometres."
        everything = await client.call_tool("memory_list", {})
        assert len(everything.structured_content["memories"]) == 2

        updated = await client.call_tool(
            "memory_update", {"memory_id": memory["id"], "text": "Always give distances in miles."}
        )
        assert updated.structured_content["version"] == 2
        assert len(updated.structured_content["history"]) == 1

        deleted = await client.call_tool("memory_delete", {"memory_id": memory["id"]})
        assert deleted.structured_content["deleted"] == [memory["id"]]
        again = await client.call_tool("memory_delete", {"memory_id": memory["id"]})
        assert again.structured_content["deleted"] == []
        assert len(system.store.list_records()) == 1

    run(tmp_path, body)


def test_expected_failures_are_tool_errors_not_crashes(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        calls = [
            ("memory_get", {"memory_id": "mem_missing"}, "no memory with id"),
            ("memory_update", {"memory_id": "mem_missing", "text": "x"}, "no memory with id"),
            ("memory_recall", {"query": "city", "budget_tokens": -1}, "must not be negative"),
            (
                "memory_observe",
                {"session_id": "s", "turn_index": 0, "text": "hi", "timestamp": "yesterday"},
                "not ISO 8601",
            ),
        ]
        for name, arguments, message in calls:
            result = await client.call_tool(name, arguments)
            assert result.is_error is True, name
            assert message in result.content[0].text
        still_fine = await client.call_tool("memory_list", {})
        assert still_fine.is_error is False

    run(tmp_path, body)


def test_privacy_filter_applies_to_mcp_writes(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        result = await observe(client, "My password is hunter2-synthetic.")
        [decision] = result.structured_content["decisions"]
        assert (decision["action"], decision["reason"]) == ("rejected", "privacy:credentials")
        assert decision["text"] is None
        assert system.store.list_records() == []
        added = await observe(client, "I live in Lisbon.", index=1)
        memory_id = added.structured_content["decisions"][0]["memory_id"]
        refused = await client.call_tool(
            "memory_update",
            {"memory_id": memory_id, "text": "User's password is hunter2-synthetic."},
        )
        assert refused.is_error is True
        assert "hunter2" not in refused.content[0].text

    run(tmp_path, body)


def test_mcp_calls_are_audited(tmp_path: Path) -> None:
    async def body(client: Any, system: MemorySystem) -> None:
        await observe(client, "I live in Lisbon.")
        await client.call_tool("memory_recall", {"query": "city"})
        assert system.audit is not None
        ops = [entry.op for entry in system.audit.entries()]
        assert "add" in ops
        assert "recall" in ops
        assert system.audit.verify().ok

    run(tmp_path, body)


def test_server_works_over_stdio_as_a_separate_process(tmp_path: Path) -> None:
    """`agentmem mcp` started the way an MCP host would start it."""
    script = Path(sys.executable).parent / "agentmem"
    if not script.exists():
        pytest.skip("the agentmem console script is not installed")
    parameters = mcp.client.stdio.StdioServerParameters(
        command=str(script), args=["--root", str(tmp_path), "--backend", "graph", "mcp"]
    )

    async def main() -> None:
        async with mcp.Client(parameters) as client:
            assert client.protocol_version == "2026-07-28"
            assert [tool.name for tool in (await client.list_tools()).tools] == TOOLS
            await observe(client, "I live in Lisbon.")
            await observe(client, "I moved to Porto.", "s2", 0, 20)
            recalled = await client.call_tool("memory_recall", {"query": "Which city?"})
            assert "Porto" in recalled.structured_content["context"]
            assert "Lisbon" not in recalled.structured_content["context"]

    asyncio.run(main())
    assert (tmp_path / "graph.sqlite").exists()
    assert (tmp_path / "audit.jsonl").exists()
