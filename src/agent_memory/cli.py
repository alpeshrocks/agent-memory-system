"""`agentmem`: inspect and edit memories, and run the evaluation, benchmark and demo."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from agent_memory import commands
from agent_memory.audit import AuditLog
from agent_memory.clock import SystemClock
from agent_memory.factory import BACKENDS, open_store
from agent_memory.memory import MemorySystem
from agent_memory.models import MemoryType
from agent_memory.policy.privacy import ALL_CATEGORIES, DEFAULT_BLOCKED, PrivacyFilter

TYPES = [t.value for t in MemoryType]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentmem", description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("AGENTMEM_ROOT", ".agentmem")),
        help="directory holding the store and the audit log (env AGENTMEM_ROOT)",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=os.environ.get("AGENTMEM_BACKEND", "file"),
        help="storage back end (env AGENTMEM_BACKEND)",
    )
    parser.add_argument(
        "--embedder",
        default=os.environ.get("AGENTMEM_EMBEDDER", "hash"),
        help="hash, fastembed or fastembed:<model> (vector back end only)",
    )
    parser.add_argument(
        "--block",
        default=os.environ.get("AGENTMEM_BLOCK", ",".join(sorted(DEFAULT_BLOCKED))),
        help=f"privacy categories never stored, from: {', '.join(sorted(ALL_CATEGORIES))}",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--verbose", action="store_true", help="log at INFO level")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="list memories")
    listing.add_argument("--type", choices=TYPES)

    show = sub.add_parser("show", help="show one memory with provenance and history")
    show.add_argument("id")

    add = sub.add_parser("add", help="add a memory by hand (same policy as automatic writes)")
    add.add_argument("text")
    add.add_argument("--type", choices=TYPES, default="semantic")
    add.add_argument("--key")
    add.add_argument("--value")
    add.add_argument("--importance", type=float, default=0.6)

    edit = sub.add_parser("edit", help="correct a memory; the old statement moves to history")
    edit.add_argument("id")
    edit.add_argument("--text")
    edit.add_argument("--value")
    edit.add_argument("--importance", type=float)

    delete = sub.add_parser("delete", help="permanently delete a memory and its history")
    delete.add_argument("id")

    search = sub.add_parser("search", help="raw back-end search, without recall scoring")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=10)

    recall = sub.add_parser("recall", help="what would be injected into a prompt for a query")
    recall.add_argument("query")
    recall.add_argument("--budget", type=int, default=256)

    observe = sub.add_parser("observe", help="run the write policy on one user turn")
    observe.add_argument("text")
    observe.add_argument("--session", default="cli")
    observe.add_argument("--turn", type=int, default=0)
    observe.add_argument(
        "--at", type=datetime.fromisoformat, help="when the turn was said (ISO 8601); default now"
    )

    sub.add_parser("sweep", help="consolidate old episodes and expire decayed memories")

    audit = sub.add_parser("audit", help="print or verify the audit log")
    audit.add_argument("--verify", action="store_true")
    audit.add_argument("--tail", type=int, default=20)

    sub.add_parser("doctor", help="report memory files that could not be read cleanly")

    facts = sub.add_parser("facts", help="graph back end: facts valid now or on a past date")
    facts.add_argument("--as-of", type=datetime.fromisoformat)

    reindex = sub.add_parser("reindex", help="vector back end: re-embed with --embedder")
    reindex.set_defaults(reindex=True)

    _add_run_commands(sub)
    return parser


def _add_run_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    evaluate = sub.add_parser("eval", help="run the offline comparison over the scenarios")
    evaluate.add_argument(
        "action",
        choices=["run", "report", "suite"],
        help="run the comparison, re-render its report, or export the harness suite",
    )
    evaluate.add_argument("--scenarios", type=Path)
    evaluate.add_argument("--out", type=Path, default=Path("results"))
    evaluate.add_argument("--budget", type=int, default=64)
    evaluate.add_argument("--no-fastembed", action="store_true", help="skip the ONNX model arm")
    evaluate.add_argument("--quick", action="store_true", help="main comparison only")
    evaluate.add_argument(
        "--suite-dir",
        type=Path,
        default=Path("evals/suites/memory_scenarios"),
        help="where `suite` writes the evaluation-harness tasks",
    )

    bench = sub.add_parser("bench", help="run a public benchmark file through the system")
    bench.add_argument("benchmark", choices=["longmemeval"])
    bench.add_argument("--data", type=Path, required=True)
    bench.add_argument("--condition", default="vector", choices=["none", "full_history", *BACKENDS])
    bench.add_argument("--budget", type=int, default=256)
    bench.add_argument("--limit", type=int)
    bench.add_argument("--out", type=Path, default=Path("results/longmemeval"))

    demo = sub.add_parser("demo", help="scripted two-session preference demo")
    demo.add_argument("--out", type=Path, help="also write the transcript to this file")

    sub.add_parser("mcp", help="serve the memory tools over MCP on stdio")


def open_system(args: argparse.Namespace) -> MemorySystem:
    clock = SystemClock()
    blocked = frozenset(part.strip() for part in args.block.split(",") if part.strip())
    return MemorySystem(
        open_store(args.backend, args.root, args.embedder),
        clock=clock,
        audit=AuditLog(args.root / "audit.jsonl", clock),
        privacy=PrivacyFilter(blocked),
    )


STORE_COMMANDS = {
    "list": commands.cmd_list,
    "show": commands.cmd_show,
    "add": commands.cmd_add,
    "edit": commands.cmd_edit,
    "delete": commands.cmd_delete,
    "search": commands.cmd_search,
    "recall": commands.cmd_recall,
    "observe": commands.cmd_observe,
    "sweep": commands.cmd_sweep,
    "audit": commands.cmd_audit,
    "doctor": commands.cmd_doctor,
    "facts": commands.cmd_facts,
    "reindex": commands.cmd_reindex,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr)
    if args.command == "eval":
        return commands.cmd_eval(args)
    if args.command == "bench":
        return commands.cmd_bench(args)
    if args.command == "demo":
        return commands.cmd_demo(args)
    try:
        system = open_system(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        if args.command == "mcp":
            return commands.cmd_mcp(system)
        result = STORE_COMMANDS[args.command](system, args)
    finally:
        system.close()
    if args.json:
        print(json.dumps(result.data, indent=2, sort_keys=True, default=str))
    else:
        for line in result.lines:
            print(line)
    return result.code


if __name__ == "__main__":
    raise SystemExit(main())
