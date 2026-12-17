"""Implementations of the `agentmem` subcommands. They return text; the CLI prints it."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any

from agent_memory.embedding import make_embedder
from agent_memory.memory import MemorySystem, PrivacyRejectedError
from agent_memory.models import MemoryRecord, MemoryType, Turn
from agent_memory.stores.base import NotFoundError, StoreError
from agent_memory.stores.file_store import FileStore
from agent_memory.stores.graph_store import GraphStore
from agent_memory.stores.vector_store import VectorStore


@dataclass
class Output:
    lines: list[str] = field(default_factory=list)
    data: Any = None
    code: int = 0


def _row(record: MemoryRecord) -> str:
    key = f" [{record.key}]" if record.key else ""
    return f"{record.id}  {record.type.value:<10} v{record.version}  {record.text}{key}"


def _detail(record: MemoryRecord) -> list[str]:
    lines = [
        f"id:          {record.id}",
        f"type:        {record.type.value}",
        f"text:        {record.text}",
        f"key:         {record.key or '-'}",
        f"value:       {record.value or '-'}",
        f"importance:  {record.importance:.2f}",
        f"version:     {record.version}",
        f"created:     {record.created_at.isoformat()}",
        f"updated:     {record.updated_at.isoformat()}",
        f"source:      session {record.provenance.session_id}, turn "
        f"{record.provenance.turn_index}, extractor {record.provenance.extractor}",
    ]
    if record.confirmed is not None:
        lines.append(
            f"confirmed:   session {record.confirmed.session_id}, turn "
            f"{record.confirmed.turn_index}, {record.confirmed.observed_at.isoformat()}"
        )
    if record.supersedes:
        lines.append(f"supersedes:  {', '.join(record.supersedes)}")
    for entry in record.history:
        lines.append(
            f"history:     {entry.valid_from.date()} to {entry.valid_to.date()}: {entry.text}"
        )
    return lines


def cmd_list(system: MemorySystem, args: argparse.Namespace) -> Output:
    chosen = MemoryType(args.type) if args.type else None
    records = system.store.list_records(chosen)
    lines = [_row(record) for record in records] or ["(no memories)"]
    return Output(lines, [record.model_dump(mode="json") for record in records])


def cmd_show(system: MemorySystem, args: argparse.Namespace) -> Output:
    record = system.store.get(args.id)
    if record is None:
        return Output([f"no memory with id {args.id}"], {"error": "not_found"}, 1)
    return Output(_detail(record), record.model_dump(mode="json"))


def cmd_add(system: MemorySystem, args: argparse.Namespace) -> Output:
    decision = system.remember(
        args.text, MemoryType(args.type), key=args.key, value=args.value, importance=args.importance
    )
    code = 1 if decision.action == "rejected" else 0
    target = f" {decision.memory_id}" if decision.memory_id else ""
    return Output(
        [f"{decision.action}{target} ({decision.reason})"],
        {"action": decision.action, "reason": decision.reason, "id": decision.memory_id},
        code,
    )


def cmd_edit(system: MemorySystem, args: argparse.Namespace) -> Output:
    try:
        record = system.edit(args.id, text=args.text, value=args.value, importance=args.importance)
    except NotFoundError:
        return Output([f"no memory with id {args.id}"], {"error": "not_found"}, 1)
    except (PrivacyRejectedError, StoreError, ValueError) as error:
        return Output([f"edit refused: {error}"], {"error": str(error)}, 1)
    return Output(_detail(record), record.model_dump(mode="json"))


def cmd_delete(system: MemorySystem, args: argparse.Namespace) -> Output:
    deleted = system.forget(args.id)
    if not deleted:
        return Output([f"no memory with id {args.id}"], {"deleted": []}, 1)
    return Output([f"deleted {', '.join(deleted)}"], {"deleted": deleted})


def cmd_search(system: MemorySystem, args: argparse.Namespace) -> Output:
    hits = system.store.search(args.query, args.limit)
    lines = [f"{hit.score:.3f}  {_row(hit.record)}" for hit in hits] or ["(no matches)"]
    return Output(lines, [{"score": hit.score, "id": hit.record.id} for hit in hits])


def cmd_recall(system: MemorySystem, args: argparse.Namespace) -> Output:
    result = system.recall(args.query, args.budget)
    lines = [result.context or "(nothing recalled)", "", f"{result.tokens} approximate tokens"]
    for item in result.items:
        lines.append(
            f"  {item.score:.3f} = relevance {item.relevance:.2f}, recency {item.recency:.2f}, "
            f"importance {item.importance:.2f}  {item.record.id}"
        )
    return Output(lines, result.model_dump(mode="json"))


def cmd_observe(system: MemorySystem, args: argparse.Namespace) -> Output:
    turn = Turn(
        session_id=args.session,
        index=args.turn,
        role="user",
        text=args.text,
        timestamp=args.at or system.clock.now(),
    )
    report = system.observe(turn)
    lines = [
        f"{d.action} ({d.reason}){' ' + d.memory_id if d.memory_id else ''}"
        f"{': ' + d.candidate.text if d.candidate else ''}"
        for d in report.decisions
    ] or ["(nothing worth storing)"]
    return Output(lines, report.model_dump(mode="json"))


def cmd_sweep(system: MemorySystem, args: argparse.Namespace) -> Output:
    report = system.sweep()
    lines = [f"expired: {len(report.expired)}", f"summaries written: {len(report.consolidated)}"]
    return Output(lines, report.model_dump(mode="json"))


def cmd_audit(system: MemorySystem, args: argparse.Namespace) -> Output:
    audit = system.audit
    if audit is None:
        return Output(["no audit log configured"], None, 1)
    if args.verify:
        check = audit.verify()
        status = "valid" if check.ok else f"BROKEN at entry {check.first_bad_seq}"
        return Output(
            [f"{check.entries} entries, hash chain {status}"],
            {"ok": check.ok, "entries": check.entries, "first_bad_seq": check.first_bad_seq},
            0 if check.ok else 1,
        )
    entries = audit.entries()[-args.tail :]
    lines = [
        f"{e.seq:>5}  {e.ts}  {e.op:<11} {e.actor:<13} {e.memory_id or '-':<18} {e.detail}"
        for e in entries
    ]
    return Output(lines or ["(empty)"], [e.model_dump() for e in entries])


def cmd_doctor(system: MemorySystem, args: argparse.Namespace) -> Output:
    backend = system.backend
    if not isinstance(backend, FileStore):
        return Output(["doctor applies to the file back end only"], [], 0)
    problems = backend.problems()
    lines = [f"{p.path.name}: {p.message}" for p in problems] or ["all memory files read cleanly"]
    data = [{"file": p.path.name, "message": p.message} for p in problems]
    return Output(lines, data, 1 if problems else 0)


def cmd_facts(system: MemorySystem, args: argparse.Namespace) -> Output:
    backend = system.backend
    if not isinstance(backend, GraphStore):
        return Output(["facts needs --backend graph"], [], 2)
    facts = backend.facts(as_of=args.as_of)
    lines = [
        f"{f.subject} --{f.predicate}--> {f.object}  "
        f"[{f.valid_from.date()} to {f.valid_to.date() if f.valid_to else 'now'}]"
        for f in facts
    ] or ["(no facts)"]
    return Output(lines, [f.__dict__ for f in facts])


def cmd_reindex(system: MemorySystem, args: argparse.Namespace) -> Output:
    backend = system.backend
    if not isinstance(backend, VectorStore):
        return Output(["reindex needs --backend vector"], None, 2)
    count = backend.reindex(make_embedder(args.embedder))
    return Output([f"re-embedded {count} memories with {args.embedder}"], {"count": count})


def cmd_eval(args: argparse.Namespace) -> int:
    from agent_memory.evaluation import report, runner  # noqa: PLC0415
    from agent_memory.evaluation.conditions import EvalConfig  # noqa: PLC0415
    from agent_memory.evaluation.scenarios import (  # noqa: PLC0415
        default_scenario_dir,
        load_scenarios,
    )

    if args.action == "suite":
        from agent_memory.evals_adapter import export_suite  # noqa: PLC0415

        scenarios = load_scenarios(args.scenarios or default_scenario_dir())
        written = export_suite(scenarios, args.suite_dir)
        print(f"wrote {len(written) - 1} tasks to {args.suite_dir}")
        return 0
    if args.action == "run":
        scenarios = load_scenarios(args.scenarios or default_scenario_dir())
        arms = runner.default_arms(with_fastembed=not args.no_fastembed)
        runner.run_comparison(scenarios, arms, EvalConfig(budget_tokens=args.budget), args.out)
        if not args.quick:
            runner.run_oracle_write(scenarios, arms, args.budget, args.out)
            runner.run_budget_sweep(scenarios, arms, [16, 32, 64, 128, 256], args.out)
            runner.run_horizon_sweep(scenarios, arms, [1, 30, 90, 180, 365], args.budget, args.out)
            runner.run_forgetting_ablation(scenarios, arms, [1, 90, 365], args.budget, args.out)
    path = report.write_report(args.out)
    print(path.read_text(encoding="utf-8"))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import json  # noqa: PLC0415

    from agent_memory.evaluation.longmemeval import run_longmemeval  # noqa: PLC0415

    if not args.data.exists():
        print(f"error: {args.data} not found; see README for where to obtain it", file=sys.stderr)
        return 2
    summary = run_longmemeval(
        args.data, args.condition, args.embedder, args.budget, args.limit, args.out
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from agent_memory.demo import run_demo  # noqa: PLC0415

    lines: list[str] = []

    def emit(line: str) -> None:
        lines.append(line)
        print(line)

    run_demo(emit)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def cmd_mcp(system: MemorySystem) -> int:
    from agent_memory.mcp_server import build_server  # noqa: PLC0415

    build_server(system).run("stdio")
    return 0
