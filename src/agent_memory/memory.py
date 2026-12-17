"""The facade an agent uses: observe a turn, recall for a prompt, forget."""

from __future__ import annotations

from datetime import datetime

from agent_memory.audit import AuditedStore, AuditLog, fingerprint
from agent_memory.clock import Clock, SystemClock
from agent_memory.extract.base import Extractor
from agent_memory.extract.rules import RuleBasedExtractor
from agent_memory.models import (
    ForgetReport,
    HistoryEntry,
    MemoryCandidate,
    MemoryRecord,
    MemoryType,
    Provenance,
    RecallResult,
    Turn,
    WriteDecision,
    WriteReport,
)
from agent_memory.policy.forget import ForgetConfig, ForgetPolicy, Summariser
from agent_memory.policy.privacy import PrivacyFilter
from agent_memory.policy.recall import RecallConfig, RecallPolicy
from agent_memory.policy.write import IdFactory, WriteConfig, WritePolicy, new_memory_id
from agent_memory.stores.base import MemoryStore, NotFoundError
from agent_memory.textutil import extract_entities
from agent_memory.tokens import TokenCounter


class PrivacyRejectedError(ValueError):
    """A manual write contained a blocked category. The message names only the category."""


class MemorySystem:
    def __init__(
        self,
        store: MemoryStore,
        *,
        extractor: Extractor | None = None,
        clock: Clock | None = None,
        audit: AuditLog | None = None,
        write_config: WriteConfig | None = None,
        recall_config: RecallConfig | None = None,
        forget_config: ForgetConfig | None = None,
        privacy: PrivacyFilter | None = None,
        summariser: Summariser | None = None,
        id_factory: IdFactory = new_memory_id,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._clock = clock or SystemClock()
        self._audit = audit
        self._audited = AuditedStore(store, audit) if audit is not None else None
        self._store: MemoryStore = self._audited or store
        self._backend = store
        self._writer = WritePolicy(
            self._store,
            extractor or RuleBasedExtractor(),
            self._clock,
            write_config,
            privacy,
            id_factory,
            on_reject=self._log_rejection,
        )
        self._recaller = RecallPolicy(recall_config, token_counter)
        self._forgetter = ForgetPolicy(self._store, id_factory, forget_config, summariser)

    @property
    def store(self) -> MemoryStore:
        """The store as policies see it (audited when an audit log is configured)."""
        return self._store

    @property
    def backend(self) -> MemoryStore:
        """The raw back end, for features outside the protocol such as graph facts."""
        return self._backend

    @property
    def audit(self) -> AuditLog | None:
        return self._audit

    @property
    def clock(self) -> Clock:
        return self._clock

    def _context(self, actor: str, session_id: str | None) -> None:
        if self._audited is not None:
            self._audited.actor = actor
            self._audited.session_id = session_id

    def _event(self, op: str, memory_id: str | None = None, **detail: object) -> None:
        if self._audit is not None and self._audited is not None:
            self._audit.append(
                op,
                backend=self._backend.name,
                actor=self._audited.actor,
                session_id=self._audited.session_id,
                memory_id=memory_id,
                detail=dict(detail),
            )

    def _log_rejection(self, turn: Turn | None, reason: str) -> None:
        self._event("reject", reason=reason, turn=None if turn is None else turn.index)

    def observe(self, turn: Turn) -> WriteReport:
        """Run the post-turn write policy for one conversation turn."""
        self._context("write_policy", turn.session_id)
        return self._writer.apply(turn)

    def recall(self, query: str, budget_tokens: int = 256) -> RecallResult:
        self._context("recall_policy", None)
        result = self._recaller.recall(self._store, query, self._clock.now(), budget_tokens)
        self._event(
            "recall",
            query_fingerprint=fingerprint(query),
            injected=[item.record.id for item in result.items],
            tokens=result.tokens,
            budget=budget_tokens,
        )
        return result

    def remember(
        self,
        text: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        key: str | None = None,
        value: str | None = None,
        importance: float = 0.6,
        session_id: str = "manual",
        observed_at: datetime | None = None,
    ) -> WriteDecision:
        """A manual write. It passes the same privacy, dedup and supersede steps."""
        self._context("manual", session_id)
        candidate = MemoryCandidate(
            type=memory_type, text=text, key=key, value=value, importance=importance
        )
        provenance = Provenance(
            session_id=session_id,
            extractor="manual",
            observed_at=observed_at or self._clock.now(),
        )
        decision = self._writer.write(candidate, provenance)
        if decision.action == "rejected":
            self._log_rejection(None, decision.reason)
        return decision

    def edit(
        self,
        memory_id: str,
        text: str | None = None,
        value: str | None = None,
        importance: float | None = None,
    ) -> MemoryRecord:
        """Correct a memory by hand; a changed statement moves the old one to history."""
        self._context("manual", None)
        record = self._store.get(memory_id)
        if record is None:
            raise NotFoundError(memory_id)
        category = self._writer.privacy.category([text, value])
        if category is not None:
            self._log_rejection(None, f"privacy:{category}")
            raise PrivacyRejectedError(f"blocked category: {category}")
        now = self._clock.now()
        update: dict[str, object] = {"version": record.version + 1, "updated_at": now}
        if importance is not None:
            update["importance"] = importance
        new_text = record.text if text is None else text
        new_value = record.value if value is None else value
        if new_text != record.text or new_value != record.value:
            provenance = Provenance(session_id="manual", extractor="manual", observed_at=now)
            entry = HistoryEntry(
                value=record.value,
                text=record.text,
                version=record.version,
                valid_from=record.provenance.observed_at,
                valid_to=now,
                provenance=record.provenance,
            )
            limit = self._writer.config.history_limit
            update.update(
                text=new_text,
                value=new_value,
                provenance=provenance,
                confirmed=None,
                history=[*record.history, entry][-limit:] if limit > 0 else [],
                entities=extract_entities(new_text),
            )
        updated = MemoryRecord.model_validate({**record.model_dump(), **update})
        return self._store.update(updated, record.version)

    def forget(self, memory_id: str) -> list[str]:
        """Hard-delete a memory, or any summary that absorbed it. Returns deleted ids."""
        self._context("manual", None)
        deleted: list[str] = []
        if self._store.delete(memory_id):
            deleted.append(memory_id)
        for record in self._store.list_records(MemoryType.EPISODIC):
            if memory_id in record.supersedes and self._store.delete(record.id):
                deleted.append(record.id)
        return deleted

    def forget_matching(self, request: str) -> list[str]:
        self._context("manual", None)
        return self._writer.forget_matching(request)

    def sweep(self, now: datetime | None = None) -> ForgetReport:
        self._context("forget_policy", None)
        report = self._forgetter.sweep(now or self._clock.now())
        for memory_id in report.expired:
            self._event("expire", memory_id)
        for summary_id, sources in report.consolidated.items():
            self._event("consolidate", summary_id, sources=sources)
        return report

    def close(self) -> None:
        self._store.close()
