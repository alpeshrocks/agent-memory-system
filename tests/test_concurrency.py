"""Two real processes writing to one store: optimistic concurrency must lose nothing."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from agent_memory.factory import BACKENDS, open_store
from agent_memory.stores.base import VersionConflictError
from tests import concurrency_workers as workers
from tests.conftest import make_record

SPAWN = multiprocessing.get_context("spawn")


@pytest.mark.parametrize("backend", BACKENDS)
def test_stale_writer_is_refused(backend: str, tmp_path: Path) -> None:
    """Two handles on one store, as two sessions would hold."""
    first, second = open_store(backend, tmp_path), open_store(backend, tmp_path)
    try:
        first.add(make_record())
        mine, theirs = first.get("mem_a"), second.get("mem_a")
        assert mine is not None
        assert theirs is not None
        first.update(
            mine.model_copy(
                update={"value": "Porto", "text": "User lives in Porto.", "version": 2}
            ),
            1,
        )
        with pytest.raises(VersionConflictError):
            second.update(
                theirs.model_copy(
                    update={"value": "Faro", "text": "User lives in Faro.", "version": 2}
                ),
                1,
            )
        fresh = second.get("mem_a")
        assert fresh is not None
        assert (fresh.value, fresh.version) == ("Porto", 2)
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_processes_lose_no_update(backend: str, tmp_path: Path) -> None:
    times = 40
    store = open_store(backend, tmp_path)
    store.add(make_record(workers.COUNTER_ID, "Counter is 0.", "test.counter", "0"))
    store.close()
    with ProcessPoolExecutor(max_workers=2, mp_context=SPAWN) as pool:
        futures = [pool.submit(workers.increment, backend, str(tmp_path), times) for _ in range(2)]
        conflicts = [future.result(timeout=120) for future in futures]
    store = open_store(backend, tmp_path)
    try:
        record = store.get(workers.COUNTER_ID)
        assert record is not None
        assert record.value == str(2 * times), f"lost updates (conflicts seen: {conflicts})"
        assert record.version == 1 + 2 * times
        assert len(store.list_records()) == 1
    finally:
        store.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_sessions_writing_one_key_converge_on_the_latest_statement(
    backend: str, tmp_path: Path
) -> None:
    even, odd = list(range(0, 40, 2)), list(range(1, 40, 2))
    with ProcessPoolExecutor(max_workers=2, mp_context=SPAWN) as pool:
        left = pool.submit(workers.session_writes, backend, str(tmp_path), "alpha", even)
        right = pool.submit(workers.session_writes, backend, str(tmp_path), "beta", odd)
        actions = left.result(timeout=120) + right.result(timeout=120)
    assert "rejected" not in actions
    assert actions.count("added") == 1
    store = open_store(backend, tmp_path)
    try:
        [record] = store.list_records()
        assert record.value == "beta-city-039"
        assert record.provenance.session_id == "beta"
        assert len(record.history) == 3
        assert all(entry.value != record.value for entry in record.history)
        assert record.version == len(actions)
    finally:
        store.close()
