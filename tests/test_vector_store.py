from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agent_memory.embedding import FastEmbedEmbedder, HashingEmbedder, make_embedder
from agent_memory.factory import open_store
from agent_memory.stores.vector_store import EmbedderMismatchError, VectorStore
from tests.conftest import make_record


def test_hashing_embedder_is_deterministic_and_unit_length() -> None:
    embedder = HashingEmbedder()
    first = embedder.embed(["User lives in Lisbon.", "User likes oolong tea."])
    second = embedder.embed(["User lives in Lisbon.", "User likes oolong tea."])
    assert first.shape == (2, 256)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, rtol=1e-5)
    assert embedder.embed([]).shape == (0, 256)
    np.testing.assert_array_equal(embedder.embed([""])[0], np.zeros(256, dtype=np.float32))


def test_hashing_embedder_ranks_related_text_higher() -> None:
    embedder = HashingEmbedder()
    query = embedder.embed_query("Which city does the user live in?")
    related, unrelated = embedder.embed(
        ["User lives in Lisbon.", "User's favourite tea is oolong."]
    )
    assert float(related @ query) > float(unrelated @ query)


def test_make_embedder_names() -> None:
    assert make_embedder("hash").name == "hashing-256"
    lazy = make_embedder("fastembed")
    assert isinstance(lazy, FastEmbedEmbedder)
    assert (lazy.name, lazy.dimension) == ("fastembed:BAAI/bge-small-en-v1.5", 384)
    with pytest.raises(ValueError, match="unknown embedder"):
        make_embedder("word2vec")


def test_vectors_follow_the_record(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "v.sqlite", HashingEmbedder())
    record = store.add(make_record())
    assert store.has_embedding(record.id)
    assert [hit.record.text for hit in store.search("Lisbon", 3)] == ["User lives in Lisbon."]
    moved = record.model_copy(
        update={"text": "User lives in Tallinn.", "value": "Tallinn", "version": 2}
    )
    store.update(moved, 1)
    top = store.search("Tallinn", 3)[0]
    assert top.record.text == "User lives in Tallinn."
    store.delete(record.id)
    assert not store.has_embedding(record.id)
    store.close()


def test_store_refuses_a_different_embedder_until_reindexed(tmp_path: Path) -> None:
    path = tmp_path / "v.sqlite"
    store = VectorStore(path, HashingEmbedder(256))
    store.add(make_record())
    store.close()
    with pytest.raises(EmbedderMismatchError, match="reindex"):
        VectorStore(path, HashingEmbedder(128))
    store = VectorStore(path, HashingEmbedder(256))
    assert store.reindex(HashingEmbedder(128)) == 1
    store.close()
    reopened = VectorStore(path, HashingEmbedder(128))
    assert reopened.search("Lisbon", 1)[0].record.id == "mem_a"
    reopened.close()


def test_records_survive_reopening(tmp_path: Path) -> None:
    first = open_store("vector", tmp_path)
    first.add(make_record())
    first.close()
    second = open_store("vector", tmp_path)
    assert [record.id for record in second.list_records()] == ["mem_a"]
    second.close()
    with pytest.raises(ValueError, match="unknown backend"):
        open_store("redis", tmp_path)


@pytest.mark.network
def test_fastembed_model_embeds_and_ranks() -> None:
    """Needs the ONNX model (downloaded once, about 64 MB). Deselect with -m 'not network'."""
    embedder = make_embedder("fastembed")
    vectors = embedder.embed(["User lives in Lisbon.", "User's favourite tea is oolong."])
    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-4)
    query = embedder.embed_query("Which city is the user based in?")
    assert float(vectors[0] @ query) > float(vectors[1] @ query)
