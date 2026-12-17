"""Open a back end by name. The one place that knows how the three are laid out on disk."""

from __future__ import annotations

from pathlib import Path

from agent_memory.embedding import Embedder, make_embedder
from agent_memory.stores.base import MemoryStore
from agent_memory.stores.file_store import FileStore
from agent_memory.stores.graph_store import GraphStore
from agent_memory.stores.vector_store import VectorStore

BACKENDS = ("file", "vector", "graph")


def open_store(backend: str, root: Path, embedder: Embedder | str = "hash") -> MemoryStore:
    if backend == "file":
        return FileStore(root / "memories")
    if backend == "vector":
        chosen = make_embedder(embedder) if isinstance(embedder, str) else embedder
        return VectorStore(root / "vector.sqlite", chosen)
    if backend == "graph":
        return GraphStore(root / "graph.sqlite")
    raise ValueError(f"unknown backend {backend!r}; choose from {', '.join(BACKENDS)}")
