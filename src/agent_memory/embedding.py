"""Embedders for the vector back end.

`HashingEmbedder` is deterministic and has no model file, which makes it the
embedder for tests and for an offline comparison row. `FastEmbedEmbedder` runs a
small ONNX sentence-embedding model locally through the `fastembed` library.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

from agent_memory.textutil import content_terms

if TYPE_CHECKING:
    from fastembed import TextEmbedding

Vectors = NDArray[np.float32]
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> Vectors: ...

    def embed_query(self, text: str) -> Vectors: ...


def _bucket(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    number = int.from_bytes(digest, "big")
    return number % dimension, 1.0 if (number >> 63) & 1 else -1.0


class HashingEmbedder:
    """Signed feature hashing of word stems and character trigrams.

    It captures lexical overlap and small spelling variation, nothing semantic.
    That is the point: it is the control against which a learned model is compared.
    """

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self.dimension = dimension
        self.name = f"hashing-{dimension}"

    def _features(self, text: str) -> list[tuple[str, float]]:
        features: list[tuple[str, float]] = []
        for term in content_terms(text):
            features.append((f"w:{term}", 1.0))
            padded = f"^{term}$"
            features.extend((f"c:{padded[i : i + 3]}", 0.3) for i in range(len(padded) - 2))
        return features

    def embed(self, texts: Sequence[str]) -> Vectors:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text):
                column, sign = _bucket(feature, self.dimension)
                matrix[row, column] += sign * weight
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0.0:
                matrix[row] /= norm
        return matrix

    def embed_query(self, text: str) -> Vectors:
        row: Vectors = self.embed([text])[0]
        return row


class FastEmbedEmbedder:
    """A local ONNX embedding model. The model is loaded on first use."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
        threads: int = 2,
        dimension: int = 384,
    ) -> None:
        self.name = f"fastembed:{model_name}"
        self.dimension = dimension
        self._model_name = model_name
        self._cache_dir = cache_dir or default_cache_dir()
        self._threads = threads
        self._model: TextEmbedding | None = None

    def _load(self) -> TextEmbedding:
        if self._model is None:
            from fastembed import TextEmbedding  # noqa: PLC0415 - optional dependency

            self._model = TextEmbedding(
                self._model_name, cache_dir=str(self._cache_dir), threads=self._threads
            )
        return self._model

    @staticmethod
    def _normalised(rows: Iterable[NDArray[Any]]) -> Vectors:
        matrix = np.asarray(list(rows), dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (matrix / norms).astype(np.float32)

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._normalised(self._load().passage_embed(list(texts)))

    def embed_query(self, text: str) -> Vectors:
        row: Vectors = self._normalised(self._load().query_embed(text))[0]
        return row


def default_cache_dir() -> Path:
    return Path(os.environ.get("AGENTMEM_MODEL_CACHE", ".cache/fastembed"))


def make_embedder(name: str) -> Embedder:
    """`hash` or `fastembed`, optionally `fastembed:<model name>`."""
    if name in {"hash", "hashing"}:
        return HashingEmbedder()
    if name == "fastembed":
        return FastEmbedEmbedder()
    if name.startswith("fastembed:"):
        return FastEmbedEmbedder(model_name=name.split(":", 1)[1])
    raise ValueError(f"unknown embedder {name!r}; use 'hash' or 'fastembed'")
