"""Numpy-backed vector index for semantic (cosine similarity) search."""

from __future__ import annotations

import json
import logging
import os
import time
import zipfile
import zlib
from typing import TYPE_CHECKING
from uuid import uuid4

from markdown_vault_mcp.providers import (
    EmbeddingRequestTooLargeError,
    embed_in_token_batches,
)

if TYPE_CHECKING:
    from pathlib import Path

    from markdown_vault_mcp.providers import EmbeddingProvider

try:
    import numpy as np

    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

logger = logging.getLogger(__name__)


class VectorIndexCompatibilityError(RuntimeError):
    """Raised when a persisted vector index is incompatible with current provider."""


# What reading a truncated or garbled file raises.  Not OSError: a volume that
# cannot be read now is not a corrupt file.
_UNREADABLE = (
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
)


def snapshot_path(base: Path) -> Path:
    """Return the one file a vector index is saved to for *base*.

    Every reader and writer names the file through this function, so a
    configured path with or without a suffix (``embeddings`` or
    ``embeddings.npy``) names the same file everywhere (AGO-1046 D1).

    Args:
        base: The configured embeddings path.

    Returns:
        ``base`` with its suffix replaced by ``.npz``.
    """
    return base.with_suffix(".npz")


def _legacy_paths(base: Path) -> tuple[Path, Path]:
    """Return the pre-AGO-1046 two-file pair (``.npy`` matrix, ``.json`` rows)."""
    return base.with_suffix(".npy"), base.with_suffix(".json")


def sweep_stale_temps(base: Path, *, max_age_s: float = 3600) -> int:
    """Remove temporary save files a killed writer left beside the snapshot.

    Only files older than *max_age_s* are removed, so another task's save
    in flight (two tasks share the file during a roll) is left alone.

    Args:
        base: The configured embeddings path.
        max_age_s: Minimum age, by modification time, of a removed file.

    Returns:
        Number of files removed.
    """
    target = snapshot_path(base)
    if not target.parent.is_dir():
        return 0
    cutoff = time.time() - max_age_s
    removed = 0
    for tmp in target.parent.glob(f"{target.name}.tmp-*"):
        try:
            if tmp.stat().st_mtime < cutoff:
                tmp.unlink()
                removed += 1
        except OSError as exc:
            logger.warning("sweep_stale_temps: could not remove %s — %s", tmp, exc)
    if removed:
        logger.info("sweep_stale_temps: removed %d stale temp file(s)", removed)
    return removed


def snapshot_exists(base: Path) -> bool:
    """Return whether a saved index exists for *base*, new file or legacy pair.

    Args:
        base: The configured embeddings path.

    Returns:
        ``True`` if :meth:`VectorIndex.load` has something to read.
    """
    if snapshot_path(base).exists():
        return True
    npy_path, json_path = _legacy_paths(base)
    return npy_path.exists() and json_path.exists()


def snapshot_row_count(base: Path) -> int | None:
    """Return the row count of the saved index for *base* without its matrix.

    Args:
        base: The configured embeddings path.

    Returns:
        The number of rows, or ``None`` if nothing is saved.

    Raises:
        OSError, ValueError: If the saved file cannot be read.
    """
    path = snapshot_path(base)
    if path.exists():
        with np.load(str(path), allow_pickle=False) as archive:
            payload = json.loads(archive["meta"].tobytes().decode("utf-8"))
    else:
        npy_path, json_path = _legacy_paths(base)
        if not (npy_path.exists() and json_path.exists()):
            return None
        with json_path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
    if isinstance(payload, list):
        return len(payload)
    return len(payload.get("rows", []))


class VectorIndex:
    """Cosine-similarity vector index backed by numpy.

    Stores embedding vectors as a 2-D numpy array (shape ``[n, dim]``)
    with normalised rows so that similarity queries reduce to a dot-product.
    A parallel ``list[dict]`` holds the per-row metadata.

    The index is serialised as one ``.npz`` file (see :func:`snapshot_path`)
    holding ``matrix`` (the embedding matrix) and ``meta`` (the row and
    index metadata as UTF-8 JSON bytes).  The file is replaced atomically,
    so a reader sees one writer's whole index.  The pre-AGO-1046 two-file
    format (``.npy`` + ``.json``) is still read when no ``.npz`` exists.

    Args:
        provider: Initialised :class:`~markdown_vault_mcp.providers.EmbeddingProvider`
            used to embed query strings at search time.

    Raises:
        ImportError: If ``numpy`` is not installed.
    """

    def __init__(self, provider: EmbeddingProvider) -> None:
        """Initialise an empty VectorIndex.

        Args:
            provider: Embedding provider used for query embedding.

        Raises:
            ImportError: If ``numpy`` is not installed.
        """
        if not _NUMPY_AVAILABLE:
            raise ImportError(
                "VectorIndex requires 'numpy'. "
                "Install it with: pip install 'markdown-vault-mcp[embeddings]'"
            )
        self._provider = provider
        # Shape: (0, dim) — will grow with each add() call.
        self._embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._metadata: list[dict] = []

    # ------------------------------------------------------------------
    # Class-method constructor
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path, provider: EmbeddingProvider) -> VectorIndex:
        """Load a VectorIndex saved by :meth:`save`.

        Reads :func:`snapshot_path` of *path*; if that file is absent,
        falls back to the legacy pair ``.npy`` + ``.json``.

        Args:
            path: The configured embeddings path.
            provider: Embedding provider to attach to the loaded index.

        Returns:
            A :class:`VectorIndex` populated with the stored embeddings
            and metadata.

        Raises:
            ImportError: If ``numpy`` is not installed.
            FileNotFoundError: If neither the file nor the legacy pair exists.
            VectorIndexCompatibilityError: If the stored provider/model
                differs from *provider*, or the matrix's row count differs
                from the metadata's (the caller rebuilds).
        """
        if not _NUMPY_AVAILABLE:
            raise ImportError(
                "VectorIndex requires 'numpy'. "
                "Install it with: pip install 'markdown-vault-mcp[embeddings]'"
            )

        npz_path = snapshot_path(path)
        embeddings: np.ndarray
        try:
            if npz_path.exists():
                with np.load(str(npz_path), allow_pickle=False) as archive:
                    embeddings = archive["matrix"]
                    payload = json.loads(archive["meta"].tobytes().decode("utf-8"))
            else:
                npy_path, json_path = _legacy_paths(path)
                embeddings = np.load(str(npy_path))
                with json_path.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                logger.info("VectorIndex.load: read the legacy pair at %s", npy_path)
        except _UNREADABLE as exc:
            raise VectorIndexCompatibilityError(
                f"Persisted index at {path} is corrupt ({type(exc).__name__}: {exc})."
            ) from exc

        metadata: list[dict]
        expected_provider = provider.provider_name
        expected_model = provider.model_name
        if isinstance(payload, list):
            metadata = payload
            logger.warning(
                "VectorIndex.load: legacy metadata format at %s without provider/model identity",
                path,
            )
        else:
            metadata = payload.get("rows", [])
            index_meta = payload.get("index_metadata", {})
            persisted_provider = index_meta.get("provider")
            persisted_model = index_meta.get("model")
            if (
                persisted_provider != expected_provider
                or persisted_model != expected_model
            ):
                raise VectorIndexCompatibilityError(
                    "Embedding provider/model mismatch for persisted index at "
                    f"{path}: stored provider={persisted_provider!r}, "
                    f"stored model={persisted_model!r}, "
                    f"current provider={expected_provider!r}, "
                    f"current model={expected_model!r}."
                )

        if embeddings.ndim != 2 or embeddings.shape[0] != len(metadata):
            raise VectorIndexCompatibilityError(
                f"Persisted index at {path} is misaligned: the matrix has "
                f"shape {embeddings.shape} but the metadata has "
                f"{len(metadata)} rows."
            )

        index = cls(provider)
        index._embeddings = embeddings
        index._metadata = metadata

        logger.info(
            "VectorIndex.load: loaded %d vectors from %s",
            len(metadata),
            path,
        )
        return index

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        """Number of embedding rows currently stored.

        Returns:
            Integer row count.
        """
        return len(self._metadata)

    def add(self, texts: list[str], metadata: list[dict]) -> int:
        """Embed ``texts`` and append rows to the index.

        Vectors are L2-normalised before storage so that similarity
        queries can use a plain dot product.

        If the provider raises during embedding, no state is modified —
        the index remains exactly as it was before the call.  Texts are
        sent in requests that stay under the provider's per-request token
        budget (see :func:`~markdown_vault_mcp.providers.embed_in_token_batches`).

        Args:
            texts: Texts to embed.  Length must equal ``len(metadata)``.
            metadata: Per-row dicts (keys: ``path``, ``title``, ``folder``,
                ``heading``, ``content``, ``start_line``).  Each dict is
                stored verbatim.  ``start_line`` is used by callers to
                resolve ties when sorting sections of the same document.

        Returns:
            Number of rows added.

        Raises:
            ValueError: If ``len(texts) != len(metadata)``, ``texts`` is
                empty, or the new vectors' dimension does not match the
                dimension of vectors already stored in the index.
            EmbeddingRequestTooLargeError: If one text exceeds the
                provider's per-request token cap on its own; ``.path`` names
                the document it came from.
            RuntimeError: Propagated from the embedding provider.
        """
        if len(texts) != len(metadata):
            raise ValueError(
                f"texts and metadata must have the same length "
                f"(got {len(texts)} vs {len(metadata)})"
            )
        if not texts:
            return 0

        # Embed first — do NOT mutate state until this succeeds.
        try:
            raw: list[list[float]] = embed_in_token_batches(self._provider, texts)
        except EmbeddingRequestTooLargeError as exc:
            raise EmbeddingRequestTooLargeError(
                exc.index, exc.__cause__ or exc, path=metadata[exc.index].get("path")
            ) from exc
        return self.add_vectors(raw, metadata)

    def add_vectors(self, raw_vectors: list[list[float]], metadata: list[dict]) -> int:
        """Append pre-computed embedding vectors to the index.

        Accepts raw (un-normalised) float vectors as returned by
        :meth:`~markdown_vault_mcp.providers.EmbeddingProvider.embed`.
        Vectors are L2-normalised before storage.

        Use this when embeddings have already been computed outside a
        critical lock section — the caller embeds outside the lock, then
        calls ``add_vectors`` inside the lock to perform only the fast
        numpy mutation.

        Args:
            raw_vectors: Pre-computed embeddings as a list of float lists
                (shape ``[n, dim]``).  Length must equal ``len(metadata)``.
            metadata: Per-row dicts (keys: ``path``, ``title``, ``folder``,
                ``heading``, ``content``, ``start_line``).  Each dict is
                stored verbatim.  ``start_line`` is used by callers to
                resolve ties when sorting sections of the same document.

        Returns:
            Number of rows added.

        Raises:
            ValueError: If ``len(raw_vectors) != len(metadata)`` or the
                vector dimension does not match the dimension of vectors
                already stored in the index.
        """
        if len(raw_vectors) != len(metadata):
            raise ValueError(
                f"raw_vectors and metadata must have the same length "
                f"(got {len(raw_vectors)} vs {len(metadata)})"
            )
        if not raw_vectors:
            return 0

        vectors = np.array(raw_vectors, dtype=np.float32)

        # L2-normalise each row.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero for zero-magnitude vectors.
        norms = np.where(norms == 0, 1.0, norms)
        vectors = vectors / norms

        if self._embeddings.size == 0:
            self._embeddings = vectors
        else:
            existing_dim = self._embeddings.shape[1]
            new_dim = vectors.shape[1]
            if new_dim != existing_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: existing index has dim={existing_dim}, "
                    f"but new vectors have dim={new_dim}. "
                    "All embeddings must use the same model and dimension."
                )
            self._embeddings = np.vstack([self._embeddings, vectors])

        self._metadata.extend(metadata)

        logger.debug(
            "VectorIndex.add_vectors: added %d rows (total=%d)",
            len(raw_vectors),
            self.count,
        )
        return len(raw_vectors)

    def search(self, query: str, *, limit: int = 10) -> list[dict]:
        """Return the top-k most similar chunks for ``query``.

        Args:
            query: Natural-language search string.
            limit: Maximum number of results to return.

        Returns:
            List of metadata dicts ordered by descending cosine similarity.
            Each dict contains all stored metadata fields plus a ``score``
            key (float in ``[-1, 1]``).

        Raises:
            RuntimeError: Propagated from the embedding provider.
        """
        if self.count == 0:
            logger.debug("VectorIndex.search: index empty, returning []")
            return []

        logger.debug(
            "VectorIndex.search: query=%r limit=%d index_size=%d",
            query,
            limit,
            self.count,
        )

        raw = self._provider.embed([query])
        q_vec = np.array(raw[0], dtype=np.float32)

        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm

        # Dot product against normalised rows = cosine similarity.
        scores: np.ndarray = self._embeddings @ q_vec

        k = min(limit, self.count)
        # argsort descending, then take the top-k indices.
        top_indices = np.argsort(scores)[::-1][:k]

        results: list[dict] = []
        for idx in top_indices:
            entry = dict(self._metadata[int(idx)])
            entry["score"] = float(scores[int(idx)])
            results.append(entry)

        logger.debug("VectorIndex.search: returning %d results", len(results))
        return results

    def search_by_path(self, path: str, *, limit: int = 10) -> list[dict]:
        """Return the top-k most similar chunks from *other* documents.

        Looks up the stored embedding vectors for ``path``, averages them
        if multiple chunks exist, and computes cosine similarity against
        all chunks from other documents (excludes self-matches).

        Args:
            path: Relative document path whose stored vectors to use.
            limit: Maximum number of results to return.

        Returns:
            List of metadata dicts ordered by descending cosine similarity.
            Each dict contains all stored metadata fields plus a ``score``
            key.  Returns ``[]`` if ``path`` has no stored embeddings or
            the index is empty.
        """
        if self.count == 0:
            return []

        # Gather indices for all chunks belonging to this document.
        doc_indices = [i for i, m in enumerate(self._metadata) if m.get("path") == path]
        if not doc_indices:
            return []

        # Average the document's chunk vectors to get a single query vector.
        doc_vectors = self._embeddings[doc_indices]
        q_vec = np.mean(doc_vectors, axis=0)
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm

        # Dot product against all stored vectors.
        scores: np.ndarray = self._embeddings @ q_vec

        # Build (score, index) pairs excluding chunks from the same document.
        candidates: list[tuple[float, int]] = []
        for i, score in enumerate(scores):
            if self._metadata[i].get("path") != path:
                candidates.append((float(score), i))

        # Sort descending by score and take top-k.
        candidates.sort(key=lambda x: x[0], reverse=True)
        top = candidates[: min(limit, len(candidates))]

        results: list[dict] = []
        for score, idx in top:
            entry = dict(self._metadata[idx])
            entry["score"] = score
            results.append(entry)

        logger.debug("VectorIndex.search_by_path: %s → %d results", path, len(results))
        return results

    def delete_by_path(self, path: str) -> int:
        """Remove all rows for a given document path.

        Args:
            path: Relative document path (e.g. ``"Journal/note.md"``).

        Returns:
            Number of rows removed.
        """
        if self.count == 0:
            return 0

        keep_mask = np.array(
            [m.get("path") != path for m in self._metadata], dtype=bool
        )
        removed = int(np.sum(~keep_mask))

        if removed == 0:
            return 0

        if np.all(~keep_mask):
            # All rows belong to this path — reset to empty.
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            self._metadata = []
        else:
            self._embeddings = self._embeddings[keep_mask]
            self._metadata = [
                m for m, keep in zip(self._metadata, keep_mask, strict=True) if keep
            ]

        logger.debug(
            "VectorIndex.delete_by_path: removed %d rows for %s (remaining=%d)",
            removed,
            path,
            self.count,
        )
        return removed

    def save(self, path: Path) -> None:
        """Persist the index to one file, replaced atomically.

        Writes :func:`snapshot_path` of *path*: the matrix and the metadata
        go to a uniquely named temporary file in the same directory, which
        is flushed, fsynced and then moved over the target with
        :func:`os.replace`.  Two writers never share a temporary file, and
        a reader sees either the previous file or this one, whole.  An
        empty index is saved as a zero-row array.

        Args:
            path: The configured embeddings path.  Parent directory must
                exist.

        Raises:
            ValueError: If the matrix's row count differs from the
                metadata's; nothing is written.
        """
        if self._embeddings.shape[0] != len(self._metadata):
            raise ValueError(
                f"Refusing to save a misaligned vector index: the matrix has "
                f"{self._embeddings.shape[0]} rows but the metadata has "
                f"{len(self._metadata)} rows."
            )
        target = snapshot_path(path)
        matrix = (
            self._embeddings
            if self._embeddings.size
            else np.empty((0, 0), dtype=np.float32)
        )
        payload = {
            "rows": self._metadata,
            "index_metadata": {
                "provider": self._provider.provider_name,
                "model": self._provider.model_name,
                "dimension": (
                    int(self._embeddings.shape[1]) if self._embeddings.ndim == 2 else 0
                ),
            },
        }
        meta = np.frombuffer(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"), dtype=np.uint8
        )

        tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}-{uuid4().hex}")
        try:
            with tmp.open("wb") as fh:
                np.savez(fh, matrix=matrix, meta=meta)
                fh.flush()
                os.fsync(fh.fileno())
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

        logger.info(
            "VectorIndex.save: saved %d vectors to %s",
            self.count,
            target,
        )
