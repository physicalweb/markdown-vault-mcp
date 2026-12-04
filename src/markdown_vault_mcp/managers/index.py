"""Index build, reindex, embedding, and deferred-flush manager.

Handles FTS index construction, incremental reindexing via
:class:`~markdown_vault_mcp.tracker.ChangeTracker`, vector embedding
lifecycle, and the two-phase deferred embedding flush — all with
dependency injection and no back-reference to :class:`Collection`.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from markdown_vault_mcp.fts_index import _derive_folder
from markdown_vault_mcp.providers import (
    EmbeddingRequestTooLargeError,
    embed_in_token_batches,
)
from markdown_vault_mcp.scanner import parse_note, scan_directory
from markdown_vault_mcp.types import IndexStats, ParsedNote, ReindexResult
from markdown_vault_mcp.utils import is_path_excluded
from markdown_vault_mcp.utils.fs import GLOB_SYMLINK_KWARGS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from markdown_vault_mcp.fts_index import FTSIndex
    from markdown_vault_mcp.providers import EmbeddingProvider
    from markdown_vault_mcp.scanner import ChunkStrategy
    from markdown_vault_mcp.tracker import ChangeTracker
    from markdown_vault_mcp.vector_index import VectorIndex

logger = logging.getLogger(__name__)

# Maximum chunks per embedding provider call.  Keeps memory bounded during
# build_embeddings() — FastEmbed/ONNX can allocate pathologically large buffers
# when the entire corpus is sent in one batch (see issue #159).
_EMBEDDING_BATCH_SIZE = 4


def _content_hash(text: str) -> str:
    """Return the key a persisted vector is reused by: ``sha256(content)``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Seconds between automatic background flushes of dirty embeddings to disk.
# Write operations mark documents as dirty; the flush re-embeds them in bulk.
_EMBEDDING_FLUSH_INTERVAL = 30

# Newly embedded chunks between forced snapshot writes during
# build_embeddings(), so a build that fails part-way keeps what it embedded
# (AGO-1046).  ``0`` disables checkpoints (one write at the end, as upstream).
_EMBEDDING_CHECKPOINT_EVERY_CHUNKS = 5000


class IndexManager:
    """Manages index building, reindexing, and embedding lifecycle.

    Args:
        fts: The FTS index to populate and query.
        tracker: Hash-based change tracker for incremental reindexing.
        source_dir: Absolute path to the vault root directory.
        embeddings_path: Configured embeddings path; the index is saved
            to :func:`~markdown_vault_mcp.vector_index.snapshot_path` of it.
            ``None`` disables embedding support.
        embedding_provider: Provider used to generate embeddings.
        write_lock: Shared re-entrant lock serialising write operations.
        chunk_strategy: Strategy for splitting documents into chunks.
        exclude_patterns: Glob patterns for paths to exclude from indexing.
        required_frontmatter: If provided, documents missing any listed
            field are excluded from the index entirely.
        indexed_frontmatter_fields: Frontmatter keys promoted to the
            ``document_tags`` table for structured filtering.
        get_vectors: Callback returning the current
            :class:`~markdown_vault_mcp.vector_index.VectorIndex` (or
            ``None``).
        set_vectors: Callback to set the vector index on the owner.
        save_interval_s: Minimum seconds between in-task snapshot writes.
            ``0`` (default) writes on every change, as upstream.  Within
            the interval a change only marks the snapshot pending; it is
            written at the next change after the interval, at each build
            checkpoint, at the end of a build, and by
            :meth:`persist_pending` (called on close).
        checkpoint_every_chunks: Newly embedded chunks between forced
            snapshot writes during :meth:`build_embeddings` (checked after
            each batch).  ``0`` disables checkpoints.
        clock: Monotonic clock for the interval; injectable for tests.
    """

    def __init__(
        self,
        fts: FTSIndex,
        tracker: ChangeTracker,
        source_dir: Path,
        *,
        embeddings_path: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        write_lock: threading.RLock,
        chunk_strategy: ChunkStrategy,
        exclude_patterns: list[str] | None = None,
        required_frontmatter: list[str] | None = None,
        indexed_frontmatter_fields: list[str] | None = None,
        get_vectors: Callable[[], VectorIndex | None],
        set_vectors: Callable[[VectorIndex | None], None],
        save_interval_s: float = 0,
        checkpoint_every_chunks: int = _EMBEDDING_CHECKPOINT_EVERY_CHUNKS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fts = fts
        self._tracker = tracker
        self._source_dir = source_dir
        self._embeddings_path = embeddings_path
        self._embedding_provider = embedding_provider
        self._write_lock = write_lock
        self._chunk_strategy = chunk_strategy
        self._exclude_patterns = exclude_patterns
        self._required_frontmatter = required_frontmatter
        self._indexed_frontmatter_fields: list[str] = indexed_frontmatter_fields or []
        self._get_vectors = get_vectors
        self._set_vectors = set_vectors
        self._save_interval_s = save_interval_s
        self._checkpoint_every_chunks = max(0, checkpoint_every_chunks)
        self._clock = clock

        # Debounced snapshot state (AGO-1046).  Guarded by _write_lock.
        self._last_save_at: float | None = None
        self._snapshot_pending = False

        # Deferred embedding state.
        self._dirty_embeddings: set[str] = set()
        self._embedding_flush_timer: threading.Timer | None = None
        self._embedding_flush_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_path_excluded(self, path: str) -> bool:
        """Check whether *path* matches any configured exclude pattern.

        Args:
            path: Relative POSIX path string.

        Returns:
            ``True`` if the path matches any pattern in
            ``self._exclude_patterns``.
        """
        return is_path_excluded(path, self._exclude_patterns)

    def _require_vectors(self) -> None:
        """Raise ValueError if embedding support is not configured."""
        if self._embedding_provider is None or self._embeddings_path is None:
            raise ValueError(
                "Embeddings require both 'embedding_provider' and "
                "'embeddings_path' to be configured."
            )

    def _persist(self, vectors: VectorIndex, *, force: bool = False) -> None:
        """Write the snapshot now, or mark it pending (AGO-1046).

        Every in-task save goes through here.  It writes when *force*, when
        ``save_interval_s`` is ``0``, when nothing was written yet in this
        process, or when the interval has passed since the last write;
        otherwise it only marks the snapshot pending.  The snapshot is a
        cache keyed by content (see :meth:`build_embeddings`), so a
        held-back write costs the next start a re-embed, not correctness.

        Args:
            vectors: The live index to write.
            force: Write regardless of the interval.

        Raises:
            Exception: Propagated from :meth:`VectorIndex.save`; the
                snapshot then stays pending.
        """
        if self._embeddings_path is None:
            return
        with self._write_lock:
            now = self._clock()
            due = (
                force
                or self._save_interval_s <= 0
                or self._last_save_at is None
                or now - self._last_save_at >= self._save_interval_s
            )
            self._snapshot_pending = True
            if not due:
                return
            vectors.save(self._embeddings_path)
            self._last_save_at = now
            self._snapshot_pending = False

    def persist_pending(self) -> None:
        """Write the snapshot if the debounce is holding a change back.

        Called by :meth:`Collection.close`.
        """
        with self._write_lock:
            vectors = self._get_vectors()
            if self._snapshot_pending and vectors is not None:
                self._persist(vectors, force=True)

    def _load_vectors(self) -> VectorIndex:
        """Load or return the cached VectorIndex.

        Returns:
            A :class:`~markdown_vault_mcp.vector_index.VectorIndex` instance.
        """
        vectors = self._get_vectors()
        if vectors is not None:
            return vectors

        from markdown_vault_mcp.vector_index import (
            VectorIndex,
            VectorIndexCompatibilityError,
            snapshot_exists,
            sweep_stale_temps,
        )

        if self._embeddings_path is None or self._embedding_provider is None:
            raise RuntimeError(
                "_require_vectors() must be called before _load_vectors()"
            )

        # First read from disk in this process: clear temp files a killed
        # writer left behind (AGO-1046).
        sweep_stale_temps(self._embeddings_path)

        if snapshot_exists(self._embeddings_path):
            try:
                vi = VectorIndex.load(self._embeddings_path, self._embedding_provider)
                self._set_vectors(vi)
                logger.info("Loaded vector index from %s", self._embeddings_path)
            except VectorIndexCompatibilityError as exc:
                logger.warning("%s Rebuilding embeddings.", exc)
                self.build_embeddings(force=True)
                if self._get_vectors() is None:
                    raise ValueError(
                        "Failed to rebuild vector index after a compatibility error."
                    ) from exc
        else:
            vi = VectorIndex(self._embedding_provider)
            self._set_vectors(vi)
            logger.info("No vector index on disk; created empty VectorIndex")

        result = self._get_vectors()
        if result is None:
            raise ValueError(
                "Failed to rebuild vector index after a compatibility error."
            )
        return result

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def build_index(self, *, force: bool = False) -> IndexStats:
        """Scan source_dir and build the FTS index.

        If the index already contains documents and *force* is ``False``,
        this is a no-op.  ``force=True`` drops all existing data and rebuilds
        from scratch.

        Note: the caller is responsible for setting any ``_initialized``
        flag after this method returns.

        Args:
            force: When ``True``, drop and rebuild the index unconditionally.

        Returns:
            :class:`~markdown_vault_mcp.types.IndexStats` describing what
            was indexed.
        """
        if force:
            logger.info("build_index(force=True): dropping and rebuilding index")
            for row in self._fts.list_notes():
                self._fts.delete_by_path(row["path"])

        logger.info("build_index: scanning %s", self._source_dir)

        notes = list(
            scan_directory(
                self._source_dir,
                required_frontmatter=self._required_frontmatter,
                chunk_strategy=self._chunk_strategy,
                exclude_patterns=self._exclude_patterns,
            )
        )

        total_chunks = 0
        errored = 0
        for note in notes:
            try:
                total_chunks += self._fts.upsert_note(note)
            except Exception:
                errored += 1
                logger.warning(
                    "build_index: failed to index %s",
                    note.path,
                    exc_info=True,
                )

        # Purge stale excluded docs from a persistent index that was built
        # before exclude_patterns were configured (upgrade scenario, #255).
        indexed_paths = {note.path for note in notes}
        if self._exclude_patterns:
            vectors = self._get_vectors()
            if (
                vectors is None
                and self._embedding_provider is not None
                and self._embeddings_path is not None
            ):
                self._load_vectors()
                vectors = self._get_vectors()

            purged = 0
            for row in self._fts.list_notes():
                if row["path"] not in indexed_paths and self._is_path_excluded(
                    row["path"]
                ):
                    self._fts.delete_by_path(row["path"])
                    if vectors is not None:
                        vectors.delete_by_path(row["path"])
                    purged += 1

            if purged and vectors is not None and self._embeddings_path is not None:
                self._persist(vectors)

        # Count how many files were skipped due to required_frontmatter.
        all_files = list(self._source_dir.glob("**/*.md", **GLOB_SYMLINK_KWARGS))
        skipped = len(all_files) - len(notes)

        # Resolve vault-wide wikilinks now that all documents are indexed.
        self._fts.resolve_vault_wikilinks()

        # Update tracker state so reindex() knows the baseline.
        self._tracker.update_state(notes)

        if errored:
            logger.warning(
                "build_index: indexed %d documents, %d chunks (%d skipped, %d errors)",
                len(notes) - errored,
                total_chunks,
                skipped,
                errored,
            )
        else:
            logger.info(
                "build_index: indexed %d documents, %d chunks (%d skipped)",
                len(notes),
                total_chunks,
                skipped,
            )
        return IndexStats(
            documents_indexed=len(notes) - errored,
            chunks_indexed=total_chunks,
            skipped=max(skipped, 0),
        )

    # ------------------------------------------------------------------
    # Incremental reindex
    # ------------------------------------------------------------------

    def reindex(self) -> ReindexResult:
        """Incrementally update the index based on file changes.

        Uses :class:`~markdown_vault_mcp.tracker.ChangeTracker` to detect
        which files have been added, modified, or deleted since the last
        scan.  Only changed files are re-parsed and re-indexed.  Files
        matching ``exclude_patterns`` are skipped, and any previously indexed
        documents that now match the patterns are purged.

        Thread-safety: the filesystem scan runs without holding
        ``_write_lock`` (read-only), then the mutation phase acquires the
        lock to prevent races with concurrent write/edit/delete/rename
        operations.

        The full-text index is refreshed independently of embeddings: a
        provider failure while re-embedding one document is recorded in
        ``embeddings_failed`` (its stale vectors are dropped) and never
        aborts the reindex, so ``search`` / ``list_documents`` are current
        after a pull even when the embedding leg is down (AGO-576).

        Returns:
            :class:`~markdown_vault_mcp.types.ReindexResult` with counts
            of changes applied and the paths whose embeddings failed.
        """
        # Phase 1: scan (outside lock — read-only filesystem walk + hashing).
        changes = self._tracker.detect_changes(self._source_dir)
        logger.info(
            "reindex: %d added, %d modified, %d deleted, %d unchanged",
            len(changes.added),
            len(changes.modified),
            len(changes.deleted),
            changes.unchanged,
        )

        # Pre-parse notes outside the lock to minimise lock hold time.
        parsed: list[tuple[str, ParsedNote]] = []
        for path in changes.added + changes.modified:
            if self._is_path_excluded(path):
                logger.debug("reindex: excluding %s (matched exclude pattern)", path)
                continue

            abs_path = self._source_dir / path
            try:
                note = parse_note(abs_path, self._source_dir, self._chunk_strategy)
            except (UnicodeDecodeError, OSError) as exc:
                logger.warning("reindex: skipping %s — %s", path, exc)
                continue
            except Exception as exc:
                logger.warning(
                    "reindex: skipping %s — parse error (%s)",
                    path,
                    exc,
                    exc_info=True,
                )
                continue

            if self._required_frontmatter:
                missing = [
                    f for f in self._required_frontmatter if f not in note.frontmatter
                ]
                if missing:
                    logger.info(
                        "reindex: skipping %s — missing frontmatter: %s",
                        path,
                        missing,
                    )
                    continue

            parsed.append((path, note))

        # Phase 2: apply mutations (inside lock).
        with self._write_lock:
            vectors = self._get_vectors()

            for path in changes.deleted:
                self._fts.delete_by_path(path)
                if vectors is not None:
                    vectors.delete_by_path(path)

            # Purge stale excluded docs (issue #255).
            stale_excluded = 0
            if self._exclude_patterns:
                if (
                    vectors is None
                    and self._embedding_provider is not None
                    and self._embeddings_path is not None
                ):
                    self._load_vectors()
                    vectors = self._get_vectors()

                for row in self._fts.list_notes():
                    if self._is_path_excluded(row["path"]):
                        self._fts.delete_by_path(row["path"])
                        if vectors is not None:
                            vectors.delete_by_path(row["path"])
                        stale_excluded += 1
                if stale_excluded:
                    logger.info(
                        "reindex: purged %d stale excluded document(s)",
                        stale_excluded,
                    )

            indexed_added = 0
            indexed_modified = 0
            embeddings_failed: list[str] = []
            added_set = set(changes.added)

            for path, note in parsed:
                try:
                    self._fts.upsert_note(note)
                except Exception:
                    logger.warning("reindex: failed to index %s", path, exc_info=True)
                    continue
                if path in added_set:
                    indexed_added += 1
                else:
                    indexed_modified += 1

                if vectors is not None and self._embeddings_path is not None:
                    vectors.delete_by_path(note.path)
                    texts = [c.content for c in note.chunks]
                    meta = [
                        {
                            "path": note.path,
                            "title": note.title,
                            "folder": _derive_folder(note.path),
                            "heading": c.heading,
                            "content": c.content,
                            "start_line": c.start_line,
                        }
                        for c in note.chunks
                    ]
                    if texts:
                        try:
                            vectors.add(texts, meta)
                        except Exception as exc:
                            # FTS for this note is already fresh; only its
                            # vectors are missing.  Never abort the reindex.
                            logger.warning(
                                "reindex: embedding failed for %s — %s", path, exc
                            )
                            embeddings_failed.append(path)

            if vectors is not None and self._embeddings_path is not None:
                try:
                    self._persist(vectors)
                except Exception:
                    logger.exception(
                        "reindex: could not save the vector index to %s",
                        self._embeddings_path,
                    )

            # Re-resolve vault-wide wikilinks.
            self._fts.resolve_vault_wikilinks()

            # Rebuild tracker state from current FTS index contents.
            state_notes: list[ParsedNote] = [
                ParsedNote(
                    path=r["path"],
                    frontmatter={},
                    title=r["title"],
                    chunks=[],
                    content_hash=r["content_hash"],
                    modified_at=r["modified_at"],
                )
                for r in self._fts.list_notes()
            ]
            self._tracker.update_state(state_notes)

        if embeddings_failed:
            logger.warning(
                "reindex: full-text index refreshed but %d document(s) could not "
                "be re-embedded: %s",
                len(embeddings_failed),
                embeddings_failed,
            )
        return ReindexResult(
            added=indexed_added,
            modified=indexed_modified,
            deleted=len(changes.deleted),
            unchanged=changes.unchanged,
            embeddings_failed=embeddings_failed,
        )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def build_embeddings(self, *, force: bool = False) -> int:
        """Build the vector index from all chunks currently in the FTS index.

        Without *force*, a persisted snapshot is a cache keyed by content
        (AGO-1046): each current chunk whose ``sha256(content)`` matches a
        loaded row reuses that row's vector under the chunk's **current**
        metadata, only the misses are embedded, and every loaded row no
        current chunk matched is dropped.  A snapshot from another
        provider/model is refused by :meth:`VectorIndex.load` and rebuilt.

        Thread-safety: the reconcile (reading the live index, copying the
        reused rows, swapping in the new index) holds ``_write_lock``, so a
        concurrent reindex or flush cannot shift rows under it.  Embedding
        runs outside the lock; each batch's vectors are appended under it,
        as in :meth:`flush_dirty_embeddings`.

        Args:
            force: If ``True``, rebuild from scratch even if a vector index
                already exists on disk.

        Returns:
            Number of chunks newly embedded (``0`` when every chunk reused
            a persisted vector).

        Raises:
            ValueError: If ``embedding_provider`` or ``embeddings_path`` is
                not configured.
        """
        self._require_vectors()

        # _require_vectors() guarantees these are not None.
        if self._embeddings_path is None or self._embedding_provider is None:
            raise RuntimeError(
                "_require_vectors() must be called before build_embeddings()"
            )

        from markdown_vault_mcp.vector_index import VectorIndex

        if not force:
            # Reads the snapshot from disk when nothing is live yet; the
            # live index is re-read under the lock below.
            self._load_vectors()

        rows = self._fts.list_notes()
        num_notes = len(rows)
        logger.info("build_embeddings: parsing %d notes into chunks", num_notes)
        texts: list[str] = []
        meta: list[dict[str, Any]] = []

        for i, row in enumerate(rows, 1):
            path = row["path"]
            title = row["title"]
            folder = row["folder"]
            abs_path = self._source_dir / path
            try:
                note = parse_note(abs_path, self._source_dir, self._chunk_strategy)
            except (UnicodeDecodeError, OSError) as exc:
                logger.warning("build_embeddings: skipping %s — %s", path, exc)
                continue
            for chunk in note.chunks:
                texts.append(chunk.content)
                meta.append(
                    {
                        "path": path,
                        "title": title,
                        "folder": folder,
                        "heading": chunk.heading,
                        "content": chunk.content,
                        "start_line": chunk.start_line,
                    }
                )
            if i % 100 == 0 or i == num_notes:
                logger.info(
                    "build_embeddings: parsed %d/%d notes (%d chunks so far)",
                    i,
                    num_notes,
                    len(texts),
                )

        vectors = VectorIndex(self._embedding_provider)
        with self._write_lock:
            loaded = None if force else self._get_vectors()
            reconciled = loaded is not None and loaded.count > 0
            if loaded is not None and reconciled:
                texts, meta = self._reuse_loaded_rows(loaded, vectors, texts, meta)
            # Swapping in the new index releases the loaded matrix before
            # embedding starts: the reused rows are already copied.
            del loaded
            self._set_vectors(vectors)

        # Use provider-recommended batch size: defaults to 4 (FastEmbed/ONNX
        # memory safe) but OpenAI/Ollama can override to amortize HTTP
        # round-trip overhead. Falls back to the legacy constant when the
        # provider doesn't expose `recommended_batch_size` (older versions).
        batch_size = getattr(
            vectors._provider, "recommended_batch_size", _EMBEDDING_BATCH_SIZE
        ) if hasattr(vectors, "_provider") else _EMBEDDING_BATCH_SIZE
        total = len(texts)
        embedded = 0
        since_checkpoint = 0
        skipped_paths: list[str] = []
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_texts = texts[start:end]
            batch_meta = meta[start:end]
            # A single chunk over the provider's token cap is dropped and
            # named; the rest of the batch still lands (AGO-576).
            raw: list[list[float]] = []
            while batch_texts:
                try:
                    # Embed outside the lock; append under it.
                    raw = embed_in_token_batches(self._embedding_provider, batch_texts)
                    break
                except EmbeddingRequestTooLargeError as exc:
                    logger.warning(
                        "build_embeddings: skipping a chunk of %s — %s",
                        batch_meta[exc.index].get("path"),
                        exc,
                    )
                    skipped_paths.append(str(batch_meta[exc.index].get("path")))
                    del batch_texts[exc.index]
                    del batch_meta[exc.index]
            if batch_texts:
                with self._write_lock:
                    vectors.add_vectors(raw, batch_meta)
                embedded += len(batch_texts)
                since_checkpoint += len(batch_texts)
            logger.info(
                "build_embeddings: embedded chunks %d-%d of %d",
                start + 1,
                end,
                total,
            )
            if (
                self._checkpoint_every_chunks > 0
                and since_checkpoint >= self._checkpoint_every_chunks
                and end < total
            ):
                self._persist(vectors, force=True)
                since_checkpoint = 0
                logger.info(
                    "build_embeddings: checkpoint saved %d chunks", vectors.count
                )
        if skipped_paths:
            logger.warning(
                "build_embeddings: %d chunk(s) exceeded the embedding request "
                "token cap and were not embedded: %s",
                len(skipped_paths),
                sorted(set(skipped_paths)),
            )

        if vectors.count > 0 or reconciled:
            self._persist(vectors, force=True)
            logger.info(
                "build_embeddings: embedded %d chunks and saved %d",
                embedded,
                vectors.count,
            )
        else:
            logger.info("build_embeddings: nothing to embed")
        return embedded

    def _reuse_loaded_rows(
        self,
        loaded: VectorIndex,
        target: VectorIndex,
        texts: list[str],
        meta: list[dict[str, Any]],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Copy into *target* every loaded vector a current chunk can reuse.

        Loaded rows are keyed by ``sha256(content)``; each current chunk
        that matches takes the loaded vector with its own current metadata
        (path, title, folder, heading, start line), so two files with the
        same chunk keep one row each.  Loaded rows whose content no current
        chunk has are dropped.

        Args:
            loaded: The index read from the snapshot.
            target: The empty index to fill.
            texts: Every current chunk's text.
            meta: Every current chunk's metadata, parallel to *texts*.

        Returns:
            The texts and metadata of the chunks still to embed.
        """
        loaded_hashes = [_content_hash(m.get("content", "")) for m in loaded._metadata]
        by_hash: dict[str, int] = {}
        for row, key in enumerate(loaded_hashes):
            by_hash.setdefault(key, row)

        reused_rows: list[int] = []
        reused_meta: list[dict[str, Any]] = []
        miss_texts: list[str] = []
        miss_meta: list[dict[str, Any]] = []
        current_hashes: set[str] = set()
        for text, chunk_meta in zip(texts, meta, strict=True):
            key = _content_hash(text)
            current_hashes.add(key)
            hit = by_hash.get(key)
            if hit is None:
                miss_texts.append(text)
                miss_meta.append(chunk_meta)
            else:
                reused_rows.append(hit)
                reused_meta.append(chunk_meta)

        if reused_rows:
            target._embeddings = loaded._embeddings[reused_rows]
            target._metadata = reused_meta
        dropped = sum(1 for key in loaded_hashes if key not in current_hashes)
        logger.info(
            "build_embeddings: reconcile reused %d, embedded %d, dropped %d",
            len(reused_rows),
            len(miss_texts),
            dropped,
        )
        return miss_texts, miss_meta

    def embeddings_status(self) -> dict[str, Any]:
        """Return status information about the vector index.

        Returns:
            Dict with keys ``provider``, ``chunk_count``, ``path``,
            ``available``.
        """
        if self._embedding_provider is None or self._embeddings_path is None:
            return {
                "available": False,
                "provider": None,
                "chunk_count": 0,
                "path": None,
            }

        vectors = self._get_vectors()
        count = 0
        if vectors is not None:
            count = vectors.count
        else:
            from markdown_vault_mcp.vector_index import snapshot_row_count

            try:
                count = snapshot_row_count(self._embeddings_path) or 0
            except (OSError, ValueError, KeyError) as exc:
                logger.warning(
                    "embeddings_status: could not read metadata from %s — %s",
                    self._embeddings_path,
                    exc,
                )

        return {
            "available": True,
            "provider": type(self._embedding_provider).__name__,
            "chunk_count": count,
            "path": str(self._embeddings_path),
        }

    # ------------------------------------------------------------------
    # Deferred embedding flush
    # ------------------------------------------------------------------

    def update_vector_index(self, note: ParsedNote) -> None:
        """Mark a document for deferred embedding update.

        The actual re-embedding and save happen during the next flush
        (periodic timer, semantic search, or close).

        Args:
            note: Parsed document to mark dirty.
        """
        if self._embeddings_path is None or self._embedding_provider is None:
            return
        with self._embedding_flush_lock:
            self._dirty_embeddings.add(note.path)
        self._schedule_embedding_flush()

    def mark_dirty(self, path: str) -> None:
        """Mark a path as needing deferred embedding update.

        Used by write operations (e.g. delete, rename) that need to mark
        a path dirty without a full :class:`ParsedNote`.

        Args:
            path: Relative vault path.
        """
        if self._embeddings_path is None or self._embedding_provider is None:
            return
        with self._embedding_flush_lock:
            self._dirty_embeddings.add(path)
        self._schedule_embedding_flush()

    def remove_from_dirty(self, path: str) -> None:
        """Remove a path from the dirty embeddings set.

        Called when a document is deleted and its embedding cleanup is
        handled through the normal dirty-flush mechanism.

        Args:
            path: Relative vault path to remove.
        """
        with self._embedding_flush_lock:
            self._dirty_embeddings.discard(path)

    def _schedule_embedding_flush(self) -> None:
        """Schedule a deferred flush of dirty embeddings."""
        with self._embedding_flush_lock:
            if self._embedding_flush_timer is not None:
                self._embedding_flush_timer.cancel()
            self._embedding_flush_timer = threading.Timer(
                _EMBEDDING_FLUSH_INTERVAL,
                self.flush_dirty_embeddings,
            )
            self._embedding_flush_timer.daemon = True
            self._embedding_flush_timer.start()

    def flush_dirty_embeddings(self) -> None:
        """Re-embed all dirty documents and save the vector index once.

        Called by the periodic timer, before semantic search, and on close.
        Thread-safe: the dirty-set swap is atomic under
        ``_embedding_flush_lock``; Phase 2 vector mutations are serialised
        by ``_write_lock``.

        Two-phase design to minimise lock hold time:

        1. **Outside** ``_write_lock``: parse each dirty document and call
           the (potentially slow) embedding provider.
        2. **Inside** ``_write_lock``: apply the fast numpy mutations
           (delete old rows, append pre-computed vectors, save).
        """
        if self._embeddings_path is None or self._embedding_provider is None:
            return

        with self._embedding_flush_lock:
            if self._embedding_flush_timer is not None:
                self._embedding_flush_timer.cancel()
                self._embedding_flush_timer = None

            if not self._dirty_embeddings:
                return
            paths = self._dirty_embeddings.copy()
            self._dirty_embeddings.clear()

        # Phase 1: parse and embed OUTSIDE _write_lock.
        pre_embedded: list[
            tuple[str, list[list[float]] | None, list[dict[str, Any]] | None]
        ] = []
        for path in paths:
            abs_path = self._source_dir / path
            if abs_path.is_file() and path.endswith(".md"):
                try:
                    note = parse_note(abs_path, self._source_dir, self._chunk_strategy)
                    texts = [c.content for c in note.chunks]
                    meta = [
                        {
                            "path": note.path,
                            "title": note.title,
                            "folder": _derive_folder(note.path),
                            "heading": c.heading,
                            "content": c.content,
                            "start_line": c.start_line,
                        }
                        for c in note.chunks
                    ]
                    if texts:
                        raw_vecs = embed_in_token_batches(
                            self._embedding_provider, texts
                        )
                        pre_embedded.append((path, raw_vecs, meta))
                    else:
                        pre_embedded.append((path, None, None))
                except (UnicodeDecodeError, OSError) as exc:
                    logger.warning("Deferred embedding failed for %s: %s", path, exc)
                    pre_embedded.append((path, None, None))
                except Exception as exc:
                    # Provider failure: this document's stale vectors are
                    # dropped below; the other dirty documents still flush.
                    logger.warning(
                        "Deferred embedding failed for %s — provider error: %s",
                        path,
                        exc,
                    )
                    pre_embedded.append((path, None, None))
            else:
                pre_embedded.append((path, None, None))

        # Phase 2: mutate vector index under _write_lock.
        with self._write_lock:
            vectors = self._load_vectors()

            for entry in pre_embedded:
                vectors.delete_by_path(entry[0])
                if entry[1] is not None and entry[2]:
                    vectors.add_vectors(entry[1], entry[2])

            self._persist(vectors)
            logger.debug("Flushed deferred embeddings for %d paths", len(paths))

    def cancel_flush_timer(self) -> None:
        """Cancel any pending flush timer without flushing.

        Called during shutdown before the synchronous flush.
        """
        with self._embedding_flush_lock:
            if self._embedding_flush_timer is not None:
                self._embedding_flush_timer.cancel()
                self._embedding_flush_timer = None
