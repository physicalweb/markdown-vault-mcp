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

from markdown_vault_mcp.exceptions import SemanticSearchUnavailableError
from markdown_vault_mcp.fts_index import _derive_folder
from markdown_vault_mcp.providers import (
    EmbeddingQuotaError,
    EmbeddingRateLimitError,
    EmbeddingRequestTooLargeError,
    embed_in_token_batches,
)
from markdown_vault_mcp.scanner import parse_note, scan_directory
from markdown_vault_mcp.types import IndexStats, ParsedNote, ReindexResult
from markdown_vault_mcp.utils import is_path_excluded
from markdown_vault_mcp.utils.fs import GLOB_SYMLINK_KWARGS, is_vault_file
from markdown_vault_mcp.utils.memory import release_free_memory, releases_free_memory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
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

# The startup build's states (AGO-932).  ``idle``: no startup build was
# started (library and CLI use), nothing is gated.  ``building`` and
# ``retrying``: semantic search refuses with a named reason.  ``ready``: the
# build's index is live.
_STATE_IDLE = "idle"
_STATE_BUILDING = "building"
_STATE_RETRYING = "retrying"
_STATE_READY = "ready"

# Seconds before each retry of a failed startup build: 5 min, 15 min, 1 h,
# then hourly.  After a quota refusal the wait is hourly and never tightens.
_STARTUP_RETRY_DELAYS_S: tuple[int, ...] = (300, 900, 3600)
_QUOTA_RETRY_DELAY_S = 3600

# Seconds before each re-send of one batch the provider refused on a rate
# limit (a 429 that is not a quota).  Past the last, the error ends the
# build attempt, and the whole-build retry above takes over.
_RATE_LIMIT_BATCH_DELAYS_S: tuple[float, ...] = (10, 30, 60)


class _BuildCancelled(Exception):
    """The startup build was stopped between batches (the server closing)."""


def _startup_retry_delay(attempt: int, *, quota_seen: bool) -> int:
    """Seconds to wait after failed attempt number *attempt* (1-based)."""
    if quota_seen:
        return _QUOTA_RETRY_DELAY_S
    return _STARTUP_RETRY_DELAYS_S[min(attempt, len(_STARTUP_RETRY_DELAYS_S)) - 1]

# Newly embedded chunks between forced snapshot writes during
# build_embeddings(), so a build that fails part-way keeps what it embedded
# (AGO-1046).  ``0`` disables checkpoints (one write at the end, as upstream).
_EMBEDDING_CHECKPOINT_EVERY_CHUNKS = 5000

# A saved file of at least this many rows is not overwritten by an index under
# half its size (see IndexManager._would_lose_the_snapshot).
_SAVE_GUARD_MIN_ROWS = 100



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
        # Rows in the saved file this process may reuse; ``None`` until known.
        self._saved_rows: int | None = None
        self._save_held = False
        # One set per running build_embeddings(): the paths changed under it.
        self._active_builds: list[set[str]] = []

        # Deferred embedding state.
        self._dirty_embeddings: set[str] = set()
        self._embedding_flush_timer: threading.Timer | None = None
        self._embedding_flush_lock = threading.Lock()

        # Startup build state (AGO-932).
        self._embeddings_state = _STATE_IDLE
        self._last_build_error: str | None = None
        self._startup_thread: threading.Thread | None = None
        self._startup_stop = threading.Event()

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

    def _persist(
        self,
        vectors: VectorIndex,
        *,
        force: bool = False,
        from_startup: bool = False,
        planned: int | None = None,
        replace: bool = False,
    ) -> bool:
        """Write the snapshot now, or mark it pending (AGO-1046).

        Every in-task save goes through here.  It writes when *force*, when
        ``save_interval_s`` is ``0``, when nothing was written yet in this
        process, or when the interval has passed since the last write;
        otherwise it only marks the snapshot pending.  The snapshot is a
        cache keyed by content (see :meth:`build_embeddings`), so a
        held-back write costs the next start a re-embed, not correctness.

        Nothing is written while the startup build owns the file, except by
        that build, nor when :meth:`_would_lose_the_snapshot`.

        Args:
            vectors: The index to write.
            force: Write regardless of the interval.
            from_startup: The caller is the startup build.
            planned: At a build's checkpoint, the rows the build will end
                with; the guard compares these, not the rows so far.
            replace: The save of an asked-for rebuild: no guard.

        Returns:
            Whether the file was written.

        Raises:
            Exception: Propagated from :meth:`VectorIndex.save`; the
                snapshot then stays pending.
        """
        if self._embeddings_path is None:
            return False
        with self._write_lock:
            if not from_startup and self.semantic_unavailable_reason() is not None:
                return False
            now = self._clock()
            due = (
                force
                or self._save_interval_s <= 0
                or self._last_save_at is None
                or now - self._last_save_at >= self._save_interval_s
            )
            self._snapshot_pending = True
            if not due:
                return False
            count = vectors.count if planned is None else planned
            if not replace and self._would_lose_the_snapshot(count):
                return False
            vectors.save(self._embeddings_path)
            self._saved_rows = vectors.count
            self._save_held = False
            self._last_save_at = now
            self._snapshot_pending = False
            return True

    def _persist_or_log(self, vectors: VectorIndex) -> None:
        """:meth:`_persist`, where a failed write must not fail the caller.

        The live index is right and the snapshot stays pending: a volume that
        cannot be written costs a re-embed at the next start, not a search.
        """
        try:
            self._persist(vectors)
        except Exception:
            logger.exception(
                "VECTOR SNAPSHOT NOT SAVED: could not write %s", self._embeddings_path
            )

    def _would_lose_the_snapshot(self, count: int) -> bool:
        """Say whether saving *count* rows would throw away a good snapshot.

        An empty, unmounted or half-cloned vault purges the live index, as it
        must (AGO-1098), and saving that would cost a paid re-embed of the
        whole vault.  So the save is refused, and the file kept, when the
        index is empty or under half of a saved file of at least
        ``_SAVE_GUARD_MIN_ROWS`` rows.  The kept file is only a cache: the
        next start's reconcile serves nothing from it that the tree does not
        hold.  ``build_embeddings(force=True)`` on a vault with notes saves
        whatever the size, in its own saves only.

        Args:
            count: Rows in the index about to be saved, or that the build
                saving a checkpoint will end with.
        """
        from markdown_vault_mcp.vector_index import snapshot_row_count

        if self._embeddings_path is None:
            return False
        if self._saved_rows is None:
            try:
                self._saved_rows = snapshot_row_count(self._embeddings_path) or 0
            except OSError as exc:
                # There, but not readable now: keep it.
                logger.warning("vector snapshot not readable, kept: %s", exc)
                return True
            except Exception:
                self._saved_rows = 0  # corrupt: nothing to protect
        saved = self._saved_rows
        lost = saved > 0 and (
            count == 0 or (saved >= _SAVE_GUARD_MIN_ROWS and count * 2 < saved)
        )
        if lost and not self._save_held:
            self._save_held = True
            logger.error(
                "VECTOR SNAPSHOT KEPT: the index now holds %d chunks and the saved "
                "file %d; is the vault empty or unmounted?  Not overwritten; if "
                "the vault did shrink, build_embeddings(force=True) replaces it",
                count,
                saved,
            )
        return lost

    def _note_touched(self, paths: Iterable[str]) -> None:
        """Tell every running ``build_embeddings`` these paths changed.

        The caller holds ``_write_lock``.
        """
        changed = set(paths)
        for touched in self._active_builds:
            touched |= changed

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
                self._saved_rows = vi.count
                logger.info("Loaded vector index from %s", self._embeddings_path)
            except VectorIndexCompatibilityError as exc:
                logger.warning("%s Rebuilding embeddings.", exc)
                self._saved_rows = 0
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

    @releases_free_memory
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
        # Likewise rows whose file is outside the vault or gone: a link that left
        # the vault may since have been removed (AGO-1098).  Under the lock,
        # so a note being written is seen with its file.
        indexed_paths = {note.path for note in notes}
        with self._write_lock:
            purged_paths = [
                row["path"]
                for row in self._fts.list_notes()
                if row["path"] not in indexed_paths
                and (
                    self._is_path_excluded(row["path"])
                    or not is_vault_file(
                        self._source_dir / row["path"], self._source_dir
                    )
                )
            ]
            for path in purged_paths:
                self._fts.delete_by_path(path)
            self._note_touched(purged_paths)

            # No vector index is read from disk here: an unreadable one, or a
            # provider that refuses a rebuild, must not end the start (AGO-932).
            # A live one is purged now; else the paths wait in the dirty set
            # for the first flush, and search drops their hits until then.
            gated = self.semantic_unavailable_reason() is not None
            vectors = None if gated else self._get_vectors()
            if purged_paths and self._embeddings_path is not None:
                if vectors is not None:
                    for path in purged_paths:
                        vectors.delete_by_path(path)
                    self._persist_or_log(vectors)
                elif self._embedding_provider is not None:
                    with self._embedding_flush_lock:
                        self._dirty_embeddings.update(purged_paths)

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

    @releases_free_memory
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
            # While the startup build runs, no live index is touched, made
            # or saved: every path this reindex changes waits in the dirty
            # set for the flush after the swap (AGO-932).  The gate cannot
            # open mid-way: the swap takes _write_lock.
            gated = self.semantic_unavailable_reason() is not None
            vectors = None if gated else self._get_vectors()

            for path in changes.deleted:
                self._fts.delete_by_path(path)
                if vectors is not None:
                    vectors.delete_by_path(path)

            # Purge stale excluded docs (issue #255).
            stale_excluded = 0
            purged_paths: list[str] = []
            if self._exclude_patterns:
                if (
                    vectors is None
                    and not gated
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
                        purged_paths.append(row["path"])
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

            self._note_touched(
                [*changes.deleted, *purged_paths, *(path for path, _ in parsed)]
            )

            # While the startup build runs, its index may hold these paths'
            # old chunks: leave them in the dirty set, which the flush after
            # the swap re-embeds or drops (AGO-932).
            if gated:
                with self._embedding_flush_lock:
                    self._dirty_embeddings.update(changes.deleted)
                    self._dirty_embeddings.update(purged_paths)
                    self._dirty_embeddings.update(path for path, _ in parsed)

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

    @releases_free_memory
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

        reason = self.semantic_unavailable_reason()
        if reason is not None:
            raise SemanticSearchUnavailableError(f"build_embeddings refused: {reason}")

        from markdown_vault_mcp.vector_index import VectorIndex

        # Paths a reindex, flush or purge changes from here on: the chunks
        # parsed below are stale for them, so none is added, and the flush
        # after the build embeds (or drops) each (AGO-1046).
        touched: set[str] = set()
        with self._write_lock:
            self._active_builds.append(touched)
        try:
            if not force:
                # Reads the snapshot from disk when nothing is live yet; the
                # live index is re-read under the lock below.
                self._load_vectors()
            texts, meta = self._parse_current_chunks()

            vectors = VectorIndex(self._embedding_provider)
            with self._write_lock:
                # An asked-for rebuild replaces the saved file with its own
                # saves.  Only those: if the provider refuses it, a later
                # flush must not overwrite the file with the little it holds.
                replace = force and bool(texts)
                current = [i for i, m in enumerate(meta) if m["path"] not in touched]
                texts = [texts[i] for i in current]
                meta = [meta[i] for i in current]
                loaded = None if force else self._get_vectors()
                reconciled = loaded is not None and loaded.count > 0
                # Only an index with all the saved rows has taken from the
                # file what it can (a refused rebuild leaves one without).
                has_saved_rows = (
                    loaded is not None
                    and self._saved_rows is not None
                    and loaded.count >= self._saved_rows
                )
                if loaded is not None and reconciled:
                    texts, meta, _ = self._reuse_loaded_rows(
                        loaded, vectors, texts, meta
                    )
                # Swapping in the new index releases the loaded matrix before
                # embedding starts: the reused rows are already copied.
                del loaded
                self._set_vectors(vectors)

            embedded = self._embed_chunks_into(
                vectors,
                texts,
                meta,
                touched=touched,
                planned=vectors.count + len(texts) if has_saved_rows else None,
                replace=replace,
            )
        finally:
            with self._write_lock:
                self._active_builds = [
                    s for s in self._active_builds if s is not touched
                ]
            if touched:
                with self._embedding_flush_lock:
                    self._dirty_embeddings.update(touched)
                self._schedule_embedding_flush()

        if vectors.count > 0 or reconciled:
            written = self._persist(vectors, force=True, replace=replace)
            logger.info(
                "build_embeddings: embedded %d chunks and %s %d",
                embedded,
                "saved" if written else "did not save",
                vectors.count,
            )
        else:
            logger.info("build_embeddings: nothing to embed")
        return embedded

    def _parse_current_chunks(self) -> tuple[list[str], list[dict[str, Any]]]:
        """Parse every indexed note into chunk texts and their row metadata."""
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
        return texts, meta

    def _embed_chunks_into(
        self,
        vectors: VectorIndex,
        texts: list[str],
        meta: list[dict[str, Any]],
        *,
        stop: threading.Event | None = None,
        touched: set[str] | None = None,
        from_startup: bool = False,
        planned: int | None = None,
        replace: bool = False,
    ) -> int:
        """Embed *texts* into *vectors* in batches, with checkpoint saves.

        Args:
            vectors: The index the chunks are added to.
            texts: The chunks to embed.
            meta: Their row metadata, parallel to *texts*.
            stop: When set between batches, the build ends with
                :class:`_BuildCancelled` (the startup build at ``close``).
            touched: Paths changed since *texts* was parsed (it grows under
                ``_write_lock``); their chunks are not added.
            from_startup: The startup build owns the file while it runs.
            planned: Passed to :meth:`_persist` at each checkpoint.
            replace: Passed to :meth:`_persist` at each checkpoint.

        Returns:
            Number of chunks newly embedded.
        """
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
            if stop is not None and stop.is_set():
                raise _BuildCancelled
            end = min(start + batch_size, total)
            batch_texts = texts[start:end]
            batch_meta = meta[start:end]
            # A single chunk over the provider's token cap is dropped and
            # named; the rest of the batch still lands (AGO-576).
            rate_limited = 0
            raw: list[list[float]] = []
            while batch_texts:
                try:
                    # Embed outside the lock; append under it.
                    raw = embed_in_token_batches(vectors._provider, batch_texts)
                    break
                except EmbeddingRateLimitError as exc:
                    # Transient: wait and re-send the same batch (add() is
                    # atomic).  Past the last delay the error ends the build.
                    if rate_limited >= len(_RATE_LIMIT_BATCH_DELAYS_S):
                        raise
                    delay = _RATE_LIMIT_BATCH_DELAYS_S[rate_limited]
                    rate_limited += 1
                    logger.warning(
                        "build_embeddings: rate limited at chunks %d-%d; "
                        "re-sending in %s s (%d of %d) — %s",
                        start + 1,
                        end,
                        delay,
                        rate_limited,
                        len(_RATE_LIMIT_BATCH_DELAYS_S),
                        exc,
                    )
                    if stop is not None:
                        if stop.wait(delay):
                            raise _BuildCancelled from exc
                    else:
                        time.sleep(delay)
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
                    keep = [
                        i
                        for i, m in enumerate(batch_meta)
                        if touched is None or m["path"] not in touched
                    ]
                    if keep:
                        vectors.add_vectors(
                            [raw[i] for i in keep], [batch_meta[i] for i in keep]
                        )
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
                since_checkpoint = 0
                # A failed checkpoint costs only a re-embed: the build goes on.
                try:
                    written = self._persist(
                        vectors,
                        force=True,
                        from_startup=from_startup,
                        planned=planned,
                        replace=replace,
                    )
                except Exception:
                    logger.exception(
                        "build_embeddings: could not save a checkpoint to %s",
                        self._embeddings_path,
                    )
                else:
                    if written:
                        logger.info(
                            "build_embeddings: checkpoint at %d chunks", vectors.count
                        )
        if skipped_paths:
            logger.warning(
                "build_embeddings: %d chunk(s) exceeded the embedding request "
                "token cap and were not embedded: %s",
                len(skipped_paths),
                sorted(set(skipped_paths)),
            )
        return embedded

    def _reuse_loaded_rows(
        self,
        loaded: VectorIndex,
        target: VectorIndex,
        texts: list[str],
        meta: list[dict[str, Any]],
    ) -> tuple[list[str], list[dict[str, Any]], int]:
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
            The texts and metadata of the chunks still to embed, and the
            number of loaded rows dropped.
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
        return miss_texts, miss_meta, dropped

    # ------------------------------------------------------------------
    # Startup build in the background (AGO-932)
    # ------------------------------------------------------------------

    def semantic_unavailable_reason(self) -> str | None:
        """Say why semantic search cannot run now, or ``None`` when it can.

        Only the background startup build gates it: while that build runs,
        or after it failed and waits to retry, the live index is not set,
        and semantic search, ``get_similar`` and a manual
        ``build_embeddings`` refuse with this sentence.  Without a startup
        build (library and CLI use), nothing is gated.
        """
        state = self._embeddings_state
        if state == _STATE_BUILDING:
            return (
                "semantic search unavailable: the embedding index is still "
                "being built after a restart; keyword search works "
                '(mode="keyword").'
            )
        if state == _STATE_RETRYING:
            return (
                "semantic search unavailable: the embedding index could not "
                f"be built at startup ({self._last_build_error}); the server "
                "retries in the background; keyword search works "
                '(mode="keyword").'
            )
        return None

    @property
    def embeddings_state(self) -> str:
        """``idle`` (no startup build), ``building``, ``retrying`` or ``ready``."""
        return self._embeddings_state

    def start_background_build(self) -> None:
        """Build the vector index on a background thread (the server's startup).

        The server answers keyword search at once; semantic search answers
        with :meth:`semantic_unavailable_reason` until the build swaps its
        index in.  A failed build is logged with one loud line and retried
        on a bounded backoff (hourly after a quota refusal), never ending
        the process (AGO-932).  A no-op when embeddings are not configured.
        """
        if self._embedding_provider is None or self._embeddings_path is None:
            return
        with self._write_lock:
            # Whatever an earlier call made live (build_index's exclude
            # purge loads an index) is dropped: from here the build's swap
            # is the only way an index goes live (AGO-932).
            self._set_vectors(None)
            self._embeddings_state = _STATE_BUILDING
        self._startup_thread = threading.Thread(
            target=self._startup_build_loop,
            name="embeddings-startup-build",
            daemon=True,
        )
        self._startup_thread.start()

    def stop_background_build(self, timeout: float = 5.0) -> None:
        """Signal the startup build to stop and wait briefly for it.

        Called from ``close``.  The build stops between batches; a provider
        call in flight finishes first (bounded by its own timeout).
        """
        self._startup_stop.set()
        thread = self._startup_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _startup_build_loop(self) -> None:
        """Run the startup build until it succeeds or the server stops."""
        attempt = 0
        quota_seen = False
        while not self._startup_stop.is_set():
            attempt += 1
            if attempt > 1:
                self._embeddings_state = _STATE_BUILDING
            try:
                count = self._startup_build_once()
            except _BuildCancelled:
                logger.info("Startup embedding build stopped at shutdown")
                return
            except Exception as exc:
                quota_seen = quota_seen or isinstance(exc, EmbeddingQuotaError)
                delay = _startup_retry_delay(attempt, quota_seen=quota_seen)
                self._last_build_error = type(exc).__name__
                self._embeddings_state = _STATE_RETRYING
                logger.error(
                    "EMBEDDINGS UNAVAILABLE at startup (attempt %d): %s: %s — "
                    "serving keyword search only; next attempt in %d s",
                    attempt,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                if self._startup_stop.wait(delay):
                    return
                continue
            if attempt == 1:
                logger.info("Embeddings ready: %d chunks", count)
            else:
                logger.warning(
                    "EMBEDDINGS READY after retry (attempt %d): %d chunks",
                    attempt,
                    count,
                )
            # Fold in the writes and pulls made while the build ran: their
            # paths waited in the dirty set.  A failure here is the flush's
            # own (logged); the swapped-in index stays live.  Not after
            # close() has asked the build to stop: close flushes itself.
            if self._startup_stop.is_set():
                return
            try:
                self.flush_dirty_embeddings()
            except Exception:
                logger.exception("startup build: the flush after the swap failed")
            return

    @releases_free_memory
    def _startup_build_once(self) -> int:
        """Reconcile or build an index of its own, then swap it in.

        The live index stays unset meanwhile, so no reindex, flush or
        search touches (or saves) a partial index.  A snapshot on disk is a
        cache keyed by content, as in ``build_embeddings``: a vector is reused
        only for a chunk the tree holds now, and every other saved row (a
        deleted path, or a path that now holds other text) is dropped.  After
        a failure the retry reuses what the checkpoints saved (AGO-1046).

        Returns:
            The swapped-in index's chunk count.
        """
        from markdown_vault_mcp.vector_index import VectorIndex

        if self._embeddings_path is None or self._embedding_provider is None:
            raise RuntimeError("the startup build needs embeddings configured")

        texts, meta = self._parse_current_chunks()
        built = VectorIndex(self._embedding_provider)
        dropped = 0
        loaded = self._read_snapshot()
        was_read = loaded is not None
        if loaded is not None and loaded.count > 0:
            texts, meta, dropped = self._reuse_loaded_rows(loaded, built, texts, meta)
        del loaded  # its matrix is released before embedding starts

        # A file that was read has given all it can, so a checkpoint may
        # replace it once the whole build would.  One that could not be read
        # may still be good: there the guard sees the rows so far.
        embedded = self._embed_chunks_into(
            built,
            texts,
            meta,
            stop=self._startup_stop,
            from_startup=True,
            planned=built.count + len(texts) if was_read else None,
        )
        if self._startup_stop.is_set():
            raise _BuildCancelled
        self._swap_in(built, save=embedded > 0 or dropped > 0)
        return built.count

    def _read_snapshot(self) -> VectorIndex | None:
        """Read the saved index for the startup build, or ``None`` to start afresh.

        An unreadable file never ends the start: it would fail every retry
        the same way (AGO-932).
        """
        from markdown_vault_mcp.vector_index import (
            VectorIndex,
            VectorIndexCompatibilityError,
            snapshot_exists,
            sweep_stale_temps,
        )

        if self._embeddings_path is None or self._embedding_provider is None:
            return None
        try:
            sweep_stale_temps(self._embeddings_path)
            if not snapshot_exists(self._embeddings_path):
                return None
            loaded = VectorIndex.load(self._embeddings_path, self._embedding_provider)
        except VectorIndexCompatibilityError as exc:
            # Another model's, or corrupt: nothing in it can be reused, so
            # the save guard does not protect it.
            logger.warning("%s Rebuilding embeddings.", exc)
            self._saved_rows = 0
            return None
        except Exception as exc:
            logger.warning(
                "startup build: could not read the vector index at %s "
                "(%s: %s); rebuilding",
                self._embeddings_path,
                type(exc).__name__,
                exc,
            )
            return None
        self._saved_rows = loaded.count
        return loaded

    def _swap_in(self, vectors: VectorIndex, *, save: bool) -> None:
        """Make *vectors* the live index and end the gate.

        Writes and pulls during the build left their paths in the dirty
        set (the flush and reindex do not touch vectors while the build
        runs); the caller's flush after the swap re-embeds or drops each.
        """
        with self._write_lock:
            if save and self._embeddings_path is not None:
                try:
                    self._persist(vectors, force=True, from_startup=True)
                except Exception:
                    logger.exception(
                        "startup build: could not save the vector index to %s",
                        self._embeddings_path,
                    )
            self._set_vectors(vectors)
            self._embeddings_state = _STATE_READY

    def embeddings_status(self) -> dict[str, Any]:
        """Return status information about the vector index.

        Returns:
            Dict with keys ``provider``, ``chunk_count``, ``path``,
            ``available``, ``state``.  ``available`` is false while the
            startup build runs or waits to retry; ``state`` is ``idle``,
            ``building``, ``retrying`` or ``ready`` (AGO-932).
        """
        if self._embedding_provider is None or self._embeddings_path is None:
            return {
                "available": False,
                "provider": None,
                "chunk_count": 0,
                "path": None,
                "state": self._embeddings_state,
            }

        vectors = self._get_vectors()
        count = 0
        if vectors is not None:
            count = vectors.count
        else:
            from markdown_vault_mcp.vector_index import snapshot_row_count

            try:
                count = snapshot_row_count(self._embeddings_path) or 0
            except Exception as exc:  # any corrupt file: the count is only a report
                logger.warning(
                    "embeddings_status: could not read metadata from %s — %s",
                    self._embeddings_path,
                    exc,
                )

        return {
            "available": self.semantic_unavailable_reason() is None,
            "provider": type(self._embedding_provider).__name__,
            "chunk_count": count,
            "path": str(self._embeddings_path),
            "state": self._embeddings_state,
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
        """Re-embed all dirty documents, then return the memory that freed.

        Nothing is trimmed when nothing was dirty: every semantic search
        flushes first.
        """
        if self._flush_dirty_embeddings():
            release_free_memory()

    def _flush_dirty_embeddings(self) -> bool:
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

        Returns:
            Whether there was anything to flush.
        """
        if self._embeddings_path is None or self._embedding_provider is None:
            return False

        with self._embedding_flush_lock:
            if self._embedding_flush_timer is not None:
                self._embedding_flush_timer.cancel()
                self._embedding_flush_timer = None

            # While the startup build runs there is no live index: keep the
            # dirty paths for the flush after its swap (AGO-932).
            if self.semantic_unavailable_reason() is not None:
                return False

            if not self._dirty_embeddings:
                return False
            paths = self._dirty_embeddings.copy()
            self._dirty_embeddings.clear()

        # Phase 1: parse and embed OUTSIDE _write_lock.
        pre_embedded: list[
            tuple[str, list[list[float]] | None, list[dict[str, Any]] | None]
        ] = []
        for path in paths:
            abs_path = self._source_dir / path
            if (
                abs_path.is_file()
                and path.endswith(".md")
                and not self._is_path_excluded(path)
            ):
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
            self._note_touched(entry[0] for entry in pre_embedded)

            for entry in pre_embedded:
                vectors.delete_by_path(entry[0])
                if entry[1] is not None and entry[2]:
                    vectors.add_vectors(entry[1], entry[2])

            self._persist_or_log(vectors)
            logger.debug("Flushed deferred embeddings for %d paths", len(paths))
        return True

    def cancel_flush_timer(self) -> None:
        """Cancel any pending flush timer without flushing.

        Called during shutdown before the synchronous flush.
        """
        with self._embedding_flush_lock:
            if self._embedding_flush_timer is not None:
                self._embedding_flush_timer.cancel()
                self._embedding_flush_timer = None
