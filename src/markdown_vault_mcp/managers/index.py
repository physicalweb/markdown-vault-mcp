"""Index build, reindex, embedding, and deferred-flush manager.

Handles FTS index construction, incremental reindexing via
:class:`~markdown_vault_mcp.tracker.ChangeTracker`, vector embedding
lifecycle, and the two-phase deferred embedding flush — all with
dependency injection and no back-reference to :class:`Collection`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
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
from markdown_vault_mcp.utils.fs import GLOB_SYMLINK_KWARGS, is_inside_vault

if TYPE_CHECKING:
    from collections.abc import Callable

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


class IndexManager:
    """Manages index building, reindexing, and embedding lifecycle.

    Args:
        fts: The FTS index to populate and query.
        tracker: Hash-based change tracker for incremental reindexing.
        source_dir: Absolute path to the vault root directory.
        embeddings_path: Base path for ``.npy`` / ``.json`` sidecar files.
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
        )

        if self._embeddings_path is None or self._embedding_provider is None:
            raise RuntimeError(
                "_require_vectors() must be called before _load_vectors()"
            )

        npy_path = Path(str(self._embeddings_path) + ".npy")
        if npy_path.exists():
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
        # Likewise rows reached through a link that leaves the vault (AGO-1098).
        indexed_paths = {note.path for note in notes}
        outside = {
            row["path"]
            for row in self._fts.list_notes()
            if row["path"] not in indexed_paths
            and not is_inside_vault(self._source_dir / row["path"], self._source_dir)
        }
        if self._exclude_patterns or outside:
            # While the startup build runs, no live index is touched, made
            # or saved; purged paths wait in the dirty set (AGO-932).
            gated = self.semantic_unavailable_reason() is not None
            vectors = None if gated else self._get_vectors()
            if (
                vectors is None
                and not gated
                and self._embedding_provider is not None
                and self._embeddings_path is not None
            ):
                self._load_vectors()
                vectors = self._get_vectors()

            purged_paths: list[str] = []
            for row in self._fts.list_notes():
                if row["path"] in outside or (
                    row["path"] not in indexed_paths
                    and self._is_path_excluded(row["path"])
                ):
                    self._fts.delete_by_path(row["path"])
                    if vectors is not None:
                        vectors.delete_by_path(row["path"])
                    purged_paths.append(row["path"])

            if gated and purged_paths:
                with self._embedding_flush_lock:
                    self._dirty_embeddings.update(purged_paths)
            if (
                purged_paths
                and vectors is not None
                and self._embeddings_path is not None
            ):
                vectors.save(self._embeddings_path)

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
                    vectors.save(self._embeddings_path)
                except Exception:
                    logger.exception(
                        "reindex: could not save the vector index to %s",
                        self._embeddings_path,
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

    def build_embeddings(self, *, force: bool = False) -> int:
        """Build the vector index from all chunks currently in the FTS index.

        Args:
            force: If ``True``, rebuild from scratch even if a vector index
                already exists on disk.

        Returns:
            Total number of chunks embedded.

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

        if force:
            vi = VectorIndex(self._embedding_provider)
            self._set_vectors(vi)
        else:
            self._load_vectors()
            vectors = self._get_vectors()
            if vectors is None:
                raise ValueError("Failed to load vector index after _load_vectors()")
            if vectors.count > 0:
                logger.info(
                    "build_embeddings: index already exists (%d chunks), skipping",
                    vectors.count,
                )
                return vectors.count

        vectors = self._get_vectors()
        if vectors is None:
            raise ValueError("Vector index unexpectedly None after initialisation")
        total = self._embed_all_into(vectors)
        if total > 0:
            vectors.save(self._embeddings_path)
            logger.info("build_embeddings: embedded and saved %d chunks", total)
        else:
            logger.info("build_embeddings: nothing to embed")
        return total

    def _embed_all_into(
        self, vectors: VectorIndex, *, stop: threading.Event | None = None
    ) -> int:
        """Parse every indexed note into chunks and embed them into *vectors*.

        Args:
            vectors: The index the chunks are added to (not saved here).
            stop: When set between batches, the build ends with
                :class:`_BuildCancelled` (the startup build at ``close``).

        Returns:
            Number of chunks parsed for embedding.
        """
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

        # Use provider-recommended batch size: defaults to 4 (FastEmbed/ONNX
        # memory safe) but OpenAI/Ollama can override to amortize HTTP
        # round-trip overhead. Falls back to the legacy constant when the
        # provider doesn't expose `recommended_batch_size` (older versions).
        batch_size = getattr(
            vectors._provider, "recommended_batch_size", _EMBEDDING_BATCH_SIZE
        ) if hasattr(vectors, "_provider") else _EMBEDDING_BATCH_SIZE
        total = len(texts)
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
            while batch_texts:
                try:
                    vectors.add(batch_texts, batch_meta)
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
                    logger.warning("build_embeddings: skipping a chunk — %s", exc)
                    skipped_paths.append(str(exc.path))
                    del batch_texts[exc.index]
                    del batch_meta[exc.index]
            logger.info(
                "build_embeddings: embedded chunks %d-%d of %d",
                start + 1,
                end,
                total,
            )
        if skipped_paths:
            logger.warning(
                "build_embeddings: %d chunk(s) exceeded the embedding request "
                "token cap and were not embedded: %s",
                len(skipped_paths),
                sorted(set(skipped_paths)),
            )
        return total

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

    def _startup_build_once(self) -> int:
        """Load or build an index of its own, then swap it in.

        The live index stays unset meanwhile, so no reindex, flush or
        search touches (or saves) a partial index.  An index already on
        disk with rows is used as it is, as ``build_embeddings`` does.

        Returns:
            The swapped-in index's chunk count.
        """
        from markdown_vault_mcp.vector_index import (
            VectorIndex,
            VectorIndexCompatibilityError,
        )

        if self._embeddings_path is None or self._embedding_provider is None:
            raise RuntimeError("the startup build needs embeddings configured")

        loaded: VectorIndex | None = None
        if Path(str(self._embeddings_path) + ".npy").exists():
            try:
                loaded = VectorIndex.load(
                    self._embeddings_path, self._embedding_provider
                )
            except VectorIndexCompatibilityError as exc:
                logger.warning("%s Rebuilding embeddings.", exc)
            except Exception as exc:
                # An unreadable file would fail every retry the same way.
                logger.warning(
                    "startup build: could not read the vector index at %s "
                    "(%s: %s); rebuilding",
                    self._embeddings_path,
                    type(exc).__name__,
                    exc,
                )
        if loaded is not None and loaded.count > 0:
            logger.info(
                "build_embeddings: index already exists (%d chunks), skipping",
                loaded.count,
            )
            if self._startup_stop.is_set():
                raise _BuildCancelled
            self._swap_in(loaded, save=False)
            return loaded.count

        built = VectorIndex(self._embedding_provider)
        total = self._embed_all_into(built, stop=self._startup_stop)
        if self._startup_stop.is_set():
            raise _BuildCancelled
        self._swap_in(built, save=total > 0)
        return built.count

    def _swap_in(self, vectors: VectorIndex, *, save: bool) -> None:
        """Make *vectors* the live index and end the gate.

        Writes and pulls during the build left their paths in the dirty
        set (the flush and reindex do not touch vectors while the build
        runs); the caller's flush after the swap re-embeds or drops each.
        """
        with self._write_lock:
            if save and self._embeddings_path is not None:
                try:
                    vectors.save(self._embeddings_path)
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
            npy_path = Path(str(self._embeddings_path) + ".npy")
            if npy_path.exists():
                json_path = Path(str(self._embeddings_path) + ".json")
                if json_path.exists():
                    try:
                        with json_path.open(encoding="utf-8") as fh:
                            loaded_meta = json.load(fh)
                        if isinstance(loaded_meta, list):
                            count = len(loaded_meta)
                        else:
                            count = len(loaded_meta.get("rows", []))
                    except (OSError, json.JSONDecodeError) as exc:
                        logger.warning(
                            "embeddings_status: could not read metadata from %s — %s",
                            json_path,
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

            # While the startup build runs there is no live index: keep the
            # dirty paths for the flush after its swap (AGO-932).
            if self.semantic_unavailable_reason() is not None:
                return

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

            for entry in pre_embedded:
                vectors.delete_by_path(entry[0])
                if entry[1] is not None and entry[2]:
                    vectors.add_vectors(entry[1], entry[2])

            vectors.save(self._embeddings_path)
            logger.debug("Flushed deferred embeddings for %d paths", len(paths))

    def cancel_flush_timer(self) -> None:
        """Cancel any pending flush timer without flushing.

        Called during shutdown before the synchronous flush.
        """
        with self._embedding_flush_lock:
            if self._embedding_flush_timer is not None:
                self._embedding_flush_timer.cancel()
                self._embedding_flush_timer = None
