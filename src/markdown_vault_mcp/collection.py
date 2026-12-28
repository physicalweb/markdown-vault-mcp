"""Thin facade tying all markdown-vault-mcp modules together.

:class:`Collection` is the primary public API for the library.  MCP tools,
LangChain wrappers, and CLI commands all go through this class.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import datetime
import logging
import queue
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from markdown_vault_mcp.fts_index import FTSIndex
from markdown_vault_mcp.git import PushOutcome
from markdown_vault_mcp.hashing import compute_file_hash
from markdown_vault_mcp.scanner import (
    ChunkStrategy,
    HeadingChunker,
    WholeDocumentChunker,
)
from markdown_vault_mcp.tracker import ChangeTracker
from markdown_vault_mcp.types import (
    AttachmentContent,
    AttachmentInfo,
    AttachmentPointer,
    BacklinkInfo,
    BrokenLinkInfo,
    CollectionStats,
    CommitDiff,
    DeleteResult,
    EditResult,
    GroupedResult,
    HistoryEntry,
    IndexStats,
    MostLinkedNote,
    NoteContent,
    NoteContext,
    NoteInfo,
    OutlinkInfo,
    ReindexResult,
    RenameResult,
    WriteCallback,
    WriteResult,
)
from markdown_vault_mcp.utils import effective_attachment_extensions, is_path_excluded
from markdown_vault_mcp.utils.fs import GLOB_SYMLINK_KWARGS, is_inside_vault

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from markdown_vault_mcp.git import GitWriteStrategy
    from markdown_vault_mcp.providers import EmbeddingProvider
    from markdown_vault_mcp.source_names import SourceNames
    from markdown_vault_mcp.vector_index import VectorIndex

logger = logging.getLogger(__name__)

_DEFAULT_STATE_SUBDIR = ".markdown_vault_mcp"
_DEFAULT_STATE_FILENAME = "state.json"

# How long a push-on-write write waits for its commit and push (AGO-802).
_PUSH_WAIT_S = 60.0

_R = TypeVar("_R", WriteResult, EditResult)

# A zero-hit search names at most this many files the index lacks (AGO-954).
_COVERAGE_PATHS = 5


def _utc(ts: float | None) -> str | None:
    """Return epoch seconds as an ISO UTC stamp (``...Z``), or ``None``."""
    if ts is None:
        return None
    stamp = datetime.datetime.fromtimestamp(ts, tz=datetime.UTC)
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _files(n: int) -> str:
    return f"{n} file" if n == 1 else f"{n} files"


def _resolve_chunk_strategy(strategy: str | ChunkStrategy) -> ChunkStrategy:
    """Return a concrete ChunkStrategy from a string name or pass-through.

    Args:
        strategy: Either ``"heading"``, ``"whole"``, or a :class:`ChunkStrategy`
            instance.

    Returns:
        A concrete :class:`ChunkStrategy` instance.

    Raises:
        ValueError: If *strategy* is an unrecognised string name.
    """
    if isinstance(strategy, str):
        if strategy == "heading":
            return HeadingChunker()
        if strategy == "whole":
            return WholeDocumentChunker()
        raise ValueError(
            f"Unknown chunk_strategy {strategy!r}. "
            "Valid string values: 'heading', 'whole'."
        )
    return strategy


class Collection:
    """Facade over FTS5 index, vector index, and change tracker.

    Instantiate once per collection root.  Call :meth:`build_index` (or let
    lazy initialisation handle it) before querying.

    Args:
        source_dir: Root directory of the markdown collection.
        index_path: Path to the SQLite index file.  ``None`` (default) uses
            an in-memory database that is discarded when the object is
            collected.
        embeddings_path: Configured embeddings path; the vector index is
            saved to one ``.npz`` file named from it (see
            :func:`~markdown_vault_mcp.vector_index.snapshot_path`).
            ``None`` (default) means semantic search is disabled.
        embedding_provider: Provider used to generate embeddings.  Required
            when *embeddings_path* is set.
        embeddings_save_interval_s: Minimum seconds between in-task writes
            of the vector snapshot; ``0`` (default) writes on every change.
            See :class:`~markdown_vault_mcp.managers.index.IndexManager`.
        read_only: When ``True`` (default), write operations raise
            :exc:`~markdown_vault_mcp.exceptions.ReadOnlyError`.
        state_path: Path to the hash-state JSON file used by
            :class:`~markdown_vault_mcp.tracker.ChangeTracker`.  Defaults to
            ``{source_dir}/.markdown_vault_mcp/state.json``.
        indexed_frontmatter_fields: Frontmatter keys whose values are
            promoted to the ``document_tags`` table for structured filtering.
        required_frontmatter: If provided, documents missing any listed field
            are excluded from the index entirely.
        chunk_strategy: ``"heading"`` (default), ``"whole"``, or a custom
            :class:`~markdown_vault_mcp.scanner.ChunkStrategy` instance.
        on_write: Optional callback invoked after every successful write
            operation.  Signature:
            ``Callable[[Path, str, Literal["write","edit","delete","rename"]], None]``.
        git_strategy: Optional git strategy used for background git tasks (e.g.
            periodic fetch + ff-only updates). Started via :meth:`start`.
        git_pull_interval_s: Interval in seconds for periodic pulls. ``0``
            disables the pull loop.
        exclude_patterns: Glob patterns (relative to *source_dir*) for files
            and directories to exclude from indexing.
        attachment_extensions: Allowlist of extensions (without leading dot)
            for binary attachments.  ``["*"]`` accepts all extensions.
        max_attachment_size_mb: Maximum binary attachment size in megabytes.
            ``0`` disables the limit (default ``1.0``).
        max_note_read_bytes: Maximum bytes returned by full-document reads.
            ``0`` disables the limit (default ``262144``, i.e. 256 KB).
        write_prefix: Vault-relative folder every write must stay inside
            (e.g. ``"docs"``).  ``None`` (default) means no restriction.
            Reads are never restricted.
    """

    def __init__(
        self,
        *,
        source_dir: Path,
        index_path: Path | None = None,
        embeddings_path: Path | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        read_only: bool = True,
        state_path: Path | None = None,
        indexed_frontmatter_fields: list[str] | None = None,
        required_frontmatter: list[str] | None = None,
        chunk_strategy: str | ChunkStrategy = "heading",
        on_write: WriteCallback | None = None,
        git_strategy: GitWriteStrategy | None = None,
        git_pull_interval_s: int = 0,
        exclude_patterns: list[str] | None = None,
        attachment_extensions: list[str] | None = None,
        max_attachment_size_mb: float = 1.0,
        max_note_read_bytes: int = 262144,
        write_prefix: str | None = None,
        chunks_per_file: int = 2,
        snippet_words: int = 200,
        length_downweight_alpha: float = 0.25,
        max_chunk_words: int = 400,
        embeddings_save_interval_s: float = 0,
    ) -> None:
        self._source_dir = source_dir.resolve()
        self._index_path = index_path
        self._embeddings_path = embeddings_path
        self._embedding_provider = embedding_provider
        self._read_only = read_only
        self._indexed_frontmatter_fields: list[str] = indexed_frontmatter_fields or []
        self._required_frontmatter = required_frontmatter
        # Only inject max_chunk_words when the caller has not provided a
        # custom ChunkStrategy instance or an explicit string name override.
        if isinstance(chunk_strategy, str) and chunk_strategy == "heading":
            self._chunk_strategy: ChunkStrategy = HeadingChunker(
                max_chunk_words=max_chunk_words
            )
        else:
            # NOTE: When a caller passes an explicit chunk_strategy instance
            # (e.g. HeadingChunker(max_chunk_words=None) for legacy H1/H2-only
            # behaviour), we honour their construction as-is. The Collection-level
            # max_chunk_words only takes effect for the conventional default
            # ("heading" string), so explicit-instance callers retain full control.
            self._chunk_strategy = _resolve_chunk_strategy(chunk_strategy)
        self._on_write = on_write
        self._git_strategy = git_strategy
        self._git_pull_interval_s = git_pull_interval_s
        self._exclude_patterns = exclude_patterns
        self._attachment_extensions = attachment_extensions
        self._max_attachment_size_mb = max_attachment_size_mb
        self._max_note_read_bytes = max_note_read_bytes
        self._write_prefix = write_prefix

        # Default state path: {source_dir}/.markdown_vault_mcp/state.json
        if state_path is None:
            self._state_path = (
                source_dir / _DEFAULT_STATE_SUBDIR / _DEFAULT_STATE_FILENAME
            )
        else:
            self._state_path = state_path

        # Sub-module construction.
        db_path: Path | str = index_path if index_path is not None else ":memory:"
        self._fts = FTSIndex(
            db_path=db_path,
            indexed_frontmatter_fields=self._indexed_frontmatter_fields or None,
        )
        self._tracker = ChangeTracker(self._state_path)

        # Lazy initialisation flag.
        self._initialized = False

        # Serialise concurrent write operations on this instance.
        # Re-entrant: periodic pull tick blocks writes, then reindex() acquires
        # this lock again for its mutation phase.
        self._write_lock = threading.RLock()

        # Manager modules (dependency-injected, no back-reference).
        from markdown_vault_mcp.managers.document import DocumentManager
        from markdown_vault_mcp.managers.index import IndexManager
        from markdown_vault_mcp.managers.link import LinkManager
        from markdown_vault_mcp.managers.search import SearchManager

        # 1. LinkManager (no deps)
        self._link_mgr = LinkManager(fts=self._fts, source_dir=self._source_dir)
        # 2. IndexManager (needs fts, tracker, write_lock — NOT search_mgr)
        #    get_vectors/set_vectors use late-binding lambdas that capture
        #    self._search_mgr; they are only called at runtime after all
        #    managers are constructed.
        self._index_mgr = IndexManager(
            fts=self._fts,
            tracker=self._tracker,
            source_dir=self._source_dir,
            embeddings_path=self._embeddings_path,
            embedding_provider=self._embedding_provider,
            write_lock=self._write_lock,
            chunk_strategy=self._chunk_strategy,
            exclude_patterns=self._exclude_patterns,
            required_frontmatter=self._required_frontmatter,
            indexed_frontmatter_fields=self._indexed_frontmatter_fields,
            # Late-binding closures: self._search_mgr is assigned below and
            # only accessed at call-time, not during IndexManager.__init__.
            get_vectors=lambda: self._search_mgr.vectors,
            set_vectors=lambda v: setattr(self._search_mgr, "vectors", v),
            save_interval_s=embeddings_save_interval_s,
        )
        # 3. SearchManager (receives IndexManager callbacks via constructor)
        self._search_mgr = SearchManager(
            fts=self._fts,
            source_dir=self._source_dir,
            embeddings_path=self._embeddings_path,
            embedding_provider=self._embedding_provider,
            indexed_frontmatter_fields=self._indexed_frontmatter_fields,
            exclude_patterns=self._exclude_patterns,
            attachment_extensions=self._attachment_extensions,
            link_manager=self._link_mgr,
            flush_embeddings=self._index_mgr.flush_dirty_embeddings,
            rebuild_embeddings=lambda: self._index_mgr.build_embeddings(force=True),
            semantic_unavailable=self._index_mgr.semantic_unavailable_reason,
            chunks_per_file=chunks_per_file,
            snippet_words=snippet_words,
            length_downweight_alpha=length_downweight_alpha,
        )
        # 4. DocumentManager (needs index_mgr callbacks)
        self._doc_mgr = DocumentManager(
            fts=self._fts,
            source_dir=self._source_dir,
            write_lock=self._write_lock,
            chunk_strategy=self._chunk_strategy,
            read_only=self._read_only,
            exclude_patterns=self._exclude_patterns,
            attachment_extensions=self._attachment_extensions,
            max_attachment_size_mb=self._max_attachment_size_mb,
            max_note_read_bytes=self._max_note_read_bytes,
            on_write_callback=self._fire_write_callback,
            on_vector_update=self._index_mgr.update_vector_index,
            on_vector_dirty=self._index_mgr.mark_dirty,
        )

        # Deferred write callback queue (issue #175).  Git commit (on_write
        # callback) runs in a background worker thread so write methods
        # return immediately after the FTS update.
        #
        # Queue item shape — accepts either:
        #   - Legacy 3-tuple: (abs_path, content, operation)
        #   - New 4-tuple:    (abs_path, content, operation, captured_context)
        # The 4-tuple form propagates the producer's contextvars across
        # the async→thread boundary; required for per-request middleware
        # state (e.g., OIDC author identity) to reach the callback.
        self._callback_queue: queue.Queue[tuple[Any, ...] | None] = queue.Queue()
        self._callback_worker: threading.Thread | None = None
        self._callback_worker_lock = threading.Lock()

        # Push-on-write (AGO-802): write/edit wait for their own callbacks
        # (commit + push) and report the push on their result, so a write
        # that says it succeeded is on the remote.  The calling thread's
        # pending callbacks are collected here while it waits.
        self._await_push = getattr(on_write, "pushes_on_write", False) is True
        self._awaiting = threading.local()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def pause_writes(self) -> Iterator[None]:
        """Block all write operations until the context exits.

        Write operations are queued (blocked on the lock) rather than being
        rejected. Reads and search remain unblocked at the Python level.
        """
        with self._write_lock:
            yield

    def sync_from_remote_before_index(self) -> None:
        """One-time git fetch + ff-only update before build_index().

        Intended to run during server startup before the initial index build.
        No reindex is triggered here because build_index() will scan the updated
        working tree.
        """
        if self._git_strategy is None or self._git_pull_interval_s <= 0:
            return
        self._git_strategy.sync_once(self._source_dir)

    def start(self) -> None:
        """Start background tasks for this Collection (e.g. git pull loop)."""
        if self._git_strategy is None or self._git_pull_interval_s <= 0:
            return
        self._git_strategy.start(
            repo_path=self._source_dir,
            pull_interval_s=self._git_pull_interval_s,
            pause_writes=self.pause_writes,
            on_pull=self.reindex,
        )

    def stop(self) -> None:
        """Stop background tasks (e.g. git pull loop) without closing the collection.

        Safe to call multiple times.  A no-op if no pull loop was started.
        The SQLite connection and write callback remain open; only the pull
        loop thread is signalled to stop.
        """
        if self._git_strategy is not None:
            self._git_strategy.stop()

    def close(self) -> None:
        """Release resources held by the collection.

        Flushes deferred embeddings and pending write callbacks, then
        closes the SQLite connection and git strategy.
        """
        # 1. Drain the write-callback queue (git commits).
        if self._callback_worker is not None and self._callback_worker.is_alive():
            self._callback_queue.put(None)  # sentinel
            self._callback_worker.join(timeout=30)
            if self._callback_worker.is_alive():
                logger.warning(
                    "Write-callback worker did not finish within 30 s; "
                    "pending git commits may be lost."
                )

        # 2. Push before the embedding flush: the flush calls the embedding
        # provider and can outlast a stop timeout; unpushed commits on an
        # ephemeral clone are lost with the task (AGO-802).
        if self._git_strategy is not None:
            self._git_strategy.flush()

        # 3. Stop the startup embedding build, if one runs, then flush any
        # deferred embedding updates (a no-op while the build never swapped in),
        # then write the snapshot the save interval held back (AGO-1046).
        self._index_mgr.stop_background_build()
        # Neither may keep the git strategy and SQLite below from closing.
        for step in (
            self._index_mgr.flush_dirty_embeddings,
            self._index_mgr.persist_pending,
        ):
            try:
                step()
            except Exception:
                logger.exception("VECTOR SNAPSHOT NOT SAVED at close")

        # 4. Close git strategy (flush push, etc.).
        if self._git_strategy is not None:
            self._git_strategy.close()
        if (
            self._on_write is not None
            and self._on_write is not self._git_strategy
            and hasattr(self._on_write, "close")
        ):
            self._on_write.close()  # type: ignore[union-attr]

        # 4. Close SQLite.
        self._fts.close()

    # ------------------------------------------------------------------
    # Lazy initialisation
    # ------------------------------------------------------------------

    def _ensure_initialized(self) -> None:
        """Build the FTS index on first access if it has not been built yet."""
        if not self._initialized:
            self.build_index()

    @property
    def _vectors(self) -> VectorIndex | None:
        """Bridge property: vector index is owned by SearchManager."""
        return self._search_mgr.vectors

    @_vectors.setter
    def _vectors(self, value: VectorIndex | None) -> None:
        self._search_mgr.vectors = value

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        mode: Literal["keyword", "semantic", "hybrid"] = "keyword",
        filters: dict[str, str] | None = None,
        folder: str | None = None,
        chunks_per_file: int | None = None,
        snippet_words: int | None = None,
    ) -> list[GroupedResult]:
        """Search the collection.

        Args:
            query: Search string.
            limit: Maximum number of files (not chunks) to return.
            mode: ``"keyword"`` for BM25 FTS5, ``"semantic"`` for cosine
                similarity, or ``"hybrid"`` for Reciprocal Rank Fusion of both.
            filters: Dict of ``{frontmatter_key: value}`` pairs (AND semantics).
                Only works for fields in ``indexed_frontmatter_fields``.
            folder: If provided, restrict results to documents in this folder
                (and its sub-folders).
            chunks_per_file: Maximum number of sections returned per file.
                ``None`` uses the server default configured at startup.
            snippet_words: Width of the snippet window in words.  ``0`` returns
                the full chunk.  ``None`` uses the server default.

        Returns:
            List of :class:`~markdown_vault_mcp.types.GroupedResult` ordered
            by descending file score (max of section scores).  Each result
            wraps one document with up to ``chunks_per_file`` sections.

        Raises:
            ValueError: If *mode* is ``"semantic"`` or ``"hybrid"`` but no
                embedding provider or embeddings path is configured.
        """
        self._ensure_initialized()
        return self._search_mgr.search(
            query,
            limit=limit,
            mode=mode,
            filters=filters,
            folder=folder,
            chunks_per_file=chunks_per_file,
            snippet_words=snippet_words,
        )

    def search_coverage(
        self,
        *,
        query: str,
        folder: str | None,
        mode: Literal["keyword", "semantic", "hybrid"],
        filters: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Say what a search over *folder* could reach, for a search that found nothing (AGO-954).

        Compares the index's rows for the folder with the ``.md`` files on
        disk under it (``exclude_patterns`` applied, nothing parsed), so a
        miss can be told from a file the index lacks or holds stale.

        Returns:
            Dict with ``coverage`` (the counts) and ``note`` (one plain
            sentence built from them).
        """
        self._ensure_initialized()
        idx = self._fts.folder_coverage(folder)
        indexed = {r["path"]: r for r in idx["rows"]}

        on_disk = self._disk_files(folder)
        not_indexed = [p for p in on_disk if p not in indexed]
        changed = 0
        for path in on_disk:
            row = indexed.get(path)
            if row is None:
                continue
            try:
                mtime = (self._source_dir / path).stat().st_mtime
                # mtime is the cheap screen; the bytes' hash against the indexed
                # one decides, so a touched but unchanged file is not counted.
                since = row["indexed_at"]
                moved = (
                    mtime > since if since is not None else mtime != row["modified_at"]
                )
                if (
                    moved
                    and compute_file_hash(self._source_dir / path)
                    != row["content_hash"]
                ):
                    changed += 1
            except OSError:
                continue

        embeddings = None
        if mode in ("semantic", "hybrid"):
            status = self.embeddings_status()
            embeddings = {
                "available": status["available"],
                "chunk_count": status["chunk_count"],
            }

        coverage = {
            "folder": folder,
            "mode": mode,
            "filters": filters,
            "documents_indexed": idx["documents_indexed"],
            "newest_indexed_at": _utc(idx["newest_indexed_at"]),
            "files_on_disk": len(on_disk),
            "on_disk_not_indexed": len(not_indexed),
            "on_disk_not_indexed_paths": not_indexed[:_COVERAGE_PATHS],
            "changed_on_disk_since_indexed": changed,
            "embeddings": embeddings,
        }
        return {"coverage": coverage, "note": self._coverage_note(query, coverage)}

    def _disk_files(self, folder: str | None) -> list[str]:
        """Return the ``.md`` files under *folder* the index would hold, sorted (``""``: the root only)."""
        root = self._source_dir.resolve()
        if folder is None:
            base, pattern = root, "**/*.md"
        else:
            base = (root / folder).resolve() if folder else root
            pattern = "**/*.md" if folder else "*.md"
            if not base.is_relative_to(root) or not base.is_dir():
                return []
        out = []
        for p in base.glob(pattern, **GLOB_SYMLINK_KWARGS):
            if not p.is_file() or not is_inside_vault(p, root):
                continue
            rel = p.relative_to(root).as_posix()
            if not is_path_excluded(rel, self._exclude_patterns):
                out.append(rel)
        return sorted(out)

    @staticmethod
    def _coverage_note(query: str, cov: dict[str, Any]) -> str:
        """Build the zero-hit note from the coverage numbers: indexed count and time first."""
        folder = cov["folder"]
        if (
            folder is not None
            and folder != ""
            and cov["documents_indexed"] == 0
            and cov["files_on_disk"] == 0
        ):
            return f"No folder {folder} in the index or on disk; list_folders names the folders."
        where = (
            "the whole vault"
            if folder is None
            else ("the vault root" if folder == "" else folder)
        )
        when = (
            f"newest indexed {cov['newest_indexed_at']}"
            if cov["newest_indexed_at"] is not None
            else "index time not recorded"
        )
        note = f"No match in {cov['documents_indexed']} indexed documents under {where} ({when})."
        missing, changed = (
            cov["on_disk_not_indexed"],
            cov["changed_on_disk_since_indexed"],
        )
        if missing or changed:
            parts = []
            if missing:
                verb = "is" if missing == 1 else "are"
                parts.append(
                    f"{_files(missing)} on disk under {where} {verb} not in the index"
                )
            if changed:
                since = (
                    "has changed on disk since it was"
                    if changed == 1
                    else "have changed on disk since they were"
                )
                parts.append(f"{_files(changed)} {since} indexed")
            note += " " + ", and ".join(parts) + ", so a miss there is not absence."
        emb = cov["embeddings"]
        if emb is not None and (not emb["available"] or emb["chunk_count"] == 0):
            note += f" {cov['mode'].capitalize()} search found nothing because no embeddings are built (0 vectors)."
        if cov["mode"] == "keyword" and len(re.findall(r"\w+", query)) >= 2:
            note += " Keyword mode needs every word of the query in one section."
        return note

    # ------------------------------------------------------------------
    # Read / list
    # ------------------------------------------------------------------

    def read(self, path: str, *, section: str | None = None) -> NoteContent | None:
        """Read the full content of a document from disk.

        Args:
            path: Relative document path (e.g. ``"Journal/note.md"``).
            section: When provided, return only the section whose heading
                matches *section* exactly (case-sensitive). Pass the
                ``heading`` value from a ``search`` result unchanged for
                guaranteed match. ``None`` (the default) returns the whole
                document. Raises :exc:`ValueError` if the section is not found.

        Returns:
            A :class:`~markdown_vault_mcp.types.NoteContent` instance, or ``None``
            if the file does not exist.
        """
        self._ensure_initialized()
        return self._doc_mgr.read(path, section=section)

    def headings(self, path: str) -> dict[str, Any] | None:
        """Return every heading of the note at *path* with its level, read from the file (Plan 323 §4.1).

        Delegates to :meth:`DocumentManager.headings`; ``None`` when no file is at *path*.
        """
        self._ensure_initialized()
        return self._doc_mgr.headings(path)

    def missing_path_hint(self, path: str) -> str:
        """Return a hint naming the indexed documents a not-found *path* may mean (AGO-189).

        Empty-safe for any path; the text starts with a space so it appends to an error message.
        """
        self._ensure_initialized()
        return self._doc_mgr.missing_path_hint(path)

    def list(
        self,
        *,
        folder: str | None = None,
        pattern: str | None = None,
        include_attachments: bool = False,
    ) -> list[NoteInfo | AttachmentInfo]:
        """List documents (and optionally attachments) in the collection.

        Args:
            folder: If provided, only return documents in this folder (and
                sub-folders).
            pattern: Unix glob matched against the relative path using
                :func:`fnmatch.fnmatch`.  Example: ``"Journal/*.md"``.
            include_attachments: When ``True``, also return non-.md files
                that match the attachment allowlist.  Each
                :class:`~markdown_vault_mcp.types.AttachmentInfo` entry
                includes ``kind="attachment"`` and ``mime_type``.

        Returns:
            List of :class:`~markdown_vault_mcp.types.NoteInfo` (and
            optionally :class:`~markdown_vault_mcp.types.AttachmentInfo`)
            objects.
        """
        self._ensure_initialized()
        return self._search_mgr.list(
            folder=folder, pattern=pattern, include_attachments=include_attachments
        )

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def build_index(self, *, force: bool = False) -> IndexStats:
        """Scan source_dir and build the FTS index.

        If the index already contains documents and *force* is ``False``,
        this is a no-op.  ``force=True`` drops all existing data and rebuilds
        from scratch.

        Args:
            force: When ``True``, drop and rebuild the index unconditionally.

        Returns:
            :class:`~markdown_vault_mcp.types.IndexStats` describing what was indexed.
        """
        # Check if index already has data and we are not forcing.
        if not force and self._initialized:
            existing = self._fts.list_notes()
            if existing:
                logger.debug(
                    "build_index: index already populated (%d docs), skipping",
                    len(existing),
                )
                return IndexStats(
                    documents_indexed=len(existing),
                    chunks_indexed=0,
                    skipped=0,
                )

        result = self._index_mgr.build_index(force=force)
        self._initialized = True
        return result

    def reindex(self) -> ReindexResult:
        """Incrementally update the index based on file changes.

        Returns:
            :class:`~markdown_vault_mcp.types.ReindexResult` with counts of changes
            applied.
        """
        self._ensure_initialized()
        return self._index_mgr.reindex()

    def build_embeddings(self, *, force: bool = False) -> int:
        """Build the vector index from all chunks currently in the FTS index.

        Args:
            force: If ``True``, rebuild from scratch even if a vector index
                already exists on disk.

        Without *force*, a persisted index is reconciled with the current
        chunks by content hash: only new or changed chunks are embedded.

        Returns:
            Number of chunks newly embedded.

        Raises:
            ValueError: If ``embedding_provider`` or ``embeddings_path`` is
                not configured.
        """
        self._ensure_initialized()
        return self._index_mgr.build_embeddings(force=force)

    def start_background_embeddings(self) -> None:
        """Build the vector index on a background thread (the server's startup).

        Keyword search answers meanwhile; semantic search, hybrid search and
        ``get_similar`` refuse with a named reason until the build swaps in,
        and a failed build retries on a bounded backoff instead of ending
        the process (AGO-932).  A no-op when embeddings are not configured.
        """
        self._ensure_initialized()
        self._index_mgr.start_background_build()

    def embeddings_status(self) -> dict:
        """Return status information about the vector index.

        Returns:
            Dict with keys ``provider``, ``chunk_count``, ``path``,
            ``available``.
        """
        return self._index_mgr.embeddings_status()

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def list_folders(self) -> list[str]:
        """Return all distinct folder values across the indexed collection.

        Returns:
            Sorted list of folder strings (``""`` for the collection root).
        """
        self._ensure_initialized()
        return self._search_mgr.list_folders()

    def list_tags(self, field: str = "tags") -> list[str]:
        """Return all distinct values indexed for a given frontmatter field.

        If *field* was not in ``indexed_frontmatter_fields``, returns ``[]``.

        Args:
            field: Frontmatter key to query (default: ``"tags"``).

        Returns:
            Sorted list of distinct value strings.
        """
        self._ensure_initialized()
        return self._search_mgr.list_tags(field)

    def get_toc(self, path: str) -> list[dict[str, Any]]:
        """Return table of contents for a document.

        Queries the FTS sections table for headings and prepends the document
        title as a synthetic H1 entry.

        Args:
            path: Relative path to the document (e.g. ``"notes/intro.md"``).

        Returns:
            List of ``{"heading": str, "level": int}`` dicts ordered by
            position, with the document title prepended as level 1.

        Raises:
            ValueError: If no document exists at the given path.
        """
        self._ensure_initialized()
        return self._doc_mgr.get_toc(path)

    def get_backlinks(self, path: str) -> list[BacklinkInfo]:
        """Return all documents that link to the given document.

        Args:
            path: Relative path of the target document
                (e.g. ``"notes/topic.md"``).

        Returns:
            List of :class:`~markdown_vault_mcp.types.BacklinkInfo` objects
            for each document that contains a link pointing to ``path``.

        Raises:
            ValueError: If no document exists at the given path.
        """
        self._ensure_initialized()
        return self._link_mgr.get_backlinks(path)

    def get_outlinks(self, path: str) -> list[OutlinkInfo]:
        """Return all links from the given document to other documents.

        The ``exists`` field on each :class:`~markdown_vault_mcp.types.OutlinkInfo`
        indicates whether the target document is currently indexed.

        Args:
            path: Relative path of the source document
                (e.g. ``"notes/topic.md"``).

        Returns:
            List of :class:`~markdown_vault_mcp.types.OutlinkInfo` objects for
            each link originating from ``path``.

        Raises:
            ValueError: If no document exists at the given path.
        """
        self._ensure_initialized()
        return self._link_mgr.get_outlinks(path)

    def get_broken_links(self, *, folder: str | None = None) -> list[BrokenLinkInfo]:
        """Return all links whose target does not exist in the collection.

        Args:
            folder: If provided, restrict to source documents in this folder
                (exact match or sub-folder prefix).

        Returns:
            List of :class:`~markdown_vault_mcp.types.BrokenLinkInfo` objects.
        """
        self._ensure_initialized()
        return self._link_mgr.get_broken_links(folder=folder)

    def get_similar(
        self,
        path: str,
        *,
        limit: int = 10,
        chunks_per_file: int | None = None,
    ) -> list[GroupedResult]:
        """Return semantically similar documents grouped by file.

        See :meth:`SearchManager.get_similar` for details.  Returns
        :class:`~markdown_vault_mcp.types.GroupedResult` objects ordered by
        descending file score; each result wraps one document with up to
        ``chunks_per_file`` sections.

        Args:
            path: Relative path of the reference document.
            limit: Maximum number of files to return.
            chunks_per_file: Maximum sections per result file.

        Returns:
            List of grouped results.
        """
        self._ensure_initialized()
        return self._search_mgr.get_similar(
            path, limit=limit, chunks_per_file=chunks_per_file
        )

    def get_recent(
        self, *, limit: int = 20, folder: str | None = None
    ) -> list[NoteInfo]:
        """Return the most recently modified documents.

        Args:
            limit: Maximum number of documents to return.
            folder: If provided, restrict to documents in this folder
                (exact match or sub-folder prefix).

        Returns:
            List of :class:`~markdown_vault_mcp.types.NoteInfo` objects
            ordered by modification time (most recent first).
        """
        self._ensure_initialized()
        return self._search_mgr.get_recent(limit=limit, folder=folder)

    def last_commit_times(self, paths: list[str]) -> dict[str, float | None]:
        """Return when each document last changed in git, by its author time.

        Args:
            paths: Relative paths of documents in the collection.

        Returns:
            A mapping from each path to a Unix timestamp, or to ``None`` when
            git cannot say (no git strategy, an uncommitted file, a shallow
            clone's boundary, a timeout).  See
            :meth:`~markdown_vault_mcp.git.GitWriteStrategy.last_commit_times`.
        """
        if self._git_strategy is None or not paths:
            return dict.fromkeys(paths)
        abs_of = {p: self._source_dir / p for p in paths}
        times = self._git_strategy.last_commit_times(
            self._source_dir, list(abs_of.values())
        )
        out: dict[str, float | None] = {}
        for p, a in abs_of.items():
            t = times.get(a)
            out[p] = None if t is None else float(t)
        return out

    def get_context(
        self,
        path: str,
        *,
        similar_limit: int = 5,
        link_limit: int = 10,
    ) -> NoteContext:
        """Return a consolidated context dossier for a document.

        Combines backlinks, outlinks, similar notes, folder peers, and
        indexed frontmatter tags into a single response, saving the caller
        multiple round trips.

        Args:
            path: Relative path of the document (e.g. ``"notes/topic.md"``).
            similar_limit: Maximum number of similar notes to include.
            link_limit: Maximum number of backlinks and outlinks to include.

        Returns:
            A :class:`~markdown_vault_mcp.types.NoteContext` object.  Its
            ``similar`` field is a list of
            :class:`~markdown_vault_mcp.types.GroupedResult` entries, each
            with exactly one section (chunks_per_file=1) so the dossier
            stays compact.

        Raises:
            ValueError: If no document exists at the given path.
        """
        self._ensure_initialized()
        return self._search_mgr.get_context(
            path, similar_limit=similar_limit, link_limit=link_limit
        )

    def get_orphan_notes(self) -> list[NoteInfo]:
        """Return all documents with no inbound or outbound links.

        A document is an orphan if it has zero outlinks and is not referenced
        by any other document's links.

        Returns:
            List of :class:`~markdown_vault_mcp.types.NoteInfo` objects,
            ordered by path.
        """
        self._ensure_initialized()
        return self._link_mgr.get_orphan_notes()

    def get_most_linked(self, *, limit: int = 10) -> list[MostLinkedNote]:
        """Return the documents with the most inbound links.

        Args:
            limit: Maximum number of results to return. Default 10.

        Returns:
            List of :class:`~markdown_vault_mcp.types.MostLinkedNote` ordered
            by backlink_count descending.
        """
        self._ensure_initialized()
        return self._link_mgr.get_most_linked(limit=limit)

    def get_connection_path(
        self, source: str, target: str, max_depth: int = 10
    ) -> list[str] | None:
        """Return the shortest undirected path between two notes.

        Treats the link graph as undirected — a link in either direction
        counts as a connection.  Uses BFS with a configurable depth cap.

        Args:
            source: Vault-relative path of the starting note.
            target: Vault-relative path of the destination note.
            max_depth: Maximum path length in edges.  Clamped to ``[1, 10]``.
                Defaults to ``10``.

        Returns:
            Ordered list of vault-relative paths from *source* to *target*
            (inclusive), or ``None`` if unreachable within *max_depth* hops.

        Raises:
            ValueError: If *source* or *target* is not found in the index.
        """
        self._ensure_initialized()
        return self._link_mgr.get_connection_path(source, target, max_depth=max_depth)

    # ------------------------------------------------------------------
    # Git history query methods
    # ------------------------------------------------------------------

    def get_history(
        self,
        path: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 20,
    ) -> list[HistoryEntry]:
        """Return commits that touched a note or the whole vault.

        When *path* is ``None``, queries the full vault history.  Returns an
        empty list for vaults whose source directory is not inside a git
        repository.

        Args:
            path: Vault-relative path of the note to filter on (e.g.
                ``"notes/alpha.md"``).  Must end with ``.md``.  ``None``
                returns vault-wide history.
            since: ISO 8601 datetime string or git date expression (e.g.
                ``"1 week ago"``).  Passed as ``--since`` to ``git log``.
                ``None`` disables the filter.
            until: ISO 8601 datetime string or git date expression, passed as
                ``--until`` to ``git log``.  ``None`` disables the filter.
                Both ``since`` and ``until`` boundaries are **inclusive**: a
                commit whose committer date equals either endpoint is included
                in the result.
            limit: Maximum number of commits to return.  Clamped to
                ``[1, 100]``.  Defaults to ``20``.

        Returns:
            List of :class:`~markdown_vault_mcp.types.HistoryEntry` ordered
            newest-first.  Empty list when the vault has no git history or
            the note has no commits in the given range.  The
            ``paths_changed`` field on each entry is populated for vault-wide
            queries (``path=None``); it is always empty for single-note
            queries, since the path is already determined by the query
            arguments — callers know which file the commit touched without
            needing it echoed back.

        Raises:
            ValueError: If *path* is provided but fails path validation.
        """
        if self._git_strategy is None:
            return []
        abs_path: Path | None = None
        if path is not None:
            abs_path = self._validate_path(path)
        return self._git_strategy.get_file_history(
            self._source_dir, abs_path, since, limit, until=until
        )

    def note_section(
        self,
        path: str,
        heading: str,
        quote_bytes: int,
        *,
        author_email: str | None,
        program_path: str,
    ) -> dict[str, Any]:
        """Quote the opening of a note's section, dated by git (Agora Plan 235 step 1).

        Reads the file on disk, not the index (see
        :mod:`markdown_vault_mcp.note_section` for the section and quote
        rules).  ``written`` is the newest commit, by author time, among the
        quoted lines (``git blame``); ``writes_since`` counts *author_email*'s
        commits under *program_path* after it.

        Args:
            path: Vault-relative path of the note (must end with ``.md``).
            heading: The section's heading, or its opening words.
            quote_bytes: The most UTF-8 bytes the quote may take.
            author_email: Whose writes ``writes_since`` counts; ``None`` to
                not count.
            program_path: Vault-relative folder the count is limited to
                (``""`` for the whole vault).

        Returns:
            Found: ``heading``, ``quote``, ``more_bytes``, ``written``
            (``{at, author_email, sha}`` or ``None``), ``writes_since``
            (``{count, path}`` or ``None``) and ``git`` (``"ok"``, or
            ``"no_git"`` when the history cannot be read: no repository, a
            shallow clone, an untracked or uncommitted quoted line, an empty
            quote).  Missed: ``{"error": "no_section" | "ambiguous" |
            "unreadable"}``, with ``headings`` for ``ambiguous``.
        """
        from pathlib import Path

        from markdown_vault_mcp.note_section import SectionMiss, cut_quote, find_section

        try:
            abs_path = self._validate_path(path)
            content = abs_path.read_text(encoding="utf-8")
        except (ValueError, OSError):
            return {"error": "unreadable"}
        lines = content.split("\n")
        section = find_section(lines, heading)
        if isinstance(section, SectionMiss):
            if section.error == "ambiguous":
                return {"error": "ambiguous", "headings": list(section.headings)}
            return {"error": section.error}
        q = cut_quote(lines[section.body_start : section.end], max(0, quote_bytes))
        found: dict[str, Any] = {
            "heading": section.heading,
            "quote": q.quote,
            "more_bytes": q.more_bytes,
            "written": None,
            "writes_since": None,
            "git": "no_git",
        }
        git = self._git_strategy
        if git is None or q.first < 0 or git.is_shallow(self._source_dir) is not False:
            return found
        written = git.blame_newest(
            self._source_dir,
            abs_path,
            section.body_start + q.first + 1,
            section.body_start + q.last + 1,
        )
        if written is None:
            return found
        found["git"] = "ok"
        found["written"] = {
            "at": written.at,
            "author_email": written.author_email,
            "sha": written.sha,
        }
        root = Path(self._source_dir).resolve()
        prefix = (root / program_path).resolve()
        if author_email and prefix.is_relative_to(root):
            count = git.count_author_commits(
                self._source_dir, written.sha, author_email, prefix
            )
            if count is not None:
                found["writes_since"] = {"count": count, "path": program_path}
        return found

    def notes_naming(
        self,
        *,
        author_email: str,
        open_path: str | None,
        names: SourceNames,
        quote_chars: int,
        as_of: str | None = None,
        time_limit_s: float | None = None,
    ) -> dict[str, Any]:
        """Say which of one author's notes in ``docs/`` name a source (Agora Plan 502).

        Reads the notes and their git history, not the index.  See
        :mod:`markdown_vault_mcp.notes_naming` for whose a passage is and
        since when.

        Args:
            author_email: Whose notes; no one else's passage is counted,
                dated or quoted.
            open_path: The shelf file being opened (under
                ``docs/reference/``), whose names are worked out here; or
                ``None``.
            names: The names the caller worked out (a web page's).
            quote_chars: The most characters a quoted passage may take.
            as_of: The moment (ISO 8601) the notes are read and dated as of;
                now when ``None``.
            time_limit_s: Where to stop with what is dated by then; the
                module's own limit when ``None``.

        Returns:
            ``of``, ``count``, ``partial``, ``matched``, ``oldest``, ``latest`` and
            ``git``, as the tool returns them.
        """
        from markdown_vault_mcp import notes_naming as nn

        limit = nn.TIME_LIMIT_S if time_limit_s is None else time_limit_s
        return nn.answer(
            self._git_strategy,
            self._source_dir,
            open_path,
            names,
            author_email,
            quote_chars,
            time.monotonic() + limit,
            as_of,
        )

    def get_diff(
        self,
        path: str,
        since_sha: str | None = None,
        since_timestamp: str | None = None,
        per_commit: bool = False,
        limit: int | None = None,
    ) -> str | list[CommitDiff]:
        """Return the diff of a note between a reference point and HEAD.

        Exactly one of *since_sha* or *since_timestamp* must be supplied.

        Args:
            path: Vault-relative path of the note to diff.  Must end with
                ``.md``.
            since_sha: A commit SHA (full or abbreviated, at least 4 hex
                digits) to diff from.  Mutually exclusive with
                *since_timestamp*.
            since_timestamp: ISO 8601 datetime string, resolved via
                ``git rev-list --before=<ts> -1 HEAD`` to the most recent
                commit at or before that instant.  Boundary is
                **inclusive**: a commit whose committer date equals
                *since_timestamp* IS the resolved ref.  Mutually exclusive
                with *since_sha*.
            per_commit: When ``False`` (default), return a single unified diff
                string from the reference point to HEAD.  When ``True``,
                return one :class:`~markdown_vault_mcp.types.CommitDiff` per
                intervening commit.
            limit: When *per_commit* is ``True``, cap the number of
                intervening commits returned to the *limit* most recent ones.
                Clamped to ``[1, 100]``.  ``None`` (the default) means
                unbounded (still bounded by the underlying ``since..HEAD``
                range).  Silently ignored when *per_commit* is ``False``.

        Returns:
            A unified diff string when *per_commit* is ``False``, or a list of
            :class:`~markdown_vault_mcp.types.CommitDiff` when *per_commit* is
            ``True``.  Returns an empty string / empty list when the note has
            no changes in the given range.

        Raises:
            ValueError: If exactly one of *since_sha* / *since_timestamp* is
                not supplied, *since_sha* contains invalid characters, or the
                resolved ref is not found in history.
        """
        if self._git_strategy is None:
            return [] if per_commit else ""

        if (since_sha is None) == (since_timestamp is None):
            raise ValueError(
                "Exactly one of 'since_sha' or 'since_timestamp' must be provided"
            )

        abs_path = self._validate_path(path)

        if since_sha is not None and not re.fullmatch(r"[0-9a-f]{4,40}", since_sha):
            raise ValueError(
                f"Invalid SHA {since_sha!r}: must be 4-40 lowercase hex digits"
            )

        return self._git_strategy.get_file_diff(
            self._source_dir,
            abs_path,
            ref=since_sha,
            per_commit=per_commit,
            since_timestamp=since_timestamp,
            limit=limit if per_commit else None,
        )

    def stats(self) -> CollectionStats:
        """Return collection-wide statistics.

        Returns:
            :class:`~markdown_vault_mcp.types.CollectionStats` snapshot.
        """
        self._ensure_initialized()

        rows = self._fts.list_notes()
        doc_count = len(rows)

        # Chunk count via the public FTSIndex method.
        chunk_count = self._fts.count_chunks()

        folders = self._fts.list_folders()
        folder_count = len(folders)

        semantic_available = (
            self._embedding_provider is not None
            and self._embeddings_path is not None
            and self._index_mgr.semantic_unavailable_reason() is None
        )

        exts = effective_attachment_extensions(self._attachment_extensions)
        attachment_extensions = ["*"] if "*" in exts else sorted(exts)

        return CollectionStats(
            document_count=doc_count,
            chunk_count=chunk_count,
            folder_count=folder_count,
            semantic_search_available=semantic_available,
            indexed_frontmatter_fields=list(self._indexed_frontmatter_fields),
            attachment_extensions=attachment_extensions,
            link_count=self._fts.count_links(),
            broken_link_count=self._fts.count_broken_links(),
            orphan_count=self._fts.count_orphans(),
        )

    # ------------------------------------------------------------------
    # Write operations (delegated to DocumentManager)
    # ------------------------------------------------------------------

    def _validate_path(self, path: str) -> Path:
        """Resolve a relative path and validate it is inside source_dir.

        Args:
            path: Relative document path.

        Returns:
            The resolved absolute path.

        Raises:
            ValueError: If the path escapes the source directory or does
                not end with ``.md``.
        """
        from markdown_vault_mcp.utils import validate_path

        return validate_path(path, self._source_dir)

    def _validate_attachment_path(self, path: str) -> Path:
        """Resolve and validate a non-.md attachment path."""
        return self._doc_mgr._validate_attachment_path(path)

    def check_write_prefix(self, path: str) -> None:
        """Refuse a write outside the configured ``write_prefix``.

        See :func:`markdown_vault_mcp.utils.check_write_prefix`.

        Raises:
            ValueError: If *path* is not inside the write prefix.
        """
        from markdown_vault_mcp.utils import check_write_prefix

        check_write_prefix(path, self._write_prefix, self._source_dir)

    def _ensure_callback_worker(self) -> None:
        """Start the background write-callback worker if not running."""
        with self._callback_worker_lock:
            if self._callback_worker is not None and self._callback_worker.is_alive():
                return

            def _worker() -> None:
                while True:
                    item = self._callback_queue.get()
                    if item is None:
                        break
                    # Backward-compatible unpack: legacy 3-tuple OR new
                    # 4-tuple (with captured producer-side context). The
                    # 4-tuple form propagates contextvars set by the
                    # async middleware (e.g., per-request OIDC author
                    # identity) across the asyncio→thread boundary.
                    # A 5-tuple adds a Future for a writer awaiting its
                    # callback (push-on-write, AGO-802).
                    future: concurrent.futures.Future[object] | None = None
                    if len(item) == 5:
                        abs_path, content, operation, ctx, future = item
                    elif len(item) == 4:
                        abs_path, content, operation, ctx = item
                    else:
                        abs_path, content, operation = item
                        ctx = None
                    outcome: object = None
                    try:
                        if self._on_write is None:
                            logger.error(
                                "Write callback is None in worker; dropping %s (%s)",
                                abs_path,
                                operation,
                            )
                            continue
                        # Re-narrow operation to the Literal expected by
                        # WriteCallback (queue items are typed loosely
                        # to accept legacy 3-tuple OR new 4-tuple form).
                        op: Literal["write", "edit", "delete", "rename"] = operation
                        if ctx is not None:
                            outcome = ctx.run(self._on_write, abs_path, content, op)
                        else:
                            outcome = self._on_write(abs_path, content, op)
                    except Exception as exc:
                        logger.error(
                            "Write callback failed for %s (%s)",
                            abs_path,
                            operation,
                            exc_info=True,
                        )
                        outcome = exc
                    finally:
                        if future is not None:
                            future.set_result(outcome)

            self._callback_worker = threading.Thread(
                target=_worker, daemon=True, name="write-callback"
            )
            self._callback_worker.start()

    def _fire_write_callback(
        self, abs_path: Path, content: str, operation: str
    ) -> None:
        """Submit a write callback to the background worker thread.

        Captures the producer-side ``contextvars`` context and includes
        it in the queue payload so the worker thread can re-enter it via
        ``ctx.run(...)``. This is required for per-request middleware
        state (e.g., OIDC author identity set by GitAuthorAttribution-
        Middleware) to reach the callback running on the dedicated
        write-callback thread.
        """
        if self._on_write is None:
            return
        self._ensure_callback_worker()
        import contextvars

        ctx = contextvars.copy_context()
        waiting: list[concurrent.futures.Future[object]] | None = getattr(
            self._awaiting, "futures", None
        )
        if waiting is None:
            self._callback_queue.put((abs_path, content, operation, ctx))
            return
        future: concurrent.futures.Future[object] = concurrent.futures.Future()
        waiting.append(future)
        self._callback_queue.put((abs_path, content, operation, ctx, future))

    def _awaiting_push(self, call: Callable[[], _R]) -> _R:
        """Run a write, then wait for its git callbacks and report the push.

        Push-on-write only (AGO-802); otherwise *call* runs as before and the
        commit and push stay in the background.  The wait happens after the
        write has released the write lock.
        """
        if not self._await_push:
            return call()
        futures: list[concurrent.futures.Future[object]] = []
        self._awaiting.futures = futures
        try:
            result = call()
        finally:
            self._awaiting.futures = None
        if not futures:
            return result
        errors: list[str] = []
        commit: str | None = None
        for future in futures:
            try:
                outcome = future.result(timeout=_PUSH_WAIT_S)
            except concurrent.futures.TimeoutError:
                errors.append(
                    f"commit and push did not finish within {_PUSH_WAIT_S:.0f} s"
                )
                continue
            if isinstance(outcome, PushOutcome):
                commit = outcome.commit or commit
                if not outcome.pushed:
                    errors.append(outcome.error or "push failed")
            elif isinstance(outcome, Exception):
                errors.append(f"git callback failed: {outcome}")
            else:
                errors.append("no push ran (git disabled or closed)")
        return dataclasses.replace(
            result,
            pushed=not errors,
            push_error="; ".join(errors) or None,
            commit=commit,
        )

    def read_attachment(self, path: str) -> AttachmentContent:
        """Read the binary content of a non-.md attachment.

        Delegates to :meth:`DocumentManager.read_attachment`.
        """
        return self._doc_mgr.read_attachment(path)

    def describe_attachment(self, path: str) -> AttachmentPointer:
        """Say what a non-text attachment is and where its text is, without its bytes.

        Delegates to :meth:`DocumentManager.describe_attachment`.
        """
        return self._doc_mgr.describe_attachment(path)

    def write_attachment(
        self,
        path: str,
        content: bytes,
        if_match: str | None = None,
        *,
        skip_size_cap: bool = False,
    ) -> WriteResult:
        """Create or overwrite a non-.md attachment.

        Delegates to :meth:`DocumentManager.write_attachment`.  Pass
        ``skip_size_cap=True`` from callers that have their own size
        gate (e.g. the ``create_upload_link`` receiver path, which has
        already validated against ``MARKDOWN_VAULT_MCP_UPLOAD_MAX_BYTES``);
        leave ``False`` for base64 callers of the MCP ``write`` tool.
        """
        self.check_write_prefix(path)
        self._ensure_initialized()
        return self._doc_mgr.write_attachment(
            path, content, if_match=if_match, skip_size_cap=skip_size_cap
        )

    def write(
        self,
        path: str,
        content: str,
        frontmatter: dict | None = None,
        if_match: str | None = None,
        *,
        allow_escapes: bool = True,
    ) -> WriteResult:
        """Create or overwrite a document.

        Creates intermediate directories as needed.  If *frontmatter* is
        provided, it is serialised as a YAML header at the top of the file.

        Args:
            path: Relative document path (e.g. ``"notes/topic.md"``).
            content: Markdown body (excluding frontmatter).
            frontmatter: Optional frontmatter dict serialised as a YAML header.
            if_match: Optional etag from a previous :meth:`read` call.  When
                provided, the write is only performed if the current file hash
                matches this value, preventing overwrites of concurrent
                modifications.  Pass ``None`` (default) to skip the check.
            allow_escapes: When ``False``, refuse a write that adds
                backslash-escaped quotes outside code (AGO-853).

        Returns:
            :class:`~markdown_vault_mcp.types.WriteResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            ConcurrentModificationError: If *if_match* is provided and does
                not match the current file hash.
            ValueError: If *path* escapes the source directory or lies
                outside the write prefix.
        """
        self.check_write_prefix(path)
        self._ensure_initialized()
        return self._awaiting_push(
            lambda: self._doc_mgr.write(
                path,
                content,
                frontmatter=frontmatter,
                if_match=if_match,
                allow_escapes=allow_escapes,
            )
        )

    def edit(
        self,
        path: str,
        old_text: str | None = None,
        new_text: str = "",
        if_match: str | None = None,
        line_start: int | None = None,
        line_end: int | None = None,
        *,
        allow_escapes: bool = True,
    ) -> EditResult:
        """Patch a section of a document.

        Replaces the first occurrence of *old_text* with *new_text*, or
        replaces the line range [*line_start*, *line_end*] when line numbers
        are given instead.

        Args:
            path: Relative document path.
            old_text: Exact text to replace (must occur exactly once).
                Mutually exclusive with *line_start* / *line_end*.
            new_text: Replacement text (may be empty to delete *old_text*).
            if_match: Optional etag for optimistic concurrency; see
                :meth:`write`.
            line_start: 1-based start line for line-range mode.
            line_end: 1-based end line (inclusive) for line-range mode.
            allow_escapes: When ``False``, refuse an edit that adds
                backslash-escaped quotes outside code (AGO-853).

        Returns:
            :class:`~markdown_vault_mcp.types.EditResult`.

        Raises:
            EditConflictError: If *old_text* is not found or appears more than
                once.
            ReadOnlyError: If the collection is read-only.
            ConcurrentModificationError: If *if_match* is provided and does
                not match.
            ValueError: If *path* escapes the source directory or lies
                outside the write prefix.
        """
        self.check_write_prefix(path)
        self._ensure_initialized()
        return self._awaiting_push(
            lambda: self._doc_mgr.edit(
                path,
                old_text=old_text,
                new_text=new_text,
                if_match=if_match,
                line_start=line_start,
                line_end=line_end,
                allow_escapes=allow_escapes,
            )
        )

    def delete(self, path: str, if_match: str | None = None) -> DeleteResult:
        """Delete a document or attachment.

        Removes the file from disk and purges its entries from the FTS and
        vector indices.

        Args:
            path: Relative path of the document or attachment to remove.
            if_match: Optional etag for optimistic concurrency; see
                :meth:`write`.

        Returns:
            :class:`~markdown_vault_mcp.types.DeleteResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            ConcurrentModificationError: If *if_match* is provided and does
                not match.
            DocumentNotFoundError: If *path* does not exist.
            ValueError: If *path* lies outside the write prefix.
        """
        self.check_write_prefix(path)
        self._ensure_initialized()
        return self._doc_mgr.delete(path, if_match=if_match)

    def rename(
        self,
        old_path: str,
        new_path: str,
        if_match: str | None = None,
        *,
        update_links: bool = False,
    ) -> RenameResult:
        """Rename or move a document, an attachment or a folder.

        Moves the file (or the whole folder, keeping its tree) on disk and
        updates the FTS / vector indices.  When
        *update_links* is ``True``, all wikilinks and markdown links in other
        documents that pointed to *old_path* are rewritten to *new_path*.

        Args:
            old_path: Current relative path of the document or attachment.
            new_path: Desired relative path after the move.
            if_match: Optional etag for optimistic concurrency; see
                :meth:`write`.
            update_links: When ``True``, rewrite internal links across the
                vault to reflect the new path.  Defaults to ``False``.

        Returns:
            :class:`~markdown_vault_mcp.types.RenameResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            ConcurrentModificationError: If *if_match* is provided and does
                not match.
            DocumentNotFoundError: If *old_path* does not exist.
            DocumentExistsError: If *new_path* already exists.
            ValueError: If *old_path* or *new_path* escapes the source
                directory or lies outside the write prefix, or a folder
                would move into its own subtree.
        """
        self.check_write_prefix(old_path)
        self.check_write_prefix(new_path)
        self._ensure_initialized()
        return self._doc_mgr.rename(
            old_path, new_path, if_match=if_match, update_links=update_links
        )
