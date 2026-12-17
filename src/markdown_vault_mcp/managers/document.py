"""Document CRUD, attachment, and path-validation manager.

Handles all read/write/edit/delete/rename operations, attachment I/O,
path validation, and backlink updates — all with dependency injection
and no back-reference to :class:`Collection`.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import re
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import frontmatter as fm

from markdown_vault_mcp.exceptions import (
    ConcurrentModificationError,
    DocumentExistsError,
    DocumentNotFoundError,
    EditConflictError,
    ReadOnlyError,
)
from markdown_vault_mcp.hashing import compute_etag, compute_file_hash
from markdown_vault_mcp.scanner import parse_note
from markdown_vault_mcp.types import (
    NOT_TEXT_ATTACHMENT_KINDS,
    AttachmentContent,
    AttachmentPointer,
    DeleteResult,
    EditResult,
    NoteContent,
    RenameResult,
    WriteResult,
)
from markdown_vault_mcp.utils import (
    ATTACHMENT_NOT_FOUND_HINT,
    effective_attachment_extensions,
    is_path_excluded,
    missing_path_hint,
    validate_path,
)
from markdown_vault_mcp.utils.fs import is_inside_vault
from markdown_vault_mcp.utils.links import (
    apply_link_replacement as _apply_link_replacement,
)
from markdown_vault_mcp.utils.links import (
    compute_new_raw_target as _compute_new_raw_target,
)
from markdown_vault_mcp.utils.readback import readback
from markdown_vault_mcp.utils.text import (
    build_position_map as _build_position_map,
)
from markdown_vault_mcp.utils.text import (
    find_closest_match as _find_closest_match,
)
from markdown_vault_mcp.utils.text import (
    normalize_text as _normalize_text,
)
from markdown_vault_mcp.utils.write_guards import check_added_escapes

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from markdown_vault_mcp.fts_index import FTSIndex
    from markdown_vault_mcp.scanner import ChunkStrategy
    from markdown_vault_mcp.types import ParsedNote

logger = logging.getLogger(__name__)

_ATX_OPEN = re.compile(r"^#{1,6}[ \t]+")
_ATX_CLOSE = re.compile(r"[ \t]+#+[ \t]*$")


# The rule and the permitted next act an anchor refusal carries (AGO-853,
# AGO-854).  Nothing is written when either is raised.
_ANCHOR_RULE_MANY = (
    " (rule: an edit's old_text matches exactly once). Nothing was "
    "changed. Next: widen old_text with the text around it until it matches "
    "once, or scope it with line_start/line_end from a fresh 'read'."
)
_ANCHOR_RULE_NONE = (
    " (0 matches; rule: an edit's old_text matches exactly once). "
    "Nothing was changed. Next: 'read' the section first and copy old_text "
    "from it as written; an anchor recalled from memory drifts."
)


def _strip_atx_markers(heading: str) -> str:
    """Return *heading* without a leading ATX marker ("## ") or a closing "#" run, else unchanged."""
    if not _ATX_OPEN.match(heading):
        return heading
    return _ATX_CLOSE.sub("", _ATX_OPEN.sub("", heading)).strip()


# AGO-849: the section-miss listing travels as a tool ERROR, and an MCP client may cut a long
# error in its middle (Claude Code's "... [N characters truncated] ..." keeps the two ends). A
# 145-heading map of ~200-character headings lost its middle headings so, and its author could not
# name them. Past this budget each heading is listed by its opening words, and an opening opens it.
_LISTING_BUDGET = 8000
_LISTING_MIN_CHARS = 24


# AGO-854: a section miss names its rule, that nothing was read, and one next act. The query is echoed
# by its opening words, so a long one cannot push the listing past a client's cut (AGO-849).
_ECHO_CHARS = 200
_SECTION_MISS_RULE = (
    " (rule: section= names a heading as written, the words it starts with, or its number, as 6.3 or §6.3)."
    " Nothing was read. Next: name one of these"
)
_SECTION_ONE_RULE = " (rule: section= opens exactly one heading). Nothing was read. Next: name one more fully: "


def _opening(heading: str, max_chars: int) -> str:
    """Return *heading* cut to at most *max_chars* at a word boundary (whole when it fits)."""
    if len(heading) <= max_chars:
        return heading
    cut = heading[:max_chars].rsplit(" ", 1)[0]
    return cut or heading[:max_chars]


def _heading_listing(headings: list[str], *, in_doc: int | None = None) -> str:
    """List *headings* by repr, each shortened to its opening words when the whole list passes the budget.

    Shortened, a long list can still pass the budget (a 3,000-heading document); then only the first
    headings that fit are listed, with how many are left out and that ``headings_only`` lists all
    *in_doc* (the document's heading count; AGO-1093).
    """
    listing = ", ".join(repr(h) for h in headings)
    if len(listing) <= _LISTING_BUDGET:
        return listing
    # Never left to a client's cut (AGO-849): shorten every heading to its opening words, say so,
    # and say that an opening opens the section.
    per = max(_LISTING_MIN_CHARS, _LISTING_BUDGET // len(headings) - 4)
    shown: list[str] = []
    used = 0
    for h in headings:
        item = repr(_opening(h, per))
        if shown and used + 2 + len(item) > _LISTING_BUDGET:
            break
        shown.append(item)
        used += len(item) + (2 if len(shown) > 1 else 0)
    out = (
        ", ".join(shown)
        + f". Headings longer than {per} characters are shown by their "
        "opening words; pass an opening as section= and it opens the one "
        "heading that starts with it"
    )
    rest = len(headings) - len(shown)
    if rest:
        total = in_doc if in_doc is not None else len(headings)
        out += (
            f". These are the first {len(shown)} of {len(headings)}; {rest} more not listed "
            f"(headings_only=true lists all {total})"
        )
    return out


# AGO-1085's closing line rides reads that work, so its cost is bounded (review of 6c93140): at most
# this many sub-headings, in at most this many characters, then a count and where the whole list is.
_HELD_APART_NAMES = 8
_HELD_APART_CHARS = 600


def _bounded_names(names: list[str]) -> str:
    """List *names* by repr, at most ``_HELD_APART_NAMES`` of them in ``_HELD_APART_CHARS``, then "+K more"."""
    shown: list[str] = []
    used = 0
    for name in names[:_HELD_APART_NAMES]:
        item = repr(name) if shown else repr(_opening(name, _HELD_APART_CHARS - 4))
        if shown and used + 2 + len(item) > _HELD_APART_CHARS:
            break
        shown.append(item)
        used += len(item) + (2 if len(shown) > 1 else 0)
    listing = ", ".join(shown)
    rest = len(names) - len(shown)
    return listing + (f" (+{rest} more; headings_only=true lists all)" if rest else "")


def _disk_text(abs_path: Path) -> str:
    """A note's text exactly as on disk (no newline translation), for a diff."""
    return abs_path.read_bytes().decode("utf-8", errors="replace")


def _opens_with(heading: str, query: str) -> bool:
    """True when whitespace-collapsed *heading* starts with *query* and the match ends on a word."""
    norm = " ".join(heading.split())
    if not norm.startswith(query):
        return False
    rest = norm[len(query) :]
    return rest == "" or not rest[0].isalnum() or not query[-1].isalnum()


class DocumentManager:
    """Manages document CRUD, attachments, path validation, and backlinks.

    All file I/O, FTS index mutations, and write-callback dispatch for
    individual documents flow through this class.

    Args:
        fts: The FTS index for upsert/delete operations.
        source_dir: Absolute path to the vault root directory.
        write_lock: Shared re-entrant lock serialising write operations.
        chunk_strategy: Strategy for splitting documents into chunks.
        read_only: When ``True``, write operations raise
            :exc:`~markdown_vault_mcp.exceptions.ReadOnlyError`.
        exclude_patterns: Glob patterns for paths to exclude.
        attachment_extensions: Allowlist of attachment file extensions.
        max_attachment_size_mb: Maximum attachment size in megabytes.
        max_note_read_bytes: Maximum bytes returned by full-document reads.
            ``0`` disables the limit (default ``262144``, i.e. 256 KB).
        on_write_callback: Fires after a successful write to enqueue a
            git commit.  Signature: ``(abs_path, content, operation)``.
        on_vector_update: Marks a parsed note for deferred embedding
            re-index.
        on_vector_dirty: Marks a path dirty by string (for delete/rename
            where a full :class:`ParsedNote` is unavailable).
    """

    def __init__(
        self,
        fts: FTSIndex,
        source_dir: Path,
        *,
        write_lock: threading.RLock,
        chunk_strategy: ChunkStrategy,
        read_only: bool = True,
        exclude_patterns: list[str] | None = None,
        attachment_extensions: list[str] | None = None,
        max_attachment_size_mb: float = 1.0,
        max_note_read_bytes: int = 262144,
        on_write_callback: Callable[[Path, str, str], None] | None = None,
        on_vector_update: Callable[[ParsedNote], None] | None = None,
        on_vector_dirty: Callable[[str], None] | None = None,
    ) -> None:
        self._fts = fts
        self._source_dir = source_dir
        self._write_lock = write_lock
        self._chunk_strategy = chunk_strategy
        self._read_only = read_only
        self._exclude_patterns = exclude_patterns
        self._attachment_extensions = attachment_extensions
        self._max_attachment_size_mb = max_attachment_size_mb
        self._max_note_read_bytes = max_note_read_bytes
        self._on_write_callback = on_write_callback or (lambda *_a: None)
        self._on_vector_update = on_vector_update or (lambda *_a: None)
        self._on_vector_dirty = on_vector_dirty or (lambda *_a: None)

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _check_writable(self) -> None:
        """Raise ReadOnlyError if the collection is configured as read-only.

        Raises:
            ReadOnlyError: If ``read_only=True``.
        """
        if self._read_only:
            raise ReadOnlyError(
                "Collection is read-only; write operations are not permitted."
            )

    def _effective_attachment_extensions(self) -> frozenset[str]:
        """Return the effective set of allowed attachment extensions.

        Returns:
            Frozenset of lower-case extension strings (without leading dot).
            The special value ``frozenset(["*"])`` means all non-.md files.
        """
        return effective_attachment_extensions(self._attachment_extensions)

    def _is_attachment(self, path: str) -> bool:
        """Return True if *path* is an allowed non-.md attachment.

        Args:
            path: Relative path to check.

        Returns:
            ``True`` when the extension is in the allowlist and is not ``.md``.
        """
        if path.endswith(".md"):
            return False
        suffix = Path(path).suffix.lstrip(".").lower()
        exts = self._effective_attachment_extensions()
        return "*" in exts or suffix in exts

    def _is_path_excluded(self, path: str) -> bool:
        """Check whether *path* matches any configured exclude pattern.

        Args:
            path: Relative POSIX path string.

        Returns:
            ``True`` if the path matches any pattern in
            ``self._exclude_patterns``.
        """
        return is_path_excluded(path, self._exclude_patterns)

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
        return validate_path(path, self._source_dir)

    def _validate_attachment_path(self, path: str) -> Path:
        """Resolve and validate a non-.md attachment path.

        Args:
            path: Relative attachment path.

        Returns:
            The resolved absolute path.

        Raises:
            ValueError: If the path escapes the source directory, ends with
                ``.md``, or has an extension not in the attachment allowlist.
        """
        if path.endswith(".md"):
            raise ValueError(
                f"Path ends with '.md' — use the note read/write methods "
                f"instead: {path}"
            )
        exts = self._effective_attachment_extensions()
        suffix = Path(path).suffix.lstrip(".").lower()
        if "*" not in exts and suffix not in exts:
            allowed_str = ", ".join(f".{e}" for e in sorted(exts))
            raise ValueError(
                f"Extension '.{suffix}' is not in the attachment allowlist. "
                f"Allowed: {allowed_str}. "
                "Set MARKDOWN_VAULT_MCP_ATTACHMENT_EXTENSIONS=* to allow "
                "all non-.md files."
            )
        abs_path = (self._source_dir / path).resolve()
        if not abs_path.is_relative_to(self._source_dir.resolve()):
            raise ValueError(f"Path traversal detected: {path}")
        return abs_path

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def read(self, path: str, *, section: str | None = None) -> NoteContent | None:
        """Read a document or a single section from disk.

        Args:
            path: Relative document path (e.g. ``"Journal/note.md"``).
            section: When provided, return the whole section whose heading
                matches *section* exactly — every chunk the indexer split it
                into, in order; a cut forced by the read cap is announced in
                the returned text (AGO-560). ``None`` returns the whole
                document.

        Returns:
            A :class:`~markdown_vault_mcp.types.NoteContent`, or ``None`` if
            the file does not exist (whole-document mode). When ``section`` is
            provided, the returned ``NoteContent.frontmatter`` is an empty dict
            ``{}`` because section reads do not synthesise per-section frontmatter.
            Call ``read(path)`` without ``section=`` to get the full document's
            frontmatter.

        Raises:
            ValueError: When *section* is provided and is empty / whitespace,
                or when the document does not contain a chunk with that
                heading. (Path-not-found also raises in section mode rather
                than returning ``None``, since "no document" implies "no
                section".)
        """
        if section is not None:
            if not section.strip():
                raise ValueError("section must be a non-empty heading or None. Next: omit section= to read the whole note.")
            return self._read_section(path, section.strip())

        abs_path = (self._source_dir / path).resolve()
        if not abs_path.is_relative_to(self._source_dir.resolve()):
            return None
        if not abs_path.is_file():
            return None

        # Enforce MAX_NOTE_READ_BYTES (.md whole-document reads only — section=
        # reads short-circuit with an early return above; non-.md paths fall
        # through to parse_note() and return None on UnicodeDecodeError, same
        # as historical behaviour, so the cap stays scoped to its env-var name).
        is_md = path.lower().endswith(".md")
        if is_md and self._max_note_read_bytes > 0:
            try:
                size_bytes = abs_path.stat().st_size
            except OSError:
                # File deleted/inaccessible between is_file() and stat() —
                # match the surrounding parse_note OSError handling at the
                # bottom of this method (return None, don't raise).
                return None
            if size_bytes > self._max_note_read_bytes:
                raise ValueError(
                    f"Document {path!r} is {size_bytes} bytes "
                    f"({size_bytes / 1024:.1f} KB), exceeds "
                    f"MARKDOWN_VAULT_MCP_MAX_NOTE_READ_BYTES "
                    f"({self._max_note_read_bytes} bytes / "
                    f"{self._max_note_read_bytes / 1024:.0f} KB). "
                    f"Use read({path!r}, section=...) for partial reads "
                    f"(read({path!r}, headings_only=True) lists its headings)."
                )

        try:
            note = parse_note(abs_path, self._source_dir, self._chunk_strategy)
        except (UnicodeDecodeError, OSError) as exc:
            logger.warning("read(%s): could not parse file — %s", path, exc)
            return None

        raw_content = abs_path.read_text(encoding="utf-8")
        etag = note.content_hash
        folder = str(Path(path).parent)
        if folder == ".":
            folder = ""

        return NoteContent(
            path=note.path,
            title=note.title,
            folder=folder,
            content=raw_content,
            frontmatter=note.frontmatter,
            modified_at=note.modified_at,
            etag=etag,
        )

    def _continuations(
        self, path: str, rest: list[dict[str, Any]], body_lines: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Of the same-heading chunks after the first, return the leading run that continues the section.

        A chunk that begins a new section sits on a heading line with the section's own title and level;
        a continuation (the chunker's split of one long section) sits on a body line. ``start_line`` is
        counted in the BODY — the text after the frontmatter, as the chunker saw it — so the file is read
        the same way (AGO-826: reading the raw file, frontmatter included, put the check on the wrong
        line, which in a file with frontmatter could land on the section's heading and drop the rest).

        Returns ``(kept, reason)``: ``reason`` says why the chunks not kept were left out, or is
        ``None`` when every chunk was kept.
        """
        try:
            if body_lines is None:
                body_lines = fm.loads((self._source_dir / path).read_text(encoding="utf-8")).content.splitlines()
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            logger.warning("read(%s, section=): could not re-read the file to place chunks — %s", path, exc)
            return [], "the file could not be re-read to tell them from a later section with the same title"
        out: list[dict[str, Any]] = []
        for c in rest:
            i = c.get("start_line")
            line = body_lines[i] if isinstance(i, int) and 0 <= i < len(body_lines) else None
            if line is None:
                return out, "the index places them past the end of the file (it may be behind the file)"
            # The chunker's own heading pattern (scanner._split_at_levels), so a body line that merely
            # looks like a deeper heading is not mistaken for the start of a same-titled section.
            m = re.match(r"^(#{1,6})\s+(.+)$", line.rstrip())
            if m and len(m.group(1)) == c.get("heading_level") and m.group(2).strip() == c.get("heading"):
                return out, "they begin a later section with the same title"
            out.append(c)
        return out, None

    def missing_path_hint(self, path: str) -> str:
        """Say where a document named by a path that is not in the index might be (AGO-189 defect 4)."""
        return missing_path_hint(self._fts, path)

    def _refuse_folder_or_extensionless(self, path: str) -> None:
        """Refuse a read of a folder or an extensionless path in its own terms (AGO-854 D-18).

        Both used to reach the attachment allowlist and be refused as ``Extension '.'``, with an
        operator's setting for a next act.
        """
        abs_path = (self._source_dir / path).resolve()
        inside = abs_path.is_relative_to(self._source_dir.resolve())
        if inside and abs_path.is_dir():
            folder = path.strip("/")
            raise ValueError(
                f"{path!r} is a folder (rule: read opens a note or an allowed file, not a folder). "
                f"Nothing was read. Next: list_documents(folder={folder!r}) lists what is in it."
            )
        if not Path(path).suffix and not (inside and abs_path.is_file()):
            raise ValueError(
                f"{path!r} has no extension (rule: read opens a note, whose path ends in .md, or an "
                f"allowed file). Nothing was read. Next: read {path.rstrip('/') + '.md'!r} if that is the "
                "note, or look the path up with list_documents."
            )

    def _body_lines(self, path: str) -> list[str] | None:
        """Return the body lines of the file at *path* (frontmatter split off, as the chunker reads it)."""
        from markdown_vault_mcp.note_section import (
            body_lines,  # note_section imports this module
        )

        try:
            text = (self._source_dir / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("read(%s, section=): could not read the file for its headings — %s", path, exc)
            return None
        return body_lines(text)

    def headings(self, path: str) -> dict[str, Any] | None:
        """Return every heading of the note at *path*, with its level, and no body (Plan 323 §4.1).

        Read from the file, not the index: the index holds the chunker's headings, which leave out a
        parent lost to a split, a sub-heading inside a short section and any heading of a short note.
        Every ATX heading at every level, in document order; frontmatter and fenced code are not read
        as headings. Each heading is given whole, as ``read(section=)`` accepts it.

        Returns:
            ``{"path", "headings": [{"heading", "level"}], "count", "etag"}``, or ``None`` when no file
            is at *path* (the caller raises read's own not-found).

        Raises:
            ValueError: If *path* escapes the collection or does not end in ``.md``.
        """
        from markdown_vault_mcp.note_section import body_lines, headings_of

        abs_path = self._validate_path(path)
        if not abs_path.is_file():
            return None
        raw = abs_path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Document {path!r} is not UTF-8 text (byte {exc.start}), so its headings cannot be read. "
                f"Nothing was read. Next: read({path!r}) to see what is there."
            ) from exc
        found = headings_of(body_lines(text))
        return {
            "path": path,
            "headings": [{"heading": h.text, "level": h.level} for h in found],
            "count": len(found),
            "etag": compute_etag(raw),
        }

    def _index_steps(self, path: str, heading: str) -> tuple[list[dict[str, Any]], list[str]]:
        """Resolve *heading* against the index as before Plan 323: exact, ATX-stripped, one opener.

        Returns ``(chunks, openers)``: the section's chunks (empty on a miss) and the indexed
        headings that open with the words (several means the words are ambiguous).
        """
        chunks = self._fts.get_section_chunks(path, heading)
        if not chunks:
            # A heading copied as written in the file ("## 7. Title", or with a closing "##") names the
            # same section as its stripped text; a stored heading never carries the markers (AGO-188).
            bare = _strip_atx_markers(heading)
            if bare and bare != heading:
                chunks = self._fts.get_section_chunks(path, bare)
        openers: list[str] = []
        if not chunks:
            # AGO-849: a long heading is named by its opening words (the miss listing shortens long
            # headings to them); exactly one heading opening with the words opens that section.
            query = " ".join(_strip_atx_markers(heading).split())
            if query:
                openers = [h for h in self._fts.list_section_headings(path, limit=None) if _opens_with(h, query)]
            if len(openers) == 1:
                chunks = self._fts.get_section_chunks(path, openers[0])
        return chunks, openers

    def _read_section(self, path: str, heading: str) -> NoteContent:
        """Return a NoteContent containing only the named section.

        Resolution (Plan 323 §4.2-4.3), each step only when the ones before found nothing:

        1. The index, as before: the heading exactly, then without its ATX markers, then the one
           indexed heading that opens with the words (AGO-849). A read that worked before opens the
           same section, unless step 2 corrects it.
        2. The number rule, when the query (a leading ``§`` stripped) is only a section number
           (``6``, ``6.``, ``§6.3``): the one heading in the FILE whose leading number is exactly
           that, as a whole token (``6`` names ``6. Parent``, never ``6.1``; ``2.20`` never
           ``2.203``). It overrides step 1 only when step 1 opened a heading with another number.
           Several such headings: refused, naming them.
        3. The index steps again on the query without its ``§``.
        4. The file's headings: exactly, then by opening words. This finds the headings the index
           never holds (a parent lost to a split, a sub-heading in a short section, any heading of a
           short note).

        A heading found in the file is served from the index when the index has its chunk at the
        same line, else from the file, to the next heading of its level or higher, under the read
        cap. An opening by words or by number is announced in the first line. A section served from
        the index whose sub-sections the index holds apart says so, naming them (AGO-1085). On a
        miss the error lists the file's headings, the list ``headings(path)`` returns.

        Raises:
            ValueError: If the document is not indexed or the heading is not found.
        """
        from markdown_vault_mcp import (
            note_section as ns,  # note_section imports this module
        )

        # The index and the file below are read by *path*, so check where it leads (AGO-1098).
        doc_row = self._fts.get_note(path) if is_inside_vault(self._source_dir / path, self._source_dir) else None
        if doc_row is None:
            # Say WHICH absence (AGO-189 defect 4): "not indexed or does not exist" read the same for a
            # wrong path as for a missing document, and so corroborated a false absence.
            abs_path = (self._source_dir / path).resolve()
            if abs_path.is_relative_to(self._source_dir.resolve()) and abs_path.is_file():
                raise ValueError(
                    f"Section '{heading}' cannot be read from {path}: the file exists but is not in "
                    "the index yet (the index may be behind the file). Read it without section= "
                    "for the whole document."
                )
            raise ValueError(
                f"Document not found: {path} — no document at this path, so no section "
                f"'{heading}'.{self.missing_path_hint(path)}"
            )
        lines = self._body_lines(path)
        heads = ns.headings_of(lines) if lines is not None else None

        # 1. The index, as before.
        chunks, openers = self._index_steps(path, heading)
        how = "opening words" if chunks and len(openers) == 1 else None
        opened = openers[0] if how else ""
        query = " ".join(_strip_atx_markers(heading).split())
        q = " ".join(ns.strip_section_sign(query).split())
        pick: ns.Heading | None = None
        numbered: list[ns.Heading] = []
        # 2. The number rule, over the file's headings.
        number = ns.number_query(q)
        # Step 1 stands when it opened a heading with this number (so "2.9" opens "2.9 ..." as before).
        if (
            number is not None
            and heads is not None
            and not (chunks and ns.section_number(chunks[0]["heading"]) == number)
        ):
            numbered = [h for h in heads if ns.section_number(h.text) == number]
            if numbered:
                chunks, openers = [], []
            if len(numbered) == 1:
                pick, how, opened = numbered[0], "number", numbered[0].text
                numbered = []
        # 3. The index again, on the query without its "§".
        if not chunks and pick is None and not numbered and not openers and q and q != query:
            chunks, openers = self._index_steps(path, q)
            how = "opening words" if chunks and len(openers) == 1 else None
            opened = openers[0] if how else ""
        # 4. The file's headings: the ones the index never holds.
        if not chunks and pick is None and not numbered and not openers and q and heads:
            exact = [h for h in heads if " ".join(h.text.split()) == q]
            by_words = [h for h in heads if _opens_with(h.text, q)]
            if exact:
                pick, how = exact[0], None  # the first occurrence, as the index serves it
            elif len(by_words) == 1:
                pick, how, opened = by_words[0], "opening words", by_words[0].text
            elif by_words:
                openers = [h.text for h in by_words]
        if pick is not None and lines is not None and heads is not None:
            indexed = self._fts.get_section_chunks(path, pick.text)
            if indexed and indexed[0].get("start_line") == pick.line:
                chunks = indexed
            else:
                return self._file_section(path, doc_row, lines, heads, pick, how)

        section_row = chunks[0] if chunks else None
        if section_row is not None and len(chunks) > 1:
            # Keep only the chunks that CONTINUE the first section: a chunk starting on a heading line
            # is a new section that repeats the title (first-occurrence semantics stay), a chunk starting
            # on a body line is the chunker's split of the same section (AGO-560).
            kept, left_out_reason = self._continuations(path, chunks[1:], lines)
            left_out = len(chunks) - 1 - len(kept)
            chunks = [chunks[0], *kept]
        else:
            left_out, left_out_reason = 0, None
        if section_row is None:
            self._raise_section_miss(path, heading, numbered, number, openers, heads)

        folder = str(Path(path).parent)
        if folder == ".":
            folder = ""

        # AGO-560 (2026-09-25): a section longer than the chunker's max_chunk_words is several chunks
        # sharing the heading; serve them ALL, in order — and if the read cap forces a cut, say so in
        # the text, the way the folds, the seam line and ground_read announce theirs.
        cap = self._max_note_read_bytes if self._max_note_read_bytes > 0 else None
        parts: list[str] = []
        used = 0
        if how:
            # Opened by its opening words (AGO-849) or its number (Plan 323): say which heading, whole,
            # so the match is not silent.
            parts.append(f"[section opened by its {how}: {opened!r}]")
        for k, ch in enumerate(chunks):
            piece = ch["content"]
            if cap is not None and k > 0 and used + len(piece.encode("utf-8")) + 2 > cap:
                rest = chunks[k:]
                rest_bytes = sum(len(c["content"].encode("utf-8")) for c in rest)
                parts.append(
                    f"[section {heading!r} continues: {len(rest)} more chunk(s), ~{rest_bytes} bytes not returned "
                    f"— MARKDOWN_VAULT_MCP_MAX_NOTE_READ_BYTES ({cap}) cut it here; read({path!r}) for the whole "
                    f"document]"
                )
                break
            parts.append(piece)
            used += len(piece.encode("utf-8")) + 2
        if left_out:
            # Never silent (AGO-826): a chunk under this title that is not served is counted and named.
            parts.append(
                f"[section {heading!r}: {left_out} more chunk(s) under this title not returned — "
                f"{left_out_reason}; read({path!r}) for the whole document]"
            )
        apart = self._sub_sections_held_apart(lines, heads, chunks)
        if apart:
            # Never silent (AGO-826, AGO-1085): an oversize parent with text before its first sub-heading
            # is indexed as that text alone, its sub-sections as sections of their own. Name them.
            parts.append(
                f"[section {section_row['heading']!r}: {len(apart)} sub-section(s) under it not returned "
                f"— the index holds them apart; read({path!r}, section=...) for each: "
                + _bounded_names(apart)
                + "]"
            )
        return NoteContent(
            path=path,
            title=doc_row["title"],
            folder=folder,
            content="\n\n".join(parts),
            frontmatter={},  # section reads do not synthesise frontmatter
            modified_at=doc_row["modified_at"],
            etag="",  # ETag is whole-file; not meaningful for a section
        )

    @staticmethod
    def _sub_sections_held_apart(
        lines: list[str] | None, heads: list[Any] | None, served: list[dict[str, Any]]
    ) -> list[str]:
        """Return the sub-headings of the served section whose heading lines are in none of its chunks."""
        from markdown_vault_mcp.note_section import section_end

        if lines is None or heads is None or not served:
            return []
        first = served[0]
        h = next(
            (o for o in heads if o.line == first.get("start_line") and o.level == first.get("heading_level")),
            None,
        )
        if h is None:  # the index is behind the file here: nothing to compare against
            return []
        end = section_end(heads, h, len(lines))
        # Returned by LINE, never by text: a sub-heading repeated in the returned text is not the one
        # left out (review of 6c93140). A continuation starts on its own first body line
        # (scanner._budget_split). The section's first chunk starts on its heading line, but its content
        # need not start on the next line: a first fragment cut for size drops the blank lines after the
        # heading (re-review of 629b480). So it is anchored on its content's first line.
        spans = []
        for i, c in enumerate(served):
            start = c.get("start_line")
            if not isinstance(start, int):
                return []
            content = c["content"].splitlines()
            at = start
            if i == 0:
                at = start + 1
                if content and content[0].strip():
                    while at < end and lines[at] != content[0] and not lines[at].strip():
                        at += 1
            spans.append((at, at + len(content)))
        return [
            o.text
            for o in heads
            if h.line < o.line < end and o.level > h.level and not any(a <= o.line < b for a, b in spans)
        ]

    def _file_section(
        self, path: str, doc_row: dict[str, Any], lines: list[str], heads: list[Any], h: Any, how: str | None
    ) -> NoteContent:
        """Serve the section *h* from the file: to the next heading of its level or higher, capped (Plan 323 §4.3)."""
        from markdown_vault_mcp.note_section import section_end

        end = section_end(heads, h, len(lines))
        body = lines[h.line + 1 : end]
        parts = [f"[section opened by its {how}: {h.text!r}]"] if how else []
        text = "\n".join(body)
        cap = self._max_note_read_bytes if self._max_note_read_bytes > 0 else None
        if cap is not None and len(text.encode("utf-8")) > cap:
            used, k = 0, 0
            while k < len(body) and used + len(body[k].encode("utf-8")) + 1 <= cap:
                used += len(body[k].encode("utf-8")) + 1
                k += 1
            cut = h.line + 1 + k
            rest_bytes = len("\n".join(body[k:]).encode("utf-8"))
            inner = [o for o in heads if h.line < o.line < end]
            # The sub-section the cut falls in (read from its heading), else the first one after the cut.
            running = [o for o in inner if o.line < cut and section_end(heads, o, len(lines)) > cut]
            after = [o for o in inner if o.line >= cut]
            resume = running[-1] if running else (after[0] if after else None)
            nxt = (
                f"read({path!r}, section={resume.text!r}) for the part from there"
                if resume is not None
                else f"read({path!r}) for the whole document"
            )
            parts.append("\n".join(body[:k]))
            parts.append(
                f"[section {h.text!r} continues: ~{rest_bytes} bytes not returned — "
                f"MARKDOWN_VAULT_MCP_MAX_NOTE_READ_BYTES ({cap}) cut it here; {nxt}]"
            )
        else:
            parts.append(text)
        folder = str(Path(path).parent)
        return NoteContent(
            path=path,
            title=doc_row["title"],
            folder="" if folder == "." else folder,
            content="\n\n".join(parts),
            frontmatter={},
            modified_at=doc_row["modified_at"],
            etag="",
        )

    def _raise_section_miss(
        self,
        path: str,
        heading: str,
        numbered: list[Any],
        number: str | None,
        openers: list[str],
        heads: list[Any] | None,
    ) -> NoReturn:
        """Refuse a section read, naming the rule, that nothing was read, and the one next act (AGO-854)."""
        asked = _opening(heading, _ECHO_CHARS)
        if asked != heading:
            asked += "…"
        # ALL the headings, counted (AGO-188), and the FILE's (Plan 323 §4.3): the list headings_only
        # returns, so every heading shown is one that opens.
        available = (
            [h.text for h in heads] if heads is not None else self._fts.list_section_headings(path, limit=None)
        )
        if numbered:
            raise ValueError(
                f"Section '{asked}' opens no single heading in {path}: {len(numbered)} headings carry "
                f"the number {number}{_SECTION_ONE_RULE}"
                + _heading_listing([h.text for h in numbered], in_doc=len(available))
            )
        if len(openers) > 1:
            # Several headings open with these words: name those and nothing else — under the same
            # budget, since a short opening ("2.") can be shared by most of a long map's headings.
            raise ValueError(
                f"Section '{asked}' opens no single heading in {path}: {len(openers)} headings open "
                f"with these words{_SECTION_ONE_RULE}" + _heading_listing(openers, in_doc=len(available))
            )
        if available:
            raise ValueError(
                f"Section '{asked}' is not in {path}{_SECTION_MISS_RULE}, all {len(available)} headings "
                "in this document (headings_only=true lists them without an error): "
                + _heading_listing(available)
            )
        raise ValueError(
            f"Section '{asked}' is not in {path} (document has no headings). Nothing was read. "
            "Next: read it without section= for the whole document."
        )

    def read_attachment(self, path: str) -> AttachmentContent:
        """Read the binary content of a non-.md attachment.

        Args:
            path: Relative attachment path (e.g. ``"assets/diagram.pdf"``).

        Returns:
            :class:`~markdown_vault_mcp.types.AttachmentContent` with
            base64-encoded content and MIME type.

        Raises:
            ValueError: If the path escapes the source directory, has an
                extension not in the allowlist, or the file does not exist.
            ValueError: If the file exceeds the configured size limit.
        """
        self._refuse_folder_or_extensionless(path)
        abs_path = self._validate_attachment_path(path)
        if not abs_path.is_file():
            raise ValueError(f"Attachment not found: {path}.{ATTACHMENT_NOT_FOUND_HINT}")

        stat = abs_path.stat()
        size_bytes = stat.st_size
        if self._max_attachment_size_mb > 0:
            limit_bytes = int(self._max_attachment_size_mb * 1024 * 1024)
            if size_bytes > limit_bytes:
                raise ValueError(
                    f"Attachment {path!r} is {size_bytes} bytes "
                    f"({size_bytes / 1024 / 1024:.1f} MB), exceeds "
                    f"MARKDOWN_VAULT_MCP_MAX_ATTACHMENT_SIZE_MB "
                    f"({self._max_attachment_size_mb} MB). "
                    f"Use create_download_link({path!r}) for HTTP transfer."
                )

        mime_type, _ = mimetypes.guess_type(path)
        raw = abs_path.read_bytes()
        content_base64 = base64.b64encode(raw).decode("ascii")
        etag = compute_etag(raw)
        return AttachmentContent(
            path=path,
            mime_type=mime_type,
            size_bytes=size_bytes,
            content_base64=content_base64,
            modified_at=stat.st_mtime,
            etag=etag,
        )

    def describe_attachment(self, path: str) -> AttachmentPointer:
        """Say what a non-text attachment is and where its text is, without its bytes.

        For the kinds in :data:`~markdown_vault_mcp.types.NOT_TEXT_ATTACHMENT_KINDS`
        (Agora AGO-1009, Plan 363 B').  The same guards as
        :meth:`read_attachment` (folder, extension, allowlist, missing file),
        but no size cap: no bytes are returned.  The text is looked for in the
        file's folder, and in its parent when the folder is ``originals``:

        1. a ``.md`` file with the same stem, compared without case;
        2. else the folder's ``README.md`` or ``00-index.md``, named in the note;
        3. else the note says none was found.

        Args:
            path: Relative attachment path (e.g. ``"papers/west-1991.pdf"``).

        Returns:
            An :class:`~markdown_vault_mcp.types.AttachmentPointer`.

        Raises:
            ValueError: As :meth:`read_attachment`, less the size cap.
        """
        self._refuse_folder_or_extensionless(path)
        abs_path = self._validate_attachment_path(path)
        if not abs_path.is_file():
            raise ValueError(
                f"Attachment not found: {path}.{ATTACHMENT_NOT_FOUND_HINT}"
            )
        stat = abs_path.stat()
        mime_type, _ = mimetypes.guess_type(path)
        kind = NOT_TEXT_ATTACHMENT_KINDS.get(
            Path(path).suffix.lstrip(".").lower(), "a binary file"
        )
        root = self._source_dir.resolve()
        folders = [abs_path.parent]
        if abs_path.parent.name == "originals" and abs_path.parent != root:
            folders.append(abs_path.parent.parent)
        text_version = self._same_stem_markdown(abs_path, folders, root)
        size = _human_size(stat.st_size)
        head = (
            f"This is {kind} ({size}). read does not return its bytes; "
            "a model cannot read them."
        )
        if text_version is not None:
            note = f"{head} Its text is at {text_version}. Next: read that path."
        else:
            listing = self._folder_listing(folders[-1], root)
            if listing is not None:
                note = (
                    f"{head} No markdown file with its name is beside it; "
                    f"{listing} lists this folder's texts. Next: read that."
                )
            else:
                note = (
                    f"{head} No text version was found beside it. Next: ask "
                    "whoever keeps this collection for a markdown version."
                )
        return AttachmentPointer(
            path=path,
            mime_type=mime_type,
            size_bytes=stat.st_size,
            note=note,
            text_version=text_version,
            modified_at=stat.st_mtime,
            etag=compute_file_hash(abs_path),
        )

    @staticmethod
    def _same_stem_markdown(
        abs_path: Path, folders: list[Path], root: Path
    ) -> str | None:
        """Return the vault path of a ``.md`` beside *abs_path* with its stem.

        The stem is compared without case; an exact match is preferred.
        """
        stem = abs_path.stem.lower()
        for folder in folders:
            try:
                found = sorted(
                    f
                    for f in folder.iterdir()
                    if f.suffix == ".md" and f.stem.lower() == stem and f.is_file()
                )
            except OSError:
                continue
            exact = [f for f in found if f.stem == abs_path.stem]
            for f in exact or found:
                resolved = f.resolve()
                if resolved.is_relative_to(root):
                    return resolved.relative_to(root).as_posix()
        return None

    @staticmethod
    def _folder_listing(folder: Path, root: Path) -> str | None:
        """Return the vault path of *folder*'s ``README.md`` or ``00-index.md``."""
        for name in ("README.md", "00-index.md"):
            f = folder / name
            if f.is_file() and f.resolve().is_relative_to(root):
                return f.resolve().relative_to(root).as_posix()
        return None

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
        self._validate_path(path)

        row = self._fts.get_note(path)
        if row is None:
            raise ValueError(f"Document not found: {path}.{self.missing_path_hint(path)}")

        title: str = row["title"]
        headings = self._fts.get_toc(path)

        toc: list[dict[str, Any]] = [{"heading": title, "level": 1}]
        toc.extend(
            h for h in headings if not (h["level"] == 1 and h["heading"] == title)
        )
        return toc

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def write(
        self,
        path: str,
        content: str,
        frontmatter: dict[str, Any] | None = None,
        if_match: str | None = None,
        *,
        allow_escapes: bool = True,
    ) -> WriteResult:
        """Create or overwrite a document.

        Creates intermediate directories as needed.  If *frontmatter* is
        provided, it is serialised as a YAML header at the top of the file.

        Args:
            path: Relative document path.
            content: Markdown body (excluding frontmatter).
            frontmatter: Optional frontmatter dict serialised as YAML header.
            if_match: Optional etag from a previous :meth:`read` call.
                When provided, the write is only performed if the current
                file hash matches this value, preventing overwrites of
                concurrent modifications. Supplying *if_match* for a file
                that does not yet exist raises
                :exc:`~markdown_vault_mcp.exceptions.ConcurrentModificationError`.
                Pass ``None`` (default) to skip the check.
            allow_escapes: When ``False``, refuse a write that adds
                backslash-escaped quotes outside code (AGO-853; see
                :func:`~markdown_vault_mcp.utils.write_guards.check_added_escapes`).

        Returns:
            :class:`~markdown_vault_mcp.types.WriteResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            ConcurrentModificationError: If *if_match* is provided and does
                not match the current file hash (or the file does not exist).
            ValueError: If *path* escapes the source directory, or the
                write adds stray escapes and *allow_escapes* is ``False``.
        """
        self._check_writable()
        with self._write_lock:
            abs_path = self._validate_path(path)
            if if_match is not None:
                if not abs_path.is_file():
                    raise ConcurrentModificationError(
                        path,
                        expected=if_match,
                        actual="(file does not exist)",
                    )
                current_hash = compute_file_hash(abs_path)
                if current_hash != if_match:
                    raise ConcurrentModificationError(
                        path, expected=if_match, actual=current_hash
                    )
            created = not abs_path.is_file()
            # The read-back's "before" is the bytes on disk (Plan 234).
            on_disk = None if created else _disk_text(abs_path)

            abs_path.parent.mkdir(parents=True, exist_ok=True)

            if frontmatter is not None:
                post = fm.Post(content, **frontmatter)
                file_content = fm.dumps(post)
            else:
                file_content = content

            if not allow_escapes:
                # An old file that is not UTF-8 is counted, never a crash.
                before = (
                    ""
                    if created
                    else abs_path.read_text(encoding="utf-8", errors="replace")
                )
                check_added_escapes(path, before, file_content)

            with tempfile.NamedTemporaryFile(
                dir=abs_path.parent,
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp.write(file_content)
                tmp_name = tmp.name
            if abs_path.is_file():
                shutil.copymode(abs_path, tmp_name)
            try:
                Path(tmp_name).replace(abs_path)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise

            note = parse_note(abs_path, self._source_dir, self._chunk_strategy)
            self._fts.upsert_note(note)
            self._fts.resolve_vault_wikilinks()
            self._on_vector_update(note)

            result = WriteResult(
                path=path,
                created=created,
                etag=note.content_hash,
                **readback(path, on_disk, file_content),
            )

        self._on_write_callback(abs_path, file_content, "write")
        return result

    def write_attachment(
        self,
        path: str,
        content: bytes,
        if_match: str | None = None,
        *,
        skip_size_cap: bool = False,
    ) -> WriteResult:
        """Create or overwrite a non-.md attachment.

        Args:
            path: Relative attachment path (e.g. ``"assets/diagram.pdf"``).
            content: Raw bytes to write.
            if_match: Optional etag from a previous :meth:`read_attachment`
                call. When provided, the write is only performed if the
                current file hash matches this value, preventing overwrites
                of concurrent modifications. Pass ``None`` (default) to skip
                the check.
            skip_size_cap: When ``False`` (default), enforces
                ``MARKDOWN_VAULT_MCP_MAX_ATTACHMENT_SIZE_MB`` to protect LLM
                context for base64 callers of the MCP ``write`` tool.  Pass
                ``True`` from the ``create_upload_link`` receiver path —
                bytes there flow over HTTP, never touch LLM context, and
                the route already validated against
                ``MARKDOWN_VAULT_MCP_UPLOAD_MAX_BYTES``.  Direct library
                callers should leave it ``False`` unless they have their
                own size gate.

        Returns:
            :class:`~markdown_vault_mcp.types.WriteResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            ConcurrentModificationError: If *if_match* is provided and does
                not match the current file hash.
            ValueError: If the path escapes the source directory, has an
                extension not in the allowlist, or the content exceeds the
                size limit (when *skip_size_cap* is ``False``).
        """
        self._check_writable()
        with self._write_lock:
            abs_path = self._validate_attachment_path(path)
            if if_match is not None:
                if not abs_path.is_file():
                    raise ConcurrentModificationError(
                        path,
                        expected=if_match,
                        actual="(file does not exist)",
                    )
                current_hash = compute_file_hash(abs_path)
                if current_hash != if_match:
                    raise ConcurrentModificationError(
                        path, expected=if_match, actual=current_hash
                    )
            if not skip_size_cap and self._max_attachment_size_mb > 0:
                limit_bytes = int(self._max_attachment_size_mb * 1024 * 1024)
                if len(content) > limit_bytes:
                    size_bytes = len(content)
                    raise ValueError(
                        f"Attachment {path!r} is {size_bytes} bytes "
                        f"({size_bytes / 1024 / 1024:.1f} MB), exceeds "
                        f"MARKDOWN_VAULT_MCP_MAX_ATTACHMENT_SIZE_MB "
                        f"({self._max_attachment_size_mb} MB). "
                        f"Use create_upload_link({path!r}) to push the "
                        f"bytes over HTTP without inflating LLM context."
                    )
            created = not abs_path.is_file()
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=abs_path.parent,
                mode="wb",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp.write(content)
                tmp_name = tmp.name
            if abs_path.is_file():
                shutil.copymode(abs_path, tmp_name)
            try:
                Path(tmp_name).replace(abs_path)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
            result = WriteResult(path=path, created=created, etag=compute_etag(content))

        self._on_write_callback(abs_path, "", "write")
        return result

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

        Supports three modes:

        - **Exact match** (``old_text`` only): verifies *old_text* exists
          exactly once in the full file content (including frontmatter),
          replaces it with *new_text*.
        - **Line-range** (``line_start``/``line_end`` only): replaces the
          specified line range with *new_text*.
        - **Scoped match** (both): searches for *old_text* only within the
          specified line range, allowing disambiguation of repeated text.

        When exact match fails, a normalized comparison is attempted
        (Unicode NFC, dash/quote normalization, whitespace collapsing).
        If a unique normalized match is found, it is used and
        ``match_type="normalized"`` is returned.

        Args:
            path: Relative document path.
            old_text: Text to replace. Required for exact-match and
                scoped-match modes.  Must appear exactly once (in the
                file or in the line range).
            new_text: Replacement text. When using line-range mode with an
                empty string (``""``), the selected lines are replaced with a
                single blank line. To delete lines entirely, pass the literal
                content of those lines as *old_text* (scoped-match mode) and
                supply an empty *new_text*, which removes that text span
                without inserting a blank line.
            if_match: Optional etag from a previous :meth:`read` call.
                When provided, the edit is only performed if the current
                file hash matches this value, preventing edits based on
                stale content. Pass ``None`` (default) to skip the check.
            line_start: First line to replace (1-based, inclusive).
                Must be provided together with *line_end*.
            line_end: Last line to replace (1-based, inclusive).
                Must be provided together with *line_start*.
            allow_escapes: When ``False``, refuse an edit that adds
                backslash-escaped quotes outside code to the file (AGO-853).

        Returns:
            :class:`~markdown_vault_mcp.types.EditResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            DocumentNotFoundError: If the file does not exist.
            ConcurrentModificationError: If *if_match* is provided and does
                not match the current file hash.
            EditConflictError: If *old_text* is not found or appears
                more than once.
            ValueError: If parameter combination is invalid, or line
                numbers are out of range.
        """
        self._check_writable()

        # --- Parameter validation ---
        if old_text is not None and not old_text:
            raise ValueError("old_text must not be empty")
        has_lines = line_start is not None or line_end is not None
        if old_text is None and not has_lines:
            raise ValueError("Must provide old_text, line_start/line_end, or both")
        if (line_start is None) != (line_end is None):
            raise ValueError("Must provide both line_start and line_end, not just one")
        if line_start is not None and line_end is not None:
            if line_start < 1:
                raise ValueError("line_start must be >= 1 (lines are 1-based)")
            if line_start > line_end:
                raise ValueError(
                    f"line_start ({line_start}) must be <= line_end ({line_end})"
                )

        with self._write_lock:
            abs_path = self._validate_path(path)
            if not abs_path.is_file():
                raise DocumentNotFoundError(f"Document not found: {path}.{self.missing_path_hint(path)}")

            if if_match is not None:
                current_hash = compute_file_hash(abs_path)
                if current_hash != if_match:
                    raise ConcurrentModificationError(
                        path, expected=if_match, actual=current_hash
                    )

            file_content = abs_path.read_text(encoding="utf-8")
            on_disk = _disk_text(abs_path)

            if has_lines:
                assert line_start is not None and line_end is not None
                new_content, match_type = self._edit_with_lines(
                    file_content,
                    old_text,
                    new_text,
                    line_start,
                    line_end,
                    path,
                )
            else:
                assert old_text is not None
                new_content, match_type = self._edit_with_text(
                    file_content, old_text, new_text, path
                )

            if not allow_escapes:
                check_added_escapes(path, file_content, new_content)

            with tempfile.NamedTemporaryFile(
                dir=abs_path.parent,
                mode="w",
                encoding="utf-8",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp.write(new_content)
                tmp_name = tmp.name
            shutil.copymode(abs_path, tmp_name)
            try:
                Path(tmp_name).replace(abs_path)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise

            note = parse_note(abs_path, self._source_dir, self._chunk_strategy)
            self._fts.upsert_note(note)
            self._fts.resolve_vault_wikilinks()
            self._on_vector_update(note)

        self._on_write_callback(abs_path, new_content, "edit")
        return EditResult(
            path=path,
            replacements=1,
            match_type=match_type,
            etag=note.content_hash,
            **readback(path, on_disk, new_content),
        )

    def _edit_with_lines(
        self,
        file_content: str,
        old_text: str | None,
        new_text: str,
        line_start: int,
        line_end: int,
        path: str,
    ) -> tuple[str, str]:
        """Handle line-range and scoped-match edit modes.

        Returns:
            Tuple of (new_file_content, match_type).
        """
        lines = file_content.split("\n")
        total_lines = len(lines) - 1 if lines and lines[-1] == "" else len(lines)
        if line_end > total_lines:
            raise ValueError(
                f"line_end ({line_end}) out of range (file has {total_lines} lines)"
            )

        start_idx = line_start - 1
        end_idx = line_end

        if old_text is not None:
            scope = "\n".join(lines[start_idx:end_idx])
            context_desc = f"lines {line_start}-{line_end} of {path}"
            try:
                new_scope, match_type = self._match_and_replace(
                    scope, old_text, new_text, path, context_desc=context_desc
                )
            except EditConflictError as exc:
                if exc.closest_match_line is not None:
                    exc.closest_match_line += start_idx  # the file's line, not the range's
                if exc.near_lines is not None:
                    exc.near_lines = [n + start_idx for n in exc.near_lines]
                raise
            lines[start_idx:end_idx] = new_scope.split("\n")
        else:
            match_type = "exact"
            replacement_lines = new_text.rstrip("\n").split("\n") if new_text else [""]
            lines[start_idx:end_idx] = replacement_lines

        return "\n".join(lines), match_type

    def _edit_with_text(
        self,
        file_content: str,
        old_text: str,
        new_text: str,
        path: str,
    ) -> tuple[str, str]:
        """Handle exact-match edit mode (with normalized fallback).

        Returns:
            Tuple of (new_file_content, match_type).
        """
        return self._match_and_replace(file_content, old_text, new_text, path)

    def _match_and_replace(
        self,
        content: str,
        old_text: str,
        new_text: str,
        path: str,
        context_desc: str | None = None,
    ) -> tuple[str, str]:
        """Try exact match, then normalized match, then raise with diagnostics.

        Args:
            content: The text to search within (full file or line-range scope).
            old_text: Text to find and replace.
            new_text: Replacement text.
            path: Vault-relative file path, used in error messages.
            context_desc: Optional human-readable context for error messages.

        Returns:
            Tuple of (new_content, match_type).
        """
        location = context_desc or path
        count = content.count(old_text)

        if count == 1:
            return content.replace(old_text, new_text, 1), "exact"

        if count > 1:
            raise EditConflictError(
                f"old_text appears {count} times in {location}; "
                f"must appear exactly once{_ANCHOR_RULE_MANY}"
            )

        # count == 0: try normalized matching.
        normalized_content = _normalize_text(content)
        normalized_old = _normalize_text(old_text)
        norm_count = normalized_content.count(normalized_old)

        if norm_count == 1:
            pos_map = _build_position_map(content, normalized_content)
            norm_start = normalized_content.index(normalized_old)
            norm_end = norm_start + len(normalized_old)
            orig_start = pos_map[norm_start]
            orig_end = pos_map[norm_end]
            new_content = content[:orig_start] + new_text + content[orig_end:]
            return new_content, "normalized"

        if norm_count > 1:
            raise EditConflictError(
                f"old_text appears {norm_count} times in {location} after "
                f"normalization; must appear exactly once{_ANCHOR_RULE_MANY}"
            )

        # norm_count == 0: raise with diagnostics.
        diag = _find_closest_match(old_text, content)
        hint = ""
        if '\\"' in old_text and '\\"' not in content:
            hint = (
                ' old_text has backslash-escaped quotes (\\") and the file has '
                "none; send it with plain quotes."
            )
        raise EditConflictError(
            f"old_text not found in {location}{_ANCHOR_RULE_NONE}{hint}", **diag
        )

    def delete(self, path: str, if_match: str | None = None) -> DeleteResult:
        """Delete a document or attachment.

        Removes the file from disk.  For ``.md`` documents, also removes all
        FTS and embedding index entries.  For attachments, only the file is
        deleted (no index update).

        Args:
            path: Relative document or attachment path.
            if_match: Optional etag from a previous :meth:`read` or
                :meth:`read_attachment` call. When provided, the deletion is
                only performed if the current file hash matches this value.
                Pass ``None`` (default) to skip the check.

        Returns:
            :class:`~markdown_vault_mcp.types.DeleteResult`.

        Raises:
            ReadOnlyError: If the collection is read-only.
            DocumentNotFoundError: If the file does not exist.
            ConcurrentModificationError: If *if_match* is provided and does
                not match the current file hash.
            ValueError: If the path escapes the source directory, or (for
                non-.md paths) has an extension not in the attachment
                allowlist.
        """
        self._check_writable()
        with self._write_lock:
            if path.endswith(".md"):
                abs_path = self._validate_path(path)
                if not abs_path.is_file():
                    raise DocumentNotFoundError(f"Document not found: {path}.{self.missing_path_hint(path)}")
                if if_match is not None:
                    current_hash = compute_file_hash(abs_path)
                    if current_hash != if_match:
                        raise ConcurrentModificationError(
                            path, expected=if_match, actual=current_hash
                        )
                abs_path.unlink()
                self._fts.delete_by_path(path)
                self._fts.resolve_vault_wikilinks()
                self._on_vector_dirty(path)
            else:
                abs_path = self._validate_attachment_path(path)
                if not abs_path.is_file():
                    raise DocumentNotFoundError(f"Attachment not found: {path}.{ATTACHMENT_NOT_FOUND_HINT}")
                if if_match is not None:
                    current_hash = compute_file_hash(abs_path)
                    if current_hash != if_match:
                        raise ConcurrentModificationError(
                            path, expected=if_match, actual=current_hash
                        )
                abs_path.unlink()

        self._on_write_callback(abs_path, "", "delete")
        return DeleteResult(path=path)

    def rename(
        self,
        old_path: str,
        new_path: str,
        if_match: str | None = None,
        *,
        update_links: bool = False,
    ) -> RenameResult:
        """Rename or move a document, an attachment or a folder.

        Renames the file on disk.  For ``.md`` documents, also updates FTS
        and embedding index entries.  For attachments, only the file is moved
        (no index update).  Creates intermediate directories for *new_path*
        as needed.

        When *old_path* is an existing folder, the whole folder moves with
        its tree kept (see :meth:`_rename_folder`); every ``.md`` document
        under it is re-indexed at its new path.

        When *update_links* is ``True`` and *old_path* is a ``.md`` document
        (or a folder, for each ``.md`` document under it), every document
        that links to it is also updated so its links point to the new path.

        Args:
            old_path: Current relative document or attachment path.
            new_path: Target relative document or attachment path.
            if_match: Optional etag from a previous :meth:`read` or
                :meth:`read_attachment` call for *old_path*. When provided,
                the rename is only performed if the current file hash matches
                this value. Pass ``None`` (default) to skip the check.
            update_links: When ``True``, find all documents that link to
                *old_path* and rewrite their link targets to point to
                *new_path*. Only applies to ``.md`` documents.

        Returns:
            :class:`~markdown_vault_mcp.types.RenameResult` with
            *updated_links* counting source documents successfully updated.

        Raises:
            ReadOnlyError: If the collection is read-only.
            DocumentNotFoundError: If *old_path* does not exist.
            DocumentExistsError: If *new_path* already exists.
            ConcurrentModificationError: If *if_match* is provided and does
                not match the current hash of *old_path*.
            ValueError: If either path escapes the source directory, (for
                non-.md paths) has an extension not in the attachment
                allowlist, or (for a folder) *new_path* is inside *old_path*.
        """
        self._check_writable()
        if self._is_folder(old_path):
            return self._rename_folder(
                old_path, new_path, if_match, update_links=update_links
            )
        updated_links = 0
        backlink_callbacks: list[tuple[Path, str]] = []

        with self._write_lock:
            if old_path.endswith(".md"):
                old_abs = self._validate_path(old_path)
                new_abs = self._validate_path(new_path)

                if not old_abs.is_file():
                    raise DocumentNotFoundError(f"Document not found: {old_path}.{self.missing_path_hint(old_path)}")
                if new_abs.is_file():
                    raise DocumentExistsError(f"Target already exists: {new_path}")
                if if_match is not None:
                    current_hash = compute_file_hash(old_abs)
                    if current_hash != if_match:
                        raise ConcurrentModificationError(
                            old_path,
                            expected=if_match,
                            actual=current_hash,
                        )

                backlinks = self._fts.get_backlinks(old_path) if update_links else []

                new_abs.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_abs), str(new_abs))

                self._fts.delete_by_path(old_path)

                note = parse_note(new_abs, self._source_dir, self._chunk_strategy)
                self._fts.upsert_note(note)

                self._on_vector_dirty(old_path)
                self._on_vector_dirty(note.path)

                callback_content = new_abs.read_text(encoding="utf-8")

                backlink_callbacks = self._update_backlinks(
                    {old_path: new_path}, {old_path: backlinks}
                )
                updated_links = len(backlink_callbacks)
                self._fts.resolve_vault_wikilinks()
            else:
                old_abs = self._validate_attachment_path(old_path)
                new_abs = self._validate_attachment_path(new_path)

                if not old_abs.is_file():
                    raise DocumentNotFoundError(f"Attachment not found: {old_path}.{ATTACHMENT_NOT_FOUND_HINT}")
                if new_abs.is_file():
                    raise DocumentExistsError(f"Target already exists: {new_path}")
                if if_match is not None:
                    current_hash = compute_file_hash(old_abs)
                    if current_hash != if_match:
                        raise ConcurrentModificationError(
                            old_path,
                            expected=if_match,
                            actual=current_hash,
                        )

                new_abs.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_abs), str(new_abs))

                callback_content = ""

        self._on_write_callback(new_abs, callback_content, "rename")
        for src_abs, src_content in backlink_callbacks:
            self._on_write_callback(src_abs, src_content, "edit")

        return RenameResult(
            old_path=old_path,
            new_path=new_path,
            updated_links=updated_links,
        )

    def _is_folder(self, path: str) -> bool:
        """Return True if *path* names an existing folder inside the vault.

        Args:
            path: Relative path to check.

        Raises:
            ValueError: If *path* is a folder outside the source directory.
        """
        abs_path = (self._source_dir / path).resolve()
        if not abs_path.is_dir():
            return False
        if not abs_path.is_relative_to(self._source_dir.resolve()):
            raise ValueError(f"Path traversal detected: {path}")
        return True

    def _rename_folder(
        self,
        old_path: str,
        new_path: str,
        if_match: str | None,
        *,
        update_links: bool,
    ) -> RenameResult:
        """Move a whole folder, keeping its tree (the folder case of rename).

        Modelled on the MCP reference filesystem server's ``move_file``,
        which moves files and directories alike.  The folder is moved in one
        filesystem move; each ``.md`` document under it is re-indexed at its
        new path, and with *update_links* every link to a moved document is
        rewritten.  One write callback fires for the folder, so the git
        strategy makes one commit for the move (the link rewrites are staged
        with it); the per-source ``edit`` callbacks then find nothing new.

        Args:
            old_path: Existing folder, relative to the vault.
            new_path: Target folder path; must not exist.
            if_match: Must be ``None``: an etag names one file, not a folder.
            update_links: Rewrite links to every moved ``.md`` document.

        Returns:
            :class:`~markdown_vault_mcp.types.RenameResult` with
            *updated_links* counting source documents rewritten.

        Raises:
            DocumentExistsError: If *new_path* already exists.
            ValueError: If *old_path* is the vault root, *new_path* escapes
                the vault or lies inside *old_path*, or *if_match* is given.
        """
        root = self._source_dir.resolve()
        old_abs = (self._source_dir / old_path).resolve()
        new_abs = (self._source_dir / new_path).resolve()
        if old_abs == root:
            raise ValueError("Cannot move the vault root")
        if not new_abs.is_relative_to(root):
            raise ValueError(f"Path traversal detected: {new_path}")
        if new_abs == old_abs or new_abs.is_relative_to(old_abs):
            raise ValueError(
                f"Cannot move folder {old_path} into its own subtree: {new_path}"
            )
        if if_match is not None:
            raise ValueError(
                "if_match applies to a single file; omit it when moving a folder"
            )

        old_rel = old_abs.relative_to(root).as_posix()
        new_rel = new_abs.relative_to(root).as_posix()

        with self._write_lock:
            if new_abs.exists():
                raise DocumentExistsError(f"Target already exists: {new_path}")

            moves: dict[str, str] = {}
            for file_abs in sorted(old_abs.rglob("*.md")):
                if not file_abs.is_file():
                    continue
                inner = file_abs.relative_to(old_abs).as_posix()
                moves[f"{old_rel}/{inner}"] = f"{new_rel}/{inner}"

            backlinks: dict[str, list[dict[str, Any]]] = {}
            if update_links:
                for old_md in moves:
                    backlinks[old_md] = self._fts.get_backlinks(old_md)

            new_abs.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_abs), str(new_abs))

            for old_md, new_md in moves.items():
                self._fts.delete_by_path(old_md)
                self._on_vector_dirty(old_md)
                if self._is_path_excluded(new_md):
                    continue
                if not is_inside_vault(self._source_dir / new_md, self._source_dir):
                    continue
                note = parse_note(
                    self._source_dir / new_md, self._source_dir, self._chunk_strategy
                )
                self._fts.upsert_note(note)
                self._on_vector_dirty(note.path)

            backlink_callbacks = self._update_backlinks(moves, backlinks)
            self._fts.resolve_vault_wikilinks()

        self._on_write_callback(new_abs, "", "rename")
        for src_abs, src_content in backlink_callbacks:
            self._on_write_callback(src_abs, src_content, "edit")

        return RenameResult(
            old_path=old_path,
            new_path=new_path,
            updated_links=len(backlink_callbacks),
        )

    def _update_backlinks(
        self,
        moves: dict[str, str],
        backlinks: dict[str, list[dict[str, Any]]],
    ) -> list[tuple[Path, str]]:
        """Rewrite source files that link to moved documents.

        Called by :meth:`rename` after the files have already been moved on
        disk and the FTS index updated.  Each source file is read, all of its
        links to moved documents are rewritten in a single pass, then written
        back.  A source that itself moved is read at its new location.

        This method must be called while ``_write_lock`` is held.  It does
        **not** fire write callbacks itself — callers must do so after
        releasing the lock, using the returned list of ``(abs_path, content)``
        pairs.

        Args:
            moves: Old vault-relative path → new path, for every document
                that moved.
            backlinks: For each old path in *moves*, the rows returned by
                :meth:`FTSIndex.get_backlinks` before the move.

        Returns:
            List of ``(abs_path, new_content)`` pairs for every source
            document that was successfully rewritten.
        """
        by_source: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for target_old, rows in backlinks.items():
            for row in rows:
                source = moves.get(row["source_path"], row["source_path"])
                by_source[source].append((target_old, row))

        pending_callbacks: list[tuple[Path, str]] = []
        for source_path, targeted_rows in by_source.items():
            try:
                source_abs = self._validate_path(source_path)
                if not source_abs.is_file():
                    logger.warning(
                        "_update_backlinks: skipping %s — file not found",
                        source_path,
                    )
                    continue
                original = content = source_abs.read_text(encoding="utf-8")
                for target_old, row in targeted_rows:
                    new_raw = _compute_new_raw_target(
                        row["link_type"],
                        row["raw_target"],
                        row["fragment"],
                        moves[target_old],
                        source_path=source_path,
                        old_path=target_old,
                    )
                    content = _apply_link_replacement(
                        content,
                        row["link_type"],
                        row["raw_target"],
                        new_raw,
                    )
                if content == original:
                    # Every link here still resolves as written (a relative
                    # link inside a moved folder): nothing to rewrite.
                    continue
                with tempfile.NamedTemporaryFile(
                    dir=source_abs.parent,
                    mode="w",
                    encoding="utf-8",
                    suffix=".tmp",
                    delete=False,
                ) as tmp:
                    tmp.write(content)
                    tmp_name = tmp.name
                shutil.copymode(source_abs, tmp_name)
                try:
                    Path(tmp_name).replace(source_abs)
                except Exception:
                    Path(tmp_name).unlink(missing_ok=True)
                    raise
                updated_note = parse_note(
                    source_abs, self._source_dir, self._chunk_strategy
                )
                self._fts.upsert_note(updated_note)
                self._on_vector_update(updated_note)
                pending_callbacks.append((source_abs, content))
            except (
                OSError,
                UnicodeDecodeError,
                ValueError,
                sqlite3.Error,
            ) as exc:
                logger.warning(
                    "_update_backlinks: failed to update %s: %s",
                    source_path,
                    exc,
                )
            except Exception as exc:
                logger.warning(
                    "_update_backlinks: unexpected error updating %s: %s",
                    source_path,
                    exc,
                    exc_info=True,
                )
        return pending_callbacks


def _human_size(n: int) -> str:
    """Return *n* bytes as a short size for a sentence ("2.9 MB", "340 KB")."""
    if n >= 1024 * 1024:
        return f"{n / 1024 / 1024:.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} bytes"
