"""Which of one author's notes name a source, since when, and in what words (Agora Plan 502).

``notes_naming`` is a daemon read: the Agora daemon calls it while a resident
opens a source, and shows her the oldest and the latest of her own notes that
name it.  The rules for what a name is are in :mod:`source_names`, those for
the passage around it in :mod:`note_passages`.  This module decides whose a
passage is and since when, and puts the answer together.

**Whose, and since when,** is decided for each passage and never for the file,
so that a paragraph by someone else in her file is not shown as hers, and what
someone else changes or adds in hers does not take it from her:

1. The file's commits are halved until the one is found where the passage's
   present text first stood.
2. The version before that is searched for a *former version* of the passage:
   one that names the source too, is in no other passage of the later version
   (by itself, or with something added), and either stands whole in this one
   or has at least half of its words.  The source's own number and title, and
   addresses, are left out of that count: two short entries about one paper share them, and
   are still two entries.  A shorter stub counts as well when the same author
   wrote it and half of its words are still there.
3. From there again, until there is no former version.  That commit's author
   wrote the passage, and its day is the day the note first named the source.

Where a passage is not hers, the items nested in it that name the source by
themselves are looked at one by one.

**What is quoted** is the passage as it stands, with every change someone else
made to it, and the answer says who changed it and when (``others``): the
newest day for each person.  A change of a link's target alone is no change,
and neither is one that was put back.  Words of someone else's that she took
into the passage herself are said too, with the day they were written.

**As of a moment.**  The daemon asks for the notes as they stood when the
turn began (``as_of``), so that what a resident wrote in this turn is not
shown to her as an older note.  Texts, dates and counts are all of the commit
the clone stood at then.

**A book kept in chapters.**  When the opened file is one of a book's and no
note of hers names it, the notes that name the book are given, and the answer
says so (``of``).

*Last changed* is the same halving for the present text of the section the
passage stands in, whoever changed it.
"""

from __future__ import annotations

import contextlib
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

from markdown_vault_mcp.note_passages import NamedPassage, cut_passage, named_passages
from markdown_vault_mcp.note_section import headings_of
from markdown_vault_mcp.source_names import (
    NameMatcher,
    SourceNames,
    book_names,
    file_name_forms,
    title_forms,
    title_of_document,
    words_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from markdown_vault_mcp.git import GitWriteStrategy

#: The folder the notes are in, and the shelf in it: the sources, which are not notes.
NOTES_DIR = "docs"
SHELF_DIR = "docs/reference"
#: The whole answer's time.  The daemon waits 3 s, so a partial answer still arrives.
TIME_LIMIT_S = 2.5
_KINDS = ("arxiv", "doi", "gutenberg", "address", "title", "path")
_INDEX_NAMES = frozenset({"00-index.md", "index.md", "readme.md"})
#: A book's files are numbered (``chapter-06-…``, ``05-harey.md``, ``appendix-a-…``); a folder of separate papers isn't.
_BOOK_PART = re.compile(
    r"^(?:(?:(?:chapter|part|front|back|appendix|supplement)-)?\d{1,2}[a-z]?[-.]|appendix-[a-z][-.]"
    r"|(?:preface|introduction|summary|conclusion|epilogue)\.)",
    re.IGNORECASE,
)


class OutOfTime(Exception):
    """The time limit is past: what is not dated by now stays undated."""


class Undated(Exception):
    """The note's line of versions breaks off before the text was new: whose it was is not known."""


@dataclass(frozen=True)
class NoteCommit:
    """One commit of a note: who, when (author time), and the note's blob from it on.

    ``by_claude``: the commit names Claude as an author, whoever's address it has.
    """

    sha: str
    author_email: str
    at: int
    blob: str
    by_claude: bool = False


class NoteHistory:
    """A note's commits, newest first, and its text at each."""

    def __init__(
        self,
        commits: Sequence[NoteCommit],
        read: Callable[[NoteCommit], str | None],
        deadline: float = float("inf"),
        now: Callable[[], float] = time.monotonic,
        cut: bool = False,
    ) -> None:
        """Hold *commits*; *read* returns the text at one, or ``None``.  *cut*: there were versions before the last of them."""
        self.commits = commits
        self._cut = cut
        self._read = read
        self._deadline = deadline
        self._now = now
        self._kept: dict[int, str | None] = {}
        self._passages: dict[int, list[NamedPassage]] = {}

    def in_time(self) -> None:
        """Raise when the time is up."""
        if self._now() > self._deadline:
            raise OutOfTime

    def text(self, i: int) -> str | None:
        """Return the note's text at commit *i*, or ``None`` when it was not there."""
        self.in_time()
        if i not in self._kept:
            if (
                len(self._kept) >= 4
            ):  # a ledger is megabytes, and the steps go back in time
                self._kept.pop(next(iter(self._kept)))
            self._kept[i] = self._read(self.commits[i])
        return self._kept[i]

    def passages(self, i: int, matcher: NameMatcher) -> list[NamedPassage]:
        """Return the passages of the note at commit *i* that name the source, and those inside them (one *matcher* for each history)."""
        if i not in self._passages:
            self._passages[i] = _with_inner(named_passages(self.text(i) or "", matcher))
        return self._passages[i]

    def by(self, i: int, author_email: str) -> bool:
        """Return whether commit *i* is *author_email*'s."""
        return self.commits[i].author_email.lower() == author_email.lower()

    def holds(self, i: int, lines: str) -> bool:
        """Return whether *lines* stand in the note at commit *i*, unchanged and together."""
        text = self.text(i)
        return text is not None and f"\n{lines}\n" in f"\n{text}\n"

    def first_with(self, lines: str, newest: int) -> int:
        """Return the oldest commit, by halving, from which *lines* stand there up to *newest*.

        Raises:
            Undated: If they stood there already where the history breaks off.
        """
        has, has_not = newest, len(self.commits)
        while has_not - has > 1:
            mid = (has + has_not) // 2
            if self.holds(mid, lines):
                has = mid
            else:
                has_not = mid
        if self._cut and has == len(self.commits) - 1:
            raise Undated
        return has


@dataclass(frozen=True)
class Version:
    """One text a passage had: the passage as it stood there, its lines, and the commit they are from."""

    passage: NamedPassage
    lines: str
    since: int


@dataclass(frozen=True)
class HerPassage:
    """A passage she began: since when it names the source, and the commit she last changed it in.

    ``changed``: the commits in which someone else changed it.  ``took``:
    those in which someone else wrote words that she took into it.
    """

    named_since: int
    last: int
    changed: frozenset[int]
    took: frozenset[int]


#: The most lines asked for whose they were before she took them into a passage.
_OLDER_LINES = 30
#: How many earlier forms of such a line are followed.
_OLDER_STEPS = 6
_LINK_TARGET = re.compile(r"\]\([^()\s]*\)")
_ADDRESS = re.compile(r"https?://\S+")
_BOX = re.compile(
    r"^([ \t>]*(?:[-*+]|\d{1,9}[.)])[ \t]+)\[[ xX]\](?=[ \t])", re.MULTILINE
)


def _with_inner(passages: Iterable[NamedPassage]) -> list[NamedPassage]:
    return [q for p in passages for q in (p, *_with_inner(p.inner))]


def _lines(content: str, first: int, last: int) -> str:
    return "\n".join(content.split("\n")[first : last + 1])


def _telling(text: str, matcher: NameMatcher) -> Counter[str]:
    """Return how often each word stands in *text* that can tell two passages about one source apart.

    Not the source's own number and title, nor an address: any two links to
    one page share that.  Nor the box of an item, ticked or not.
    """
    plain = _ADDRESS.sub(" ", _LINK_TARGET.sub("]", _BOX.sub(r"\1", text)))
    return Counter(w for w in words_of(plain) if w not in matcher.own_words)


class _Words:
    """A text's lines and words, to say whether another text stands in it."""

    def __init__(self, lines: str, matcher: NameMatcher) -> None:
        self.lines = lines
        self._all = words_of(_BOX.sub(r"\1", lines))
        self.telling = _telling(lines, matcher)

    def hold(self, was: _Words, bare: bool = False) -> bool:
        """Return whether *was* stands whole in this text: its lines, or its words in a row.

        Words that only name the source (a title and its link, not yet ticked
        off) count as such when *bare*: any passage about it may have them, so
        it takes one that is known to have a former version.
        """
        return f"\n{was.lines}\n" in f"\n{self.lines}\n" or (
            (was.telling.total() > 0 or (bare and bool(was._all)))
            and f" {' '.join(was._all)} " in f" {' '.join(self._all)} "
        )


def _former(
    history: NoteHistory, later: Version, matcher: NameMatcher
) -> Version | None:
    """Return the passage's version before *later*, or ``None`` when that is the first."""
    i = later.since
    earlier = [
        p
        for p in history.passages(i + 1, matcher)
        if (p.place == "header") == (later.passage.place == "header")
    ]
    if not earlier:
        return None
    before, after = history.text(i + 1) or "", history.text(i) or ""
    now = _Words(later.lines, matcher)
    old, new = before.split("\n"), after.split("\n")
    stood = {
        "\n".join(old[q.first : q.last + 1]) for q in history.passages(i + 1, matcher)
    }
    others = []
    for q in history.passages(i, matcher):
        history.in_time()
        if (lines := "\n".join(new[q.first : q.last + 1])) != later.lines:
            others.append(_Words(lines, matcher))
    kept: list[tuple[int, bool, NamedPassage, str]] = []
    stubs: list[tuple[int, NamedPassage, str]] = []
    for p in earlier:
        history.in_time()
        was = _Words(_lines(before, p.first, p.last), matcher)
        holds = now.hold(was, bare=True)
        # Another passage has it: itself, or one it grew into (never one that stood there already), the smallest that does.
        if any(
            o.lines == was.lines
            or (
                o.lines not in stood
                and (not holds or len(o.lines) < len(now.lines))
                and o.hold(was, bare=holds)
            )
            for o in others
        ):
            continue
        shared = (now.telling & was.telling).total()
        if (
            holds
            or (shared > 0 and 2 * shared >= now.telling.total())
            or now.telling.total() + was.telling.total() == 0
        ):
            kept.append((shared, holds, p, was.lines))
        elif 2 * shared >= was.telling.total():
            stubs.append((shared, p, was.lines))
    if kept:
        _, _, p, lines = max(kept, key=lambda k: k[:2])
        return Version(p, lines, history.first_with(lines, i + 1))
    for _shared, p, lines in sorted(stubs, key=lambda k: -k[0]):
        since = history.first_with(lines, i + 1)
        if history.by(since, history.commits[i].author_email):
            return Version(p, lines, since)
    return None


def versions_of(
    history: NoteHistory, content: str, passage: NamedPassage, matcher: NameMatcher
) -> list[Version]:
    """Return the texts *passage* of the note's present *content* has had, newest first; none when it is not committed yet."""
    lines = _lines(content, passage.first, passage.last)
    if not history.commits or not history.holds(0, lines):
        return []
    out = [Version(passage, lines, history.first_with(lines, 0))]
    while out[-1].since + 1 < len(history.commits):
        former = _former(history, out[-1], matcher)
        if former is None:
            break
        out.append(former)
    return out


def _said(passage: NamedPassage) -> str:
    """Return a passage as it is quoted, without its links' targets and however its lines are broken."""
    return " ".join(_LINK_TARGET.sub("]", passage.text).split())


def _began_by_others(
    history: NoteHistory, line: str, i: int, matcher: NameMatcher, author_email: str
) -> int | None:
    """Return the commit in which someone else wrote *line*, as it stands at commit *i* or as it was before she corrected or broke it."""

    for _ in range(_OLDER_STEPS):
        i = history.first_with(line, i)
        if not history.by(i, author_email):
            return i
        before = history.text(i + 1) if i + 1 < len(history.commits) else None
        if before is None:
            return None
        now = set((history.text(i) or "").split("\n"))
        words = _telling(line, matcher)
        best: tuple[int, str] | None = None
        for was in dict.fromkeys(before.split("\n")):
            if was in now:
                continue
            earlier = _telling(was, matcher)
            shared = (words & earlier).total()
            alike = shared >= 3 and 2 * shared >= min(words.total(), earlier.total())
            if (alike or was.strip() == line.strip()) and (
                best is None or shared > best[0]
            ):
                best = (shared, was)
        if best is None:
            return None
        line, i = best[1], i + 1
    return None


def _took_others(
    history: NoteHistory,
    version: Version,
    former: Version | None,
    matcher: NameMatcher,
    author_email: str,
) -> set[int]:
    """Return the commits in which someone else wrote a line that *version* took in and the *former* one had not."""
    i = version.since
    before = history.text(i + 1) if i + 1 < len(history.commits) else None
    if before is None:
        return set()
    was: dict[str, list[str]] = {}
    for line in before.split("\n"):
        was.setdefault(line.strip(), []).append(line)
    now = Counter(line.strip() for line in (history.text(i) or "").split("\n"))
    had = {line.strip() for line in former.lines.split("\n")} if former else set()
    text, place = version.passage.text, version.passage.place
    # As it stood elsewhere, in another indentation or not; of a header, only its title is quoted.
    old = [
        was[line][0]
        for line in dict.fromkeys(ln.strip() for ln in version.lines.split("\n"))
        if line in was
        and line not in had
        and len(was[line]) >= now[line]
        and words_of(line)
        and (place == "passage" or (text and text in line))
    ]
    # Or in other words, and gone from where it stood.
    gone = [line for line in was if line not in now and line not in had]
    if place == "passage" and len(gone) <= 2000:
        words = Counter(words_of(version.lines))
        for line in gone:
            theirs = _telling(line, matcher)
            shared = (theirs & words).total()
            if shared >= 3 and 2 * shared >= theirs.total():
                old.append(was[line][0])
    began = (
        _began_by_others(history, line, i + 1, matcher, author_email)
        for line in old[:_OLDER_LINES]
    )
    return {k for k in began if k is not None}


def her_passage(
    history: NoteHistory,
    versions: list[Version],
    matcher: NameMatcher,
    author_email: str,
) -> HerPassage | None:
    """Return whose words the passage holds, or ``None`` when *author_email* did not begin it."""
    if not versions or not history.by(versions[-1].since, author_email):
        return None
    texts = [_said(v.passage) for v in versions]
    said: set[str] = set()
    hers: list[bool] = []
    for v, text in zip(reversed(versions), reversed(texts), strict=True):
        if history.by(v.since, author_email):
            said.add(text)
        hers.append(text in said)
    hers.reverse()
    # What she put back as it was is hers whole: from the first time she said it.
    first = max(j for j, t in enumerate(texts) if t == texts[0]) if hers[0] else 0
    took: set[int] = set()
    for v, former in zip_longest(versions[first:], versions[first + 1 :]):
        if history.by(v.since, author_email):
            took |= _took_others(history, v, former, matcher, author_email)
    return HerPassage(
        versions[-1].since,
        next(v.since for v in versions if history.by(v.since, author_email)),
        frozenset(
            v.since
            for v, h in zip(versions[first:], hers[first:], strict=True)
            if not h
        ),
        frozenset(took),
    )


def section_lines(content: str, passage: NamedPassage) -> str:
    """Return the section *passage* stands in: from its heading to the next (for the header, from the top)."""
    lines = content.split("\n")
    body = (
        next((k + 1 for k in range(1, len(lines)) if lines[k].strip() == "---"), 0)
        if lines[0].strip() == "---"
        else 0
    )
    headings = [h.line for h in headings_of(lines) if h.line >= body]
    first = max((h for h in headings if h <= passage.first), default=0)
    if passage.place == "header":
        first = 0
    end = min((h for h in headings if h > passage.last), default=len(lines))
    while end > first + 1 and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[first:end])


def _iso(at: int) -> str:
    return datetime.fromtimestamp(at, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _others(history: NoteHistory, hers: HerPassage) -> list[dict[str, Any]]:
    """Return who else has words in a passage: each person once for each way, on the newest day, in the order of the days."""
    newest: dict[tuple[str, bool, str], int] = {}
    for what, commits in (("changed", hers.changed), ("wrote", hers.took)):
        for i in commits:
            c = history.commits[i]
            who = (c.author_email.lower(), c.by_claude, what)
            newest[who] = max(newest.get(who, c.at), c.at)
    return [
        {"author_email": email, "by_claude": by_claude, "what": what, "at": _iso(at)}
        for (email, by_claude, what), at in sorted(
            newest.items(), key=lambda kv: (kv[1], kv[0])
        )
    ]


def note_naming(
    path: str,
    content: str,
    history: NoteHistory,
    matcher: NameMatcher,
    author_email: str,
    quote_chars: int,
) -> tuple[dict[str, Any] | None, set[str], bool]:
    """Answer for one note.

    Returns:
        The note as the wire has it, or ``None`` when no passage of
        *author_email*'s names the source; what those passages matched on;
        and whether every passage could be dated.
    """
    own: list[tuple[NamedPassage, HerPassage]] = []
    whole = True
    todo = named_passages(content, matcher)
    while todo:
        p = todo.pop(0)
        try:
            versions = versions_of(history, content, p, matcher)
            hers = her_passage(history, versions, matcher, author_email)
        except Undated:
            whole = False
            continue
        whole = whole and bool(versions)
        if hers is not None:
            own.append((p, hers))
        else:  # hers may be an item nested in it
            todo[:0] = p.inner
    if not own:
        return None, set(), whole
    # The one she changed last; a passage before a header or a heading, if they changed together.
    shown, hers = min(own, key=lambda d: (d[1].last, d[0].place != "passage"))
    named_on = _iso(min(history.commits[d.named_since].at for _, d in own))
    changed = _iso(
        history.commits[history.first_with(section_lines(content, shown), 0)].at
    )
    text, chars = cut_passage(shown.text, shown.at, quote_chars)
    note = {
        "path": path,
        "place": shown.place,
        "text": text,
        "chars": chars,
        "places": len(own),
        "named_on": named_on,
        "changed_on": changed if changed[:10] > named_on[:10] else None,
        "others": _others(history, hers),
    }
    return note, {k for p, _ in own for k in p.matched}, whole


def _frontmatter_book(content: str) -> str | None:
    """Return the ``book:`` of a file's frontmatter: the title of the book it is a part of."""
    m = re.match(r"---[ \t]*\r?\n(.*?)\r?\n---", content, re.DOTALL)
    book = re.search(r"^book:[ \t]*(\S.*)$", m.group(1), re.MULTILINE) if m else None
    return book.group(1).strip().strip("\"'") if book else None


def shelf_names(root: Path, open_path: str) -> tuple[SourceNames, SourceNames | None]:
    """Return the names of the shelf file at *open_path*, whether or not it is there, and those of the book it is a part of.

    Its own name counts if no other shelf file has it, and its folder's if
    the folder holds this one text.  A folder is a book's when it holds
    several and all are numbered; its names are the folder's path and name,
    and the book's title.
    """
    rel = open_path.strip().lstrip("./").removeprefix(f"{NOTES_DIR}/")
    prefix = SHELF_DIR.removeprefix(f"{NOTES_DIR}/") + "/"
    if not rel.startswith(prefix) or ".." in rel.split("/"):
        return SourceNames(), None
    shelf = root / SHELF_DIR
    file = root / NOTES_DIR / rel
    content = ""
    # A link that leads off the shelf is not one of its files.
    if file.resolve().is_relative_to(shelf.resolve()):
        with contextlib.suppress(OSError, UnicodeDecodeError):
            content = file.read_text(encoding="utf-8")
    title = title_of_document(content)
    texts = [p for p in shelf.rglob("*.md") if p.name.lower() not in _INDEX_NAMES]
    names: list[str] = []
    if sum(p.name.lower() == file.name.lower() and p != file for p in texts) == 0:
        names += file_name_forms(file.name)
    folder = file.parent
    book: SourceNames | None = None
    if folder != shelf:
        if [p for p in texts if folder in p.parents] in ([], [file]):
            names += file_name_forms(folder.name)
        parts = [p.name for p in texts if p.parent == folder]
        if len(parts) > 1 and all(map(_BOOK_PART.match, parts)):
            book = book_names(rel.rpartition("/")[0], _frontmatter_book(content))
    return (
        SourceNames(
            titles=tuple(title_forms(title)) if title else (),
            paths=(rel.removesuffix(".md"),),
            file_names=tuple(names),
        ),
        book,
    )


def _notes_of(
    git: GitWriteStrategy,
    root: Path,
    at: str,
    names: SourceNames,
    author_email: str,
    quote_chars: int,
    deadline: float,
) -> tuple[list[dict[str, Any]], set[str], bool]:
    """Return the author's notes that name one source at the commit *at*, what they matched on, and whether some could not be dated."""
    matcher = NameMatcher(names)
    notes: list[dict[str, Any]] = []
    matched: set[str] = set()
    partial = False
    try:
        with git.note_texts(root, deadline) as read:
            found: dict[str, tuple[str, str]] = {}
            for path in git.notes_with(
                root,
                matcher.grep_terms(),
                matcher.may_name,
                NOTES_DIR,
                SHELF_DIR,
                at,
                deadline,
            ):
                note = read(f"{at}:{path}")
                try:
                    if note and named_passages(note[1], matcher):
                        found[path] = note
                except RecursionError:  # items nested a thousand deep
                    partial = True
            if not found:
                return notes, matched, partial
            blobs = {path: blob for path, (blob, _) in found.items()}
            histories = git.note_commits(root, blobs, at, deadline)

            def text_of(commit: NoteCommit) -> str | None:
                body = read(commit.blob)
                return body[1] if body else None

            for path, (_, content) in found.items():
                commits, cut = histories[path]
                if not any(
                    c.author_email.lower() == author_email.lower() for c in commits
                ):
                    partial = partial or cut
                    continue
                history = NoteHistory(commits, text_of, deadline, cut=cut)
                try:
                    said, kinds, whole = note_naming(
                        path, content, history, matcher, author_email, quote_chars
                    )
                except RecursionError:
                    partial = True
                    continue
                partial = partial or not whole
                if said is not None:
                    notes.append(said)
                    matched |= kinds
    except (OutOfTime, TimeoutError):
        partial = True
    return notes, matched, partial


def answer(
    git: GitWriteStrategy | None,
    repo_path: Path,
    open_path: str | None,
    names: SourceNames,
    author_email: str,
    quote_chars: int,
    deadline: float,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Return ``notes_naming``'s answer (see the tool's description for the shape)."""
    none: dict[str, Any] = {
        "of": "source",
        "count": 0,
        "partial": False,
        "matched": [],
        "oldest": None,
        "latest": None,
        "git": "ok",
    }
    try:
        root = git.note_root(repo_path, deadline) if git is not None else None
    except TimeoutError:
        return {**none, "partial": True}
    if git is None or root is None:
        return {**none, "git": "no_git"}
    book: SourceNames | None = None
    if open_path is not None:
        names, book = shelf_names(root, open_path)
    try:
        at = git.head_at(root, as_of, deadline)
    except TimeoutError:
        return {**none, "partial": True}
    if not at:  # there was nothing yet
        return none
    of = "source"
    ask = (git, root, at)
    notes, matched, partial = _notes_of(
        *ask, names, author_email, quote_chars, deadline
    )
    # Only when it is sure that none names the chapter.
    if book is not None and not notes and not partial:
        of = "book"
        notes, matched, partial = _notes_of(
            *ask, book, author_email, quote_chars, deadline
        )
    notes.sort(key=lambda note: (note["named_on"], note["path"]))
    return {
        "of": of,
        "count": len(notes),
        "partial": partial,
        "matched": [k for k in _KINDS if k in matched],
        "oldest": notes[0] if notes else None,
        "latest": notes[-1] if len(notes) > 1 else None,
        "git": "ok",
    }
