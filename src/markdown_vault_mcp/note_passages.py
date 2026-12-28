"""The passage of a note a source's name stands in, and its quotation (Agora Plan 502).

A passage is a paragraph, a table row, or a list item with the items nested
in it.  Beside them stand the note's header (its frontmatter and the headings
before the first paragraph) and each heading further down.  A quotation is
the passage whole, or cut at a bound with the name inside the cut.

The rules are Agora's ``src/web/note-passages.ts``, held to the same cases
(``tests/fixtures/source-in-notes-cases.json``).
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from markdown_vault_mcp.source_names import without_closing

if TYPE_CHECKING:
    from collections.abc import Sequence

    from markdown_vault_mcp.source_names import NameMatcher

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")
_ITEM = re.compile(r"^\s*(?:[-*+]|(\d{1,9})[.)])(?:\s|$)")
_ROW = re.compile(r"^\s*\|")
_RULE_ROW = re.compile(r"^[\s|:-]+$")
_QUOTED = re.compile(r"^ {0,3}>")
_QUOTE_MARKS = re.compile(r"^(?: {0,3}> ?)+")
_FM_FENCE = re.compile(r"^---\s*$")
_FM_TITLE = re.compile(r"^title:\s*(\S.*)$")
_IN_QUOTES = re.compile(r"^([\"'])(.*)\1$")


@dataclass
class Block:
    """A block of a note: its kind, and its lines (0-based, both inclusive)."""

    place: str  # "header" | "heading" | "passage"
    first: int
    last: int
    nested: list[Block] = field(default_factory=list)


@dataclass(frozen=True)
class NamedPassage:
    """A passage that names the source.

    ``text`` is what is quoted: the passage without its first line's
    indentation, a heading's words, or for the header the note's title.
    ``at`` is where the name stands in it (``None`` for the last two).
    ``inner``: the items nested in it that name the source by themselves.
    """

    place: str
    first: int
    last: int
    text: str
    at: tuple[int, int] | None
    matched: tuple[str, ...]
    inner: tuple[NamedPassage, ...] = ()


def _bare(line: str) -> str:
    if ">" in line:  # most lines have none
        line = _QUOTE_MARKS.sub("", line)
    return line.replace("\t", "    ")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def blocks_of(lines: Sequence[str]) -> list[Block]:
    """Return the blocks of a note, in order."""
    n = len(lines)
    bare = [_bare(line) for line in lines]
    blank = [not b.strip() for b in bare]
    quoted = [">" in line and bool(_QUOTED.match(line)) for line in lines]

    def opens_fence(i: int) -> bool:
        return bool(_FENCE.match(bare[i].lstrip()))

    def fence_end(i: int) -> int:
        m = _FENCE.match(bare[i].lstrip())
        assert m is not None
        run = m.group(1)
        for j in range(i + 1, n):
            t = bare[j].strip()
            if t.startswith(run) and not t.strip(run[0]):
                return j
        return n - 1

    def item(i: int) -> Block:
        indent = _indent(bare[i])
        block = Block("passage", i, i)
        gap = False
        j = i + 1
        while j < n:
            if blank[j]:
                gap = True
                j += 1
                continue
            if quoted[j] != quoted[i]:
                break
            deeper = _indent(bare[j]) > indent
            text = bare[j]
            if not deeper and (
                gap
                or _ITEM.match(text)
                or _HEADING.match(text)
                or _ROW.match(text)
                or opens_fence(j)
            ):
                break
            if deeper and _ITEM.match(text):
                inner = item(j)
                block.nested.append(inner)
                j = inner.last
            elif opens_fence(j):
                j = fence_end(j)
            block.last = j
            gap = False
            j += 1
        return block

    out: list[Block] = []
    i = 0
    header = -1
    if n and _FM_FENCE.match(lines[0]):
        end = next((k for k in range(1, n) if _FM_FENCE.match(lines[k])), -1)
        if end > 0:
            header = end
            i = end + 1
    while i < n and (blank[i] or _HEADING.match(lines[i])):
        if not blank[i]:
            header = i
        i += 1
    if header >= 0:
        out.append(Block("header", 0, header))
    while i < n:
        if blank[i]:
            i += 1
            continue
        text = bare[i]
        if opens_fence(i):
            block = Block("passage", i, fence_end(i))
        elif _HEADING.match(text):
            block = Block("heading", i, i)
        elif _ROW.match(text):
            block = Block("passage", i, i)
        elif _ITEM.match(text):
            block = item(i)
        else:
            j = i
            while j + 1 < n and not blank[j + 1] and quoted[j + 1] == quoted[i]:
                following = bare[j + 1]
                starts = _ITEM.match(following)
                if (
                    _HEADING.match(following)
                    or _ROW.match(following)
                    or opens_fence(j + 1)
                    or (
                        starts
                        and (starts.group(1) is None or int(starts.group(1)) == 1)
                    )
                ):
                    break
                j += 1
            block = Block("passage", i, j)
        if not (_ROW.match(text) and _RULE_ROW.match(text)):
            out.append(block)
        i = block.last + 1
    return out


def _heading_words(line: str) -> str:
    return without_closing(re.sub(r"^#{1,6}[ \t]*", "", _bare(line).strip()))


def note_title(lines: Sequence[str], header: Block) -> str:
    """Return the note's title: its first heading, else its frontmatter's ``title:``, else ``""``."""
    own = lines[header.first : header.last + 1]
    closed = -1
    if own and _FM_FENCE.match(own[0]):
        closed = next((k for k in range(1, len(own)) if _FM_FENCE.match(own[k])), -1)
    for line in own[closed + 1 :]:
        if _HEADING.match(line):
            return _heading_words(line)
    for line in own[: closed + 1]:
        m = _FM_TITLE.match(line)
        if m:
            return _IN_QUOTES.sub(r"\2", m.group(1).rstrip())
    return ""


def named_passages(content: str, matcher: NameMatcher) -> list[NamedPassage]:
    """Return the passages of a note that name the source, in the file's order.

    Each is the smallest that holds the whole name, and none is inside
    another: where an item names the source and so does an item nested in
    it, the outer one is the passage.
    """
    worth = sorted(matcher.lines_worth_reading(content))
    if not worth:
        return []
    lines = content.split("\n")

    def find(b: Block) -> list[NamedPassage]:
        k = bisect_left(worth, b.first)
        if k == len(worth) or worth[k] > b.last:
            return []
        if b.place != "passage":
            ms = matcher.matches_in("\n".join(lines[b.first : b.last + 1]))
            if not ms:
                return []
            text = (
                note_title(lines, b)
                if b.place == "header"
                else _heading_words(lines[b.first])
            )
            kinds = tuple(dict.fromkeys(m.kind for m in ms))
            return [NamedPassage(b.place, b.first, b.last, text, None, kinds)]
        inner = [p for nested in b.nested for p in find(nested)]
        indent = _indent(lines[b.first])
        own = [
            line[min(indent, _indent(line)) :].rstrip()
            for line in lines[b.first : b.last + 1]
        ]
        # Its own words: an item in it that names the source by itself does not speak for it.
        masked = [
            " " * len(line)
            if any(p.first <= b.first + k <= p.last for p in inner)
            else line
            for k, line in enumerate(own)
        ]
        ms = matcher.matches_in("\n".join(masked))
        if not ms:
            return inner
        kinds = tuple(
            dict.fromkeys(
                [*(m.kind for m in ms), *(k for p in inner for k in p.matched)]
            )
        )
        at = (ms[0].start, ms[0].end)
        return [
            NamedPassage(
                "passage", b.first, b.last, "\n".join(own), at, kinds, tuple(inner)
            )
        ]

    return [p for b in blocks_of(lines) for p in find(b)]


# A sentence end and the space after it, or a line's end: what follows begins a sentence.
_SENTENCE_START = re.compile(r"(?:[.!?…][\"'”’»)\]]*\s+|\n)(?=\S)")  # noqa: RUF001


def cut_passage(
    text: str, at: tuple[int, int] | None, max_chars: int
) -> tuple[str, int]:
    """Return *text* as it is quoted, and its whole length in characters.

    Whole when it fits; else cut at a word, the name inside the cut.  The cut
    begins at the beginning unless the name would then be left out; then at a
    sentence before the name, after ``"… "``.
    """
    total = len(text)
    if total <= max_chars:
        return text, total
    start, end = at if at is not None else (0, 0)
    begin = 0
    if end > max_chars:
        room = max_chars - 2
        latest = min(start, total - room)
        starts = [m.end() for m in _SENTENCE_START.finditer(text) if m.end() <= latest]
        if starts and starts[-1] + room >= end:
            begin = starts[-1]
        else:
            begin = min(start, max(0, end - room, latest))
            while 0 < begin < start and not text[begin - 1].isspace():
                begin += 1
    room = max_chars - 2 if begin > 0 else max_chars
    stop = min(total, begin + room)
    if stop < total:
        word = stop
        while word > begin and not text[word].isspace():
            word -= 1
        if word > begin and word >= min(end, stop):
            stop = word
    return ("… " if begin > 0 else "") + text[begin:stop].rstrip(), total
