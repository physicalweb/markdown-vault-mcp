"""The names of a source, and whether a note's text says one (Agora Plan 502).

``notes_naming`` is a daemon read: when a resident opens a source, the Agora
daemon asks which of her own notes already name it.  This module is the pure
half that says what counts as naming: a number (arXiv, DOI, Gutenberg), an
address, a title, and for a file on the shelf its path, its own name and its
folder's.  Never a surname, never a host alone.

The rules are Agora's ``src/web/source-names.ts``, which applies them to her
lattice entries.  ``tests/fixtures/source-in-notes-cases.json`` holds both to
one set of cases; it is a copy of the file of that name in the agora repo.
The daemon works out a web page's names and sends them; a shelf file's are
worked out here.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING
from urllib.parse import quote

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

#: A title or a file name counts from this many words.
TITLE_MIN_WORDS = 4
#: The most characters of a title that are looked at.
TITLE_MAX_CHARS = 500
#: A title an index cut short counts up to the cut, from this many.
CUT_TITLE_MIN_WORDS = 6
_SITE_NAME_MAX_WORDS = 3

_MARKS = "\u0300-\u036f"
_WORD = re.compile(rf"(?:[^\W_]|['’{_MARKS}])+")  # noqa: RUF001 — a curly apostrophe is meant
_DROPPED = re.compile(rf"[{_MARKS}'’]")  # noqa: RUF001
_ASCII = bytes(range(128))
_ZEROS = re.compile(r"^0+(?=\d+$)")


@dataclass(frozen=True)
class Word:
    """One word as it is compared, and where it stands in the text."""

    word: str
    start: int
    end: int


@dataclass(frozen=True)
class SourceNames:
    """What a note has to say for it to name the source.

    ``numbers`` are ``(kind, value)`` pairs; ``paths`` a shelf file's path
    without ``docs/`` and ``.md``; ``file_names`` its name and its folder's,
    matched word by word as a title is.
    """

    numbers: tuple[tuple[str, str], ...] = ()
    addresses: tuple[str, ...] = ()
    titles: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    file_names: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """Whether there is any name to look for."""
        return bool(
            self.numbers
            or self.addresses
            or self.titles
            or self.paths
            or self.file_names
        )


@dataclass(frozen=True)
class Match:
    """One of the source's names, found in a text."""

    kind: str
    start: int = field(compare=False)
    end: int = field(compare=False)


@lru_cache(maxsize=4096)
def _folded_sign(c: str) -> str:
    """Return one character as ``_folded`` has it: a sign between words stays one, where "™" would become letters."""
    folded = unicodedata.normalize("NFKD", c)
    if folded != c and not _WORD.match(c):
        return " "
    return _DROPPED.sub("", folded)


def _folded(text: str) -> str:
    """Return *text* with its letters as ``words_with_places`` compares them, line for line."""
    if text.isascii():
        return text.replace("'", "").lower()
    # By the characters it has beside ASCII, which are few: a pattern would ask at each place.
    beside = text.encode("utf-8", "surrogatepass").translate(None, _ASCII)
    for c in set(beside.decode("utf-8", "surrogatepass")):
        if (folded := _folded_sign(c)) != c:
            text = text.replace(c, folded)
    # "Σ" becomes one or the other by what stands beside it.
    return text.replace("'", "").lower().replace("ς", "σ")  # noqa: RUF001


def _compared(word: str) -> str:
    """Return one word of a text as it is compared."""
    if word.isascii():
        folded = word.replace("'", "")
    else:
        folded = _DROPPED.sub("", unicodedata.normalize("NFKD", word))
    return _ZEROS.sub("", folded.lower())


def words_with_places(text: str) -> list[Word]:
    """Return the words of *text* as they are compared: lowercase, without accents, apostrophes or leading zeros."""
    out: list[Word] = []
    for m in _WORD.finditer(text):
        word = _compared(m.group())
        if word:
            out.append(Word(word, m.start(), m.end()))
    return out


def words_of(text: str) -> list[str]:
    """Return the words of *text*, without their places."""
    return [w for w in map(_compared, _WORD.findall(text)) if w]


_SPACES = re.compile(r"\s+")
_BRACKETED = re.compile(r"^\[[\w./-]+\]\s+")
_CUT = re.compile(r"(\s?)(?:…|\.\.\.)$")
_SITE = re.compile(r"^(.*\S)\s+[-–—]\s+(\S.*)$")  # noqa: RUF001 — dashes are meant
_COLON = re.compile(r":\s")


def title_forms(raw: str) -> list[str]:
    """Return the forms of a title a note may hold; none when it has too few words."""
    # A page may call itself anything, at any length.
    raw = raw[:TITLE_MAX_CHARS]
    title = _BRACKETED.sub("", _SPACES.sub(" ", raw).strip()).split(" | ")[0].strip()
    cut = _CUT.search(title)
    if cut:
        title = title[: cut.start()]
        if not cut.group(1):  # the last word may be a part of one
            title = title[: title.rfind(" ") + 1].rstrip()
    forms = [title]
    if not cut:
        site = _SITE.match(title)
        if site and len(words_of(site.group(2))) <= _SITE_NAME_MAX_WORDS:
            forms.append(site.group(1))
    colon = _COLON.search(title)
    if colon and colon.start() > 0:
        forms.append(title[: colon.start()])
    seen: set[str] = set()
    out: list[str] = []
    for i, form in enumerate(forms):
        words = words_of(form)
        key = " ".join(words)
        least = CUT_TITLE_MIN_WORDS if i == 0 and cut else TITLE_MIN_WORDS
        if len(words) >= least and key not in seen:
            seen.add(key)
            out.append(form)
    return out


def file_name_forms(name: str) -> list[str]:
    """Return a file's or a folder's name without ``.md``, if it has the words to stand alone."""
    bare = re.sub(r"\.md$", "", name, flags=re.IGNORECASE)
    return [bare] if len(words_of(bare)) >= TITLE_MIN_WORDS else []


def book_names(folder: str, title: str | None) -> SourceNames:
    """Return the names of a book kept in chapters: its folder's path (without ``docs/``) and name, and its title.

    The title is what the chapters say it is, and what the folder's name
    holds beside the author's.
    """
    name = folder.rpartition("/")[2]
    beside = max(name.split(" - "), key=lambda part: len(words_of(part)))
    titles = [t for raw in (title, beside) if raw for t in title_forms(raw)]
    return SourceNames(
        titles=tuple({" ".join(words_of(t)): t for t in reversed(titles)}.values()),
        paths=(f"{folder}/",),
        file_names=tuple(file_name_forms(name)),
    )


_FRONTMATTER = re.compile(r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_FIRST_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(\S.*)$", re.MULTILINE)
_TITLE_FIELD = re.compile(r"^title:[ \t]*(\S.*)$", re.MULTILINE)
_IN_QUOTES = re.compile(r"^([\"'])(.*)\1$")


def without_closing(heading: str) -> str:
    """Return a heading's words without the signs that may close it (``## Two ##``)."""
    text = heading.rstrip()
    bare = text.rstrip("#")
    return bare.rstrip() if bare != text and bare[-1:] in (" ", "\t") else text


def title_of_document(content: str) -> str | None:
    """Return a document's title: its first heading, else its frontmatter's ``title:``."""
    fm = _FRONTMATTER.match(content)
    heading = _FIRST_HEADING.search(content[fm.end() :] if fm else content)
    if heading:
        return without_closing(heading.group(1))
    title = _TITLE_FIELD.search(fm.group(1)) if fm else None
    return _IN_QUOTES.sub(r"\2", title.group(1).rstrip()) if title else None


_DOI_TAIL = r"(?:/(?:full|abstract|abs|pdf|epdf|html|meta|summary|fulltext)|\.pdf)?"


def _number_re(kind: str, value: str) -> re.Pattern[str]:
    v = re.escape(value)
    if kind == "arxiv":
        left = r"(?<!\d)(?<!\d\.)" if value[:1].isdigit() else r"(?<![\w.-])"
        return re.compile(rf"{left}{v}(?:v\d+)?(?!\d)(?!\.\d)", re.IGNORECASE)
    if kind == "doi":
        return re.compile(
            rf"(?<![\d.]){v}{_DOI_TAIL}(?!\w)(?![-._;()/:]+\w)", re.IGNORECASE
        )
    return re.compile(rf"(?<![\d.,]){v}(?!\d)(?![.,]\d)")


def _address_re(address: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![\w.-])(?:www\.)?{re.escape(address)}(?![\w%~+=&-])(?!\.\w)(?!/[\w%~@-])",
        re.IGNORECASE,
    )


#: What may follow a folder's path: one of its files, or the reference ends there.  "Kites - Later Papers" is not "Kites".
_FOLDER_END = r"""(?=/|[ \t]*(?:\r?\n|\Z)|[\])}>"'`»”’*|,;:!?]|\.(?!\w))"""  # noqa: RUF001
#: Before a folder's path without ``reference/``: a line's start or an opening mark; and after its slash nothing, or a part.
_SHORT_START = r"""(?:(?<=[\n`"'(\[<«“*])|\A)"""
_SHORT_END = r"(?=/(?:\W|\Z|(?:[a-z]+-)?\d|appendix-))"


def _path_re(path: str) -> re.Pattern[str]:
    def char(c: str) -> str:
        if re.match(r"[A-Za-z0-9_./-]", c):
            return re.escape(c)
        entity = "|&amp;" if c == "&" else ""
        return f"(?:{re.escape(c)}|{re.escape(quote(c, safe=''))}{entity})"

    if path.endswith("/"):
        short = "".join(char(c) for c in path[:-1].removeprefix("reference/"))
        return re.compile(
            rf"(?<![\w-])reference/{short}{_FOLDER_END}|{_SHORT_START}{short}{_SHORT_END}",
            re.IGNORECASE,
        )
    body = "".join(char(c) for c in path)
    return re.compile(rf"(?<![\w-]){body}(?:\.md)?(?![\w-])(?!\.\w)", re.IGNORECASE)


def _searchable(text: str) -> tuple[str, ...]:
    """Return the two longest words of *text* that any spelling of it holds as they are.

    A word with an accent or an apostrophe can be written another way, and a
    number with or without its zeros, so those come last.
    """
    words = [m.group().lower() for m in _WORD.finditer(text)]
    plain = [w for w in words if w.isascii() and w.isalpha()]
    return tuple(sorted(dict.fromkeys(plain or words), key=len, reverse=True)[:2])


def _in_folded(words: Sequence[str]) -> re.Pattern[str]:
    """Return *words* in a row as they stand in a folded text, a number with or without zeros before it.

    It also finds them where a word only begins or ends so.  Each part of the
    pattern ends where the next can't begin, so no text makes it slow.
    """

    def one(part: str) -> str:
        if not part.isdecimal():
            return re.escape(part)
        return r"(?<!0)0+" if part == "0" else rf"(?<!0)0*{part}"

    # A word may be folded to one with a sign in it ("½"), or to nothing else.
    parts = re.findall(r"[^\W_]+", " ".join(words).replace("ς", "σ"))  # noqa: RUF001
    if not parts:  # each line may hold it
        return re.compile(r"^(?!\Z)", re.MULTILINE)
    return re.compile(r"[\W_]+".join(map(one, parts)))


class NameMatcher:
    """The names of one source, made ready to be looked for in many texts."""

    def __init__(self, names: SourceNames) -> None:
        """Compile *names*."""
        self.names = names
        self._patterns = [
            *((k, _number_re(k, v)) for k, v in names.numbers),
            *(("address", _address_re(a)) for a in names.addresses),
            *(("path", _path_re(p)) for p in names.paths),
        ]
        self._sequences = [
            (kind, words)
            for kind, titles in (("title", names.titles), ("path", names.file_names))
            for words in map(words_of, titles)
            if words
        ]
        #: The words the source's own names are made of: they say nothing of whether two passages are one.
        self.own_words = frozenset(
            w
            for text in (
                *(v for _, v in names.numbers),
                *names.addresses,
                *names.titles,
                *names.paths,
                *names.file_names,
            )
            for w in words_of(text)
        )

        #: Each title as it stands in a folded text.
        self._folded_titles = [_in_folded(words) for _, words in self._sequences]
        #: The letters and digits of each other name, in their order: all on one line.
        self._parts = [
            parts
            for v in (
                *(v for _, v in names.numbers),
                *names.addresses,
                *(p.removeprefix("reference/") for p in names.paths),
            )
            if (parts := [w.lower() for w in re.findall(r"[A-Za-z0-9]+", v)])
        ]

    def grep_terms(self) -> list[tuple[str, ...]]:
        """Return what a note must hold for it to be worth reading.

        Each entry is a set of fixed strings, matched in any case; a note
        that names the source holds all of at least one entry's.  Wider than
        the rule, never narrower: a title can run over a line's end, and a
        path can be percent-encoded, so only words of them are asked for.
        """
        terms: list[tuple[str, ...]] = []
        for kind, value in self.names.numbers:
            terms.append((value, "gutenberg") if kind == "gutenberg" else (value,))
        terms += [(a,) for a in self.names.addresses]
        # Not the shelf's own name, which half the notes hold.
        below = (p.removeprefix("reference/") for p in self.names.paths)
        for text in (*below, *self.names.titles, *self.names.file_names):
            terms.append(_searchable(text))
        return list(dict.fromkeys(terms))

    def may_name(self, text: str) -> bool:
        """Say cheaply whether a note with this *text* may name the source; never no when it does."""
        return bool(self.lines_worth_reading(text))

    def _starts_of_parts(self, text: str) -> Iterator[int]:
        """Yield where the lines begin that hold all parts of a number, an address or a path; *text* is folded."""
        for parts in self._parts:
            rarest = max(parts, key=len)
            at = text.find(rarest)
            while at >= 0:
                first = text.rfind("\n", 0, at) + 1
                end = text.find("\n", at)
                end = len(text) if end < 0 else end
                k = first
                for part in parts:
                    k = text.find(part, k, end)
                    if k < 0:
                        break
                    k += len(part)
                else:
                    yield first
                at = text.find(rarest, end)

    def matches_in(self, text: str) -> list[Match]:
        """Return the first place *text* says each of the names, by position."""
        out: list[Match] = []
        for kind, pattern in self._patterns:
            if kind == "gutenberg" and "gutenberg" not in text.lower():
                continue
            m = pattern.search(text)
            if m:
                out.append(Match(kind, m.start(), m.end()))
        if self._sequences and self._may_hold_a_title(_folded(text)):
            words = words_with_places(text)
            plain = [w.word for w in words]
            for kind, want in self._sequences:
                n = len(want)
                for i in range(len(plain) - n + 1):
                    if plain[i] == want[0] and plain[i : i + n] == want:
                        out.append(Match(kind, words[i].start, words[i + n - 1].end))
                        break
        return sorted(out, key=lambda m: (m.start, m.end))

    def lines_worth_reading(self, text: str) -> set[int]:
        """Return the numbers of the lines on which one of the names may begin.

        A passage that names the source has such a line in it.  This is much
        cheaper than looking for the names, and most of a long note has none.
        """
        folded = _folded(text)
        starts = set(self._starts_of_parts(folded))
        for title in self._folded_titles:
            m = title.search(folded)
            while m:
                starts.add(m.start())
                m = title.search(folded, m.start() + 1)
        lines: set[int] = set()
        line = at = 0
        for start in sorted(starts):
            line += folded.count("\n", at, start)
            at = start
            lines.add(line)
        return lines

    def _may_hold_a_title(self, folded: str) -> bool:
        """Say cheaply whether splitting a text into words is worth it: most of a long note is not."""
        return any(title.search(folded) for title in self._folded_titles)
