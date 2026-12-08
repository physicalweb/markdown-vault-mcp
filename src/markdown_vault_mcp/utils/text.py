"""Text normalization and fuzzy-matching utilities for edit operations.

These functions support the edit workflow by normalizing text for comparison
while preserving exact original positions for replacement.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise
from typing import Any

# Direct single-character substitutions applied during normalization.
# Used by build_position_map to avoid calling normalize_text() per
# character, which would (a) be O(n²) and (b) incorrectly strip a lone
# space/tab as "trailing whitespace" of a one-char string.
CHAR_SUBS: dict[str, str] = {
    "\u2013": "-",  # en-dash
    "\u2014": "-",  # em-dash
    "\u201c": '"',  # left double quotation mark
    "\u201d": '"',  # right double quotation mark
    "\u2018": "'",  # left single quotation mark
    "\u2019": "'",  # right single quotation mark
}


#: The most of a file's own text an edit miss returns. A passage is about as long
#: as the old_text that was sent, so most come whole: a cut one can be copied as if
#: it were all, and this is still far less than the read it spares.
FILE_TEXT_MAX_CHARS = 1500

# A word for locating text inside a line: a run of letters or digits, or any
# other single character (so a CJK text is compared character by character).
_WORD = re.compile(r"[0-9A-Za-z\u00c0-\u024f]+|\S")
# Only this much of old_text is located: enough to place it, and the alignment's
# cost grows with its square (edit holds the write lock while it runs).
_LOCATE_MAX_WORDS = 400
# Above this a file is not searched inside its lines.
_LOCATE_MAX_FILE_CHARS = 4_000_000


def normalize_text(text: str) -> str:
    """Normalize text for fuzzy edit matching.

    Applied to both old_text and file content for comparison only — the
    actual file replacement uses original bytes.

    Steps:
        1. Unicode NFC normalization.
        2. En-dash / em-dash → hyphen.
        3. Smart quotes → straight quotes.
        4. Collapse whitespace runs within lines (not across newlines).
        5. Strip trailing whitespace per line.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    lines = text.split("\n")
    lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in lines]
    return "\n".join(lines)


def build_position_map(original: str, normalized: str) -> list[int]:
    """Map each normalized character index to its original character index.

    Walks both strings in parallel, advancing the original pointer past
    characters that were removed or merged by normalization.

    Args:
        original: The original (un-normalized) text.
        normalized: The result of ``normalize_text(original)``.

    Returns:
        A list of *len(normalized) + 1* entries where ``pos_map[i]`` is the
        index in *original* corresponding to ``normalized[i]``, and the final
        sentinel ``pos_map[len(normalized)]`` equals ``len(original)``.  The
        sentinel lets callers compute the original end-position of a match
        as ``pos_map[norm_end]`` without special-casing the last character.
    """
    pos_map: list[int] = []
    orig_idx = 0
    norm_idx = 0
    orig_len = len(original)
    norm_len = len(normalized)

    while norm_idx < norm_len:
        if orig_idx >= orig_len:
            # Safety: normalized should never be longer.
            break

        norm_char = normalized[norm_idx]
        orig_char = original[orig_idx]

        # Newlines anchor both streams.
        if norm_char == "\n" and orig_char == "\n":
            pos_map.append(orig_idx)
            orig_idx += 1
            norm_idx += 1
            continue

        # Trailing whitespace was stripped: skip original trailing ws
        # before a newline or end-of-string.
        if norm_char == "\n" or (norm_idx == norm_len - 1 and norm_char != "\n"):
            if norm_char != "\n":
                # last char of normalized, not a newline — emit it first
                pos_map.append(orig_idx)
                orig_idx += 1
                norm_idx += 1
            # skip trailing whitespace in original before newline/end
            while orig_idx < orig_len and original[orig_idx] in " \t":
                orig_idx += 1
            continue

        # Whitespace collapse: normalized has single space, original has one or
        # more spaces/tabs. Checked before the direct-match step so that runs
        # of whitespace are always consumed in full (a single space would pass
        # the direct-match test below, leaving trailing spaces unadvanced).
        if norm_char == " " and orig_char in " \t":
            pos_map.append(orig_idx)
            orig_idx += 1
            # skip remaining whitespace in original
            while orig_idx < orig_len and original[orig_idx] in " \t":
                orig_idx += 1
            norm_idx += 1
            continue

        # Direct character match (possibly after NFC + char substitution).
        # Using normalize_text(orig_char) would be O(n²) and would also
        # incorrectly strip a lone space as "trailing whitespace", so we
        # apply NFC and CHAR_SUBS directly instead.
        nfc_char = unicodedata.normalize("NFC", orig_char)
        sub_char = CHAR_SUBS.get(nfc_char, nfc_char)
        if sub_char == norm_char:
            pos_map.append(orig_idx)
            orig_idx += 1
            norm_idx += 1
            continue

        # Unicode NFC: original may have multiple chars for one normalized.
        # Try expanding original chars until they normalize to norm_char.
        consumed = 1
        while orig_idx + consumed <= orig_len:
            chunk = original[orig_idx : orig_idx + consumed]
            if unicodedata.normalize("NFC", chunk) == norm_char:
                pos_map.append(orig_idx)
                orig_idx += consumed
                norm_idx += 1
                break
            consumed += 1
        else:
            # Fallback: advance both by one.
            pos_map.append(orig_idx)
            orig_idx += 1
            norm_idx += 1

    # Sentinel: pos_map[norm_len] = orig_len so callers can compute
    # orig_end = pos_map[norm_end] for any norm_end including norm_len.
    pos_map.append(orig_len)
    return pos_map


def find_closest_match(old_text: str, file_content: str) -> dict[str, Any]:
    """Find the closest fuzzy match for diagnostic error reporting.

    *old_text* is looked for by its words, wherever the lines break
    (:func:`_by_words`), then, if that finds nothing, by whole lines
    (:func:`_by_lines`: a few words, or letters out of order).  A wrong place is
    worse than none: a place is reported only when the whole of *old_text* is
    near the text there, and no other place is about as near.

    Args:
        old_text: The text the caller tried to match.
        file_content: The text searched.

    Returns:
        A dict with ``closest_match_line`` (1-based file line of the first
        divergence), ``first_diff_char`` (its char offset within that line),
        ``expected_snippet`` (the divergent ``old_text`` line), ``found_snippet``
        (the corresponding file line, empty if ``old_text`` extends past the
        file region) and ``file_text`` (the file's own text there, a slice of at
        most :data:`FILE_TEXT_MAX_CHARS` characters), with ``file_text_cut``
        when that is not the whole passage.  When several places are about as
        near, only ``near_lines`` (the line each starts on, as found: there may be more).  An empty dict when
        nothing is near enough, or ``old_text`` is whole lines of the file.
    """
    if not old_text.strip() or len(file_content) > _LOCATE_MAX_FILE_CHARS:
        return {}
    if f"\n{old_text}\n" in f"\n{file_content}\n":
        return {}
    places = _by_words(old_text, file_content) or _by_lines(old_text, file_content)
    if not places:
        return {}
    if len(places) > 1:
        return {"near_lines": sorted(file_content.count("\n", 0, a) + 1 for a, _ in places)}
    start, end = places[0]
    if len(_WORD.findall(old_text)) > _LOCATE_MAX_WORDS:
        # Only its first words were placed: the passage runs on for as long as old_text does.
        end = max(end, min(len(file_content), start + len(old_text.strip())))
    old_at, file_at = _first_divergence(old_text, file_content, start)

    region = file_content[start:end]
    cut_at = max(0, min(file_at - start - FILE_TEXT_MAX_CHARS // 3, len(region) - FILE_TEXT_MAX_CHARS))
    expected_line, expected_char = _line_at(old_text, old_at)
    found_line, found_char = _line_at(file_content, file_at)
    ctx = 30
    result: dict[str, Any] = {
        "closest_match_line": file_content.count("\n", 0, file_at) + 1 + (file_at > len(file_content)),
        "first_diff_char": found_char,
        "expected_snippet": expected_line[max(0, expected_char - ctx) : expected_char + ctx],
        "found_snippet": found_line[max(0, found_char - ctx) : found_char + ctx],
        "file_text": region[cut_at : cut_at + FILE_TEXT_MAX_CHARS],
    }
    if len(region) > FILE_TEXT_MAX_CHARS:
        result["file_text_cut"] = True
    return result


def _line_at(text: str, pos: int) -> tuple[str, int]:
    """Return the line of *text* that holds *pos*, and *pos*'s offset in it (past the end: an empty line)."""
    if pos > len(text):
        return "", 0
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return text[start : end if end >= 0 else len(text)], pos - start


def _first_divergence(old_text: str, file_content: str, start: int) -> tuple[int, int]:
    """Return where *old_text* and the file's text from *start* first differ, as a position in each."""
    lead = len(old_text) - len(old_text.lstrip())
    n = 0
    end = len(file_content)
    while lead + n < len(old_text) and start + n < end and old_text[lead + n] == file_content[start + n]:
        n += 1
    if not old_text[lead + n :].strip():  # only the space around it differs
        return 0, start
    # Past the end of a whole line: the difference is the line after it.
    if old_text[lead + n] == "\n" and file_content[start + n : start + n + 1] in ("", "\n"):
        n += 1
    return lead + n, start + n


def _several_as_near(scored: list[tuple[float, tuple[int, int]]]) -> list[tuple[int, int]]:
    """Return the nearest place, with every other, apart from it, that is about as near."""
    places: list[tuple[int, int]] = []
    top = max((score for score, _ in scored), default=0.0)
    for score, (a, b) in sorted(scored, reverse=True):
        if score >= top - 0.1 and all(b <= c or a >= d for c, d in places):
            places.append((a, b))
    return places


def _by_lines(old_text: str, file_content: str) -> list[tuple[int, int]]:
    """Find the runs of whole lines nearest to *old_text*, at least 0.6 similar as a whole.

    Lines similar to its first line (``difflib.SequenceMatcher`` ratio >= 0.6)
    are the candidates; each is judged with the lines after it, since a blank
    line, a rule or a repeated heading is like many others.
    """
    if len(old_text) > 2000:  # the comparison is by character
        return []
    old_lines = old_text.split("\n")
    file_lines = file_content.split("\n")
    first = old_lines[0]
    candidates: list[tuple[float, int]] = []
    for i, line in enumerate(file_lines):
        # A ratio is at most 2*shorter/(both): skip the lines that cannot reach it.
        total = len(first) + len(line)
        if total and 2 * min(len(first), len(line)) / total < 0.6:
            continue
        ratio = 1.0 if first == line else SequenceMatcher(None, first, line, autojunk=False).ratio()
        if ratio >= 0.6:
            candidates.append((ratio, i))
    candidates.sort(key=lambda c: (-c[0], c[1]))
    if len(candidates) > 50:  # too common a line to place anything
        return []
    starts = [0]
    for line in file_lines:
        starts.append(starts[-1] + len(line) + 1)
    scored: list[tuple[float, tuple[int, int]]] = []
    for _, i in candidates:
        region = "\n".join(file_lines[i : i + len(old_lines)])
        total = len(old_text) + len(region)
        if 2 * min(len(old_text), len(region)) / total < 0.6:
            continue
        ratio = SequenceMatcher(None, old_text, region, autojunk=False).ratio()
        if ratio >= 0.6:
            scored.append((ratio, (starts[i], starts[i] + len(region))))
    return _several_as_near(scored)


def _by_words(old_text: str, file_content: str) -> list[tuple[int, int]]:
    """Find where *old_text* nearly stands in *file_content*, wherever the lines break.

    Pairs of neighbouring words that both texts hold vote for the place where
    *old_text* would start; the best few places are aligned word by word.  A
    place counts only when at least 0.6 of *old_text* (by characters; 0.75 of a
    few words) stands there in order, in a passage of about its length.
    """
    old_spans = [m.span() for m in _WORD.finditer(old_text)][:_LOCATE_MAX_WORDS]
    old_words = [old_text[a:b].lower() for a, b in old_spans]
    if len(old_words) < 3:
        return []
    file_spans = [m.span() for m in _WORD.finditer(file_content)]
    file_words = [file_content[a:b].lower() for a, b in file_spans]

    pairs: dict[tuple[str, str], list[int]] = {}
    for i, pair in enumerate(pairwise(old_words)):
        at = pairs.setdefault(pair, [])
        if len(at) < 4:  # a repeated pair places nothing
            at.append(i)
    # Votes are pooled in half-overlapping buckets, so a place at a bucket's
    # edge, or one shifted by a few inserted words, keeps its votes together.
    step = max(2, len(old_words) // 8)
    votes: Counter[int] = Counter()
    for j, pair in enumerate(pairwise(file_words)):
        for i in pairs.get(pair, ()):
            bucket = (j - i) // step
            votes[bucket] += 1
            votes[bucket - 1] += 1

    needed = 0.6 if len(old_words) >= 6 else 0.75
    total = sum(map(len, old_words))
    tried: list[int] = []
    scored: list[tuple[float, tuple[int, int]]] = []
    for bucket, _ in votes.most_common(30):
        if any(abs(bucket - t) <= 1 for t in tried):
            continue  # the same place
        tried.append(bucket)
        start = max(0, (bucket - 1) * step)
        window = file_words[start : start + len(old_words) + 4 * step]
        matcher = SequenceMatcher(None, old_words, window, autojunk=False)
        blocks = _without_strays([(a, start + b, n) for a, b, n in matcher.get_matching_blocks() if n], old_words, file_words)
        score = sum(len(w) for a, _, n in blocks for w in old_words[a : a + n]) / total
        if score >= needed:
            place = _passage(blocks, old_text, old_spans, file_content, file_spans)
            if place is not None:
                scored.append((score, place))
        if len(tried) == 6:
            break
    return _several_as_near(scored)


def _without_strays(
    blocks: list[tuple[int, int, int]], old_words: list[str], file_words: list[str]
) -> list[tuple[int, int, int]]:
    """Drop the blocks at either end that stretch the passage by more than they match.

    *blocks* are ``(old word, file word, words)``.  A common word ("the") that
    happens to stand some way off would otherwise pull in all that lies between.
    """

    def stretch(left: tuple[int, int, int], right: tuple[int, int, int]) -> int:
        """Characters of the file between the two, less those of old_text between them."""
        between_file = file_words[left[1] + left[2] : right[1]]
        between_old = old_words[left[0] + left[2] : right[0]]
        return sum(map(len, between_file)) - sum(map(len, between_old))

    def matched(block: tuple[int, int, int]) -> int:
        return sum(map(len, old_words[block[0] : block[0] + block[2]]))

    while len(blocks) > 1 and matched(blocks[0]) <= stretch(blocks[0], blocks[1]):
        blocks = blocks[1:]
    while len(blocks) > 1 and matched(blocks[-1]) <= stretch(blocks[-2], blocks[-1]):
        blocks = blocks[:-1]
    return blocks


def _passage(
    blocks: list[tuple[int, int, int]],
    old_text: str,
    old_spans: list[tuple[int, int]],
    file_content: str,
    file_spans: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Return the file's passage (start, end) that stands for *old_text*, or None when it is far longer.

    Where *old_text*'s own first or last words are not there, the passage is
    extended by as many words, but not into another paragraph unless
    *old_text* crosses one too.
    """
    old_a, file_a, _ = blocks[0]
    tail_a, tail_b, size = blocks[-1]
    start, end = file_spans[file_a][0], file_spans[tail_b + size - 1][1]
    if old_a:
        ahead = file_spans[max(0, file_a - old_a)][0]
        gap = file_content.rfind("\n\n", ahead, start)
        if gap >= 0 and "\n\n" not in old_text[: old_spans[old_a][0]]:
            ahead = start - len(file_content[gap:start].lstrip())
        start = ahead
    missing = len(old_spans) - (tail_a + size)
    if missing:
        behind = file_spans[min(len(file_spans), tail_b + size + missing) - 1][1]
        gap = file_content.find("\n\n", end, behind)
        if gap >= 0 and "\n\n" not in old_text[old_spans[tail_a + size - 1][1] : old_spans[-1][1]]:
            behind = max(end, gap)
        end = behind
    if end - start > 1.5 * (old_spans[-1][1] - old_spans[0][0]) + 40:
        return None
    return start, end
