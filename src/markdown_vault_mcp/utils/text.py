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


#: The most of a file's own text an edit miss returns.
FILE_TEXT_MAX_CHARS = 300

# A word for locating text inside a line: a run of letters or digits, or any
# other single character (so a CJK text is compared character by character).
_WORD = re.compile(r"[0-9A-Za-z\u00c0-\u024f]+|\S")
# Only this much of old_text is located: enough to place it, and the alignment's
# cost grows with its square (edit holds the write lock while it runs).
_LOCATE_MAX_WORDS = 300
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

    Anchors on the first line of *old_text* — the file line most similar to
    it (``difflib.SequenceMatcher`` ratio >= 0.6) — then walks the remaining
    lines of *old_text* against the file region starting at that anchor to
    locate the *first line that genuinely diverges*.  This matters for
    multi-line ``old_text``: when the first line matches the file exactly,
    reporting that line would show two identical snippets and a meaningless
    diff position; the real mismatch is on a later line.

    When no whole line is that similar (a short ``old_text`` inside a
    paragraph kept on one line), the text is looked for inside the lines, by
    its words (:func:`_locate_inside`).

    Args:
        old_text: The text the caller tried to match.
        file_content: The full file content.

    Returns:
        A dict with ``closest_match_line`` (1-based file line of the first
        divergent line), ``first_diff_char`` (char offset within that line),
        ``expected_snippet`` (the divergent ``old_text`` line), and
        ``found_snippet`` (the corresponding file line, empty if ``old_text``
        extends past the file region), and ``file_text`` (the file's own text
        there, a slice of at most :data:`FILE_TEXT_MAX_CHARS` characters that
        can be copied as the next ``old_text``).  Returns an empty dict when no
        useful diagnostic can be produced — nothing in the file is similar
        enough, or ``old_text`` is in the file (no genuine divergence to point
        at).
    """
    old_lines = old_text.split("\n")
    file_lines = file_content.split("\n")

    best_ratio = 0.0
    anchor_idx = -1  # 0-based index into file_lines
    first = old_lines[0]
    for i, line in enumerate(file_lines):
        # A ratio is at most 2*shorter/(both): skip the lines that cannot be
        # the anchor, most of all the long ones, whose comparison is slow.
        total = len(first) + len(line)
        if total and 2 * min(len(first), len(line)) / total < max(0.6, best_ratio):
            continue
        ratio = SequenceMatcher(None, first, line).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            anchor_idx = i

    if best_ratio < 0.6:
        return _locate_inside(old_text, file_content)

    # Walk old_text lines against the file region; find the first that differs.
    diff_offset: int | None = None
    for offset, old_line in enumerate(old_lines):
        file_idx = anchor_idx + offset
        file_line = file_lines[file_idx] if file_idx < len(file_lines) else None
        if file_line is None or old_line != file_line:
            diff_offset = offset
            break

    if diff_offset is None:
        # Every line of old_text matched the file region — no genuine
        # divergence to point at.  Emit no diagnostic rather than a
        # misleading one with two identical snippets.
        return {}

    expected_line = old_lines[diff_offset]
    file_idx = anchor_idx + diff_offset
    found_line = file_lines[file_idx] if file_idx < len(file_lines) else ""

    # First character difference within the divergent line pair.
    diff_pos = 0
    min_len = min(len(expected_line), len(found_line))
    while diff_pos < min_len and expected_line[diff_pos] == found_line[diff_pos]:
        diff_pos += 1

    ctx = 30
    region = "\n".join(file_lines[anchor_idx : anchor_idx + len(old_lines)])
    focus = len("\n".join(file_lines[anchor_idx:file_idx])) + 1 + diff_pos
    if diff_offset == 0:
        focus = diff_pos
    return {
        "closest_match_line": file_idx + 1,
        "first_diff_char": diff_pos,
        "expected_snippet": expected_line[max(0, diff_pos - ctx) : diff_pos + ctx],
        "found_snippet": found_line[max(0, diff_pos - ctx) : diff_pos + ctx],
        "file_text": _bounded(region, focus),
    }


def _bounded(text: str, focus: int) -> str:
    """Return the slice of *text*, at most FILE_TEXT_MAX_CHARS long, that holds *focus*."""
    start = max(0, min(focus - FILE_TEXT_MAX_CHARS // 3, len(text) - FILE_TEXT_MAX_CHARS))
    return text[start : start + FILE_TEXT_MAX_CHARS]


def _locate_inside(old_text: str, file_content: str) -> dict[str, Any]:
    """Find where *old_text* nearly stands in *file_content*, wherever the lines break.

    Pairs of neighbouring words that both texts hold vote for the place where
    *old_text* would start; the best few places are aligned word by word.  A
    place is reported only when at least 0.6 of *old_text* (by characters)
    stands there in order.

    Returns:
        :func:`find_closest_match`'s dict, or an empty one.
    """
    if not old_text or old_text in file_content or len(file_content) > _LOCATE_MAX_FILE_CHARS:
        return {}
    old_spans = [m.span() for m in _WORD.finditer(old_text)][:_LOCATE_MAX_WORDS]
    old_words = [old_text[a:b].lower() for a, b in old_spans]
    if len(old_words) < 3:
        return {}
    file_spans = [m.span() for m in _WORD.finditer(file_content)]
    file_words = [file_content[a:b].lower() for a, b in file_spans]

    pairs: dict[tuple[str, str], list[int]] = {}
    for i, pair in enumerate(pairwise(old_words)):
        at = pairs.setdefault(pair, [])
        if len(at) < 4:  # a repeated pair places nothing
            at.append(i)
    # Votes are pooled in half-overlapping buckets, so a place at a bucket's
    # edge, or one shifted by a few inserted words, keeps its votes together.
    step = max(4, len(old_words) // 8)
    votes: Counter[int] = Counter()
    for j, pair in enumerate(pairwise(file_words)):
        for i in pairs.get(pair, ()):
            bucket = (j - i) // step
            votes[bucket] += 1
            votes[bucket - 1] += 1

    best_score = 0
    best: tuple[int, list[Any]] | None = None
    for bucket, _ in votes.most_common(3):
        start = max(0, (bucket - 1) * step)
        window = file_words[start : start + len(old_words) + 4 * step]
        blocks = SequenceMatcher(None, old_words, window, autojunk=False).get_matching_blocks()
        score = sum(len(w) for a, _, n in blocks for w in old_words[a : a + n])
        if score > best_score:
            best_score, best = score, (start, [b for b in blocks if b.size])
    if best is None or best_score < 0.6 * sum(map(len, old_words)):
        return {}

    start, blocks = best
    lead, tail = blocks[0], blocks[-1]
    # The file's words from where old_text's first word would stand to its last.
    first = max(0, start + lead.b - lead.a)
    last = min(len(file_words), start + tail.b + len(old_words) - tail.a) - 1
    region_start, region_end = file_spans[first][0], file_spans[last][1]
    # The first divergence: the end of the opening run of words both hold.
    run = lead.size if lead.a == 0 and start + lead.b == first else 0
    old_at = old_spans[run][0] if run < len(old_spans) else old_spans[-1][1]
    file_at = file_spans[min(first + run, last)][0] if run else region_start
    if run == len(old_words):  # only the spaces or line breaks differ
        same = 0
        region = file_content[region_start:region_end]
        while same < min(len(old_text), len(region)) and old_text[same] == region[same]:
            same += 1
        old_at, file_at = same, region_start + same

    ctx = 30
    line_start = file_content.rfind("\n", 0, file_at) + 1
    return {
        "closest_match_line": file_content.count("\n", 0, file_at) + 1,
        "first_diff_char": file_at - line_start,
        "expected_snippet": old_text[max(0, old_at - ctx) : old_at + ctx],
        "found_snippet": file_content[max(0, file_at - ctx) : file_at + ctx],
        "file_text": _bounded(file_content[region_start:region_end], file_at - region_start),
    }
