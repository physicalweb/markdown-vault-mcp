"""Tests for markdown_vault_mcp.utils.text."""

from __future__ import annotations

import random
import time

import pytest

from markdown_vault_mcp.utils.text import (
    CHAR_SUBS,
    FILE_TEXT_MAX_CHARS,
    build_position_map,
    find_closest_match,
    normalize_text,
)

# ---------------------------------------------------------------------------
# CHAR_SUBS
# ---------------------------------------------------------------------------


class TestCharSubs:
    def test_contains_expected_keys(self) -> None:
        assert "\u2013" in CHAR_SUBS  # en-dash
        assert "\u2014" in CHAR_SUBS  # em-dash
        assert "\u201c" in CHAR_SUBS  # left double quote
        assert "\u201d" in CHAR_SUBS  # right double quote
        assert "\u2018" in CHAR_SUBS  # left single quote
        assert "\u2019" in CHAR_SUBS  # right single quote


# ---------------------------------------------------------------------------
# normalize_text
# ---------------------------------------------------------------------------


class TestNormalizeText:
    def test_smart_quotes_replaced(self) -> None:
        assert normalize_text("\u201chello\u201d") == '"hello"'
        assert normalize_text("\u2018hi\u2019") == "'hi'"

    def test_dashes_replaced(self) -> None:
        assert normalize_text("a\u2013b") == "a-b"
        assert normalize_text("a\u2014b") == "a-b"

    def test_whitespace_collapsed(self) -> None:
        assert normalize_text("a   b") == "a b"
        assert normalize_text("a\t\tb") == "a b"
        assert normalize_text("a \t b") == "a b"

    def test_trailing_whitespace_stripped(self) -> None:
        assert normalize_text("hello   ") == "hello"
        assert normalize_text("hello   \nworld  ") == "hello\nworld"

    def test_nfc_normalization(self) -> None:
        # e + combining acute → NFC é
        decomposed = "e\u0301"
        result = normalize_text(decomposed)
        assert result == "\u00e9"

    def test_newlines_preserved(self) -> None:
        assert normalize_text("a\nb\nc") == "a\nb\nc"

    def test_empty_string(self) -> None:
        assert normalize_text("") == ""

    def test_already_normalized(self) -> None:
        text = "hello world"
        assert normalize_text(text) == text


# ---------------------------------------------------------------------------
# build_position_map
# ---------------------------------------------------------------------------


class TestBuildPositionMap:
    def test_identity(self) -> None:
        """When original == normalized, positions are 0..n."""
        text = "hello"
        pm = build_position_map(text, text)
        assert pm == [0, 1, 2, 3, 4, 5]

    def test_sentinel_value(self) -> None:
        """Last entry equals len(original)."""
        original = "abc"
        normalized = normalize_text(original)
        pm = build_position_map(original, normalized)
        assert pm[-1] == len(original)

    def test_whitespace_collapse(self) -> None:
        """Multiple spaces collapse to one; positions map correctly."""
        original = "a   b"
        normalized = normalize_text(original)
        assert normalized == "a b"
        pm = build_position_map(original, normalized)
        # 'a' at 0, ' ' at 1 (first space), 'b' at 4
        assert pm[0] == 0  # 'a'
        assert pm[1] == 1  # space maps to first space
        assert pm[2] == 4  # 'b'
        assert pm[3] == 5  # sentinel

    def test_trailing_whitespace_stripped(self) -> None:
        original = "ab  "
        normalized = normalize_text(original)
        assert normalized == "ab"
        pm = build_position_map(original, normalized)
        assert pm[0] == 0  # 'a'
        assert pm[1] == 1  # 'b'
        assert pm[2] == len(original)  # sentinel

    def test_smart_quote_substitution(self) -> None:
        original = "\u201chello\u201d"
        normalized = normalize_text(original)
        assert normalized == '"hello"'
        pm = build_position_map(original, normalized)
        assert len(pm) == len(normalized) + 1

    def test_multiline(self) -> None:
        original = "a  \nb"
        normalized = normalize_text(original)
        assert normalized == "a\nb"
        pm = build_position_map(original, normalized)
        assert len(pm) == len(normalized) + 1
        assert pm[-1] == len(original)


# ---------------------------------------------------------------------------
# find_closest_match
# ---------------------------------------------------------------------------


class TestFindClosestMatch:
    def test_exact_match_returns_empty(self) -> None:
        """A fully-matching old_text has no divergence to report."""
        result = find_closest_match("hello world", "hello world\ngoodbye")
        assert result == {}

    def test_no_match(self) -> None:
        result = find_closest_match("xxxxxxxxx", "hello\nworld")
        assert result == {}

    def test_close_match(self) -> None:
        result = find_closest_match("hello wrld", "goodbye\nhello world\nfoo")
        assert result["closest_match_line"] == 2
        assert "first_diff_char" in result
        assert "expected_snippet" in result
        assert "found_snippet" in result

    def test_threshold_below_0_6(self) -> None:
        """Completely different strings return empty dict."""
        result = find_closest_match("abcdef", "xyzxyz\n123456")
        assert result == {}

    def test_single_line_file_full_match_returns_empty(self) -> None:
        result = find_closest_match("hello", "hello")
        assert result == {}

    def test_diff_position_reported(self) -> None:
        result = find_closest_match("abcXef", "abcdef")
        assert result["first_diff_char"] == 3

    def test_multiline_reports_divergent_line(self) -> None:
        """First line matches exactly; a later line is the real divergence."""
        old = "## Heading\nfirst line\nsecond lXne"
        file_content = "intro\n## Heading\nfirst line\nsecond line\ntail"
        result = find_closest_match(old, file_content)
        assert result["closest_match_line"] == 4
        assert result["first_diff_char"] == 8
        assert result["expected_snippet"] != result["found_snippet"]

    def test_multiline_first_line_match_not_reported_as_diff(self) -> None:
        """A perfectly-matching first line must not be reported as the diff."""
        # old_text differs from the file only by a zero-width space (U+200B)
        # on the third line; the first line matches the file byte-for-byte.
        old = "### The six links\n\nThe chain has​ six links"
        file_content = "### The six links\n\nThe chain has six links\n"
        result = find_closest_match(old, file_content)
        assert result["closest_match_line"] == 3
        assert result["first_diff_char"] == 13
        assert result["expected_snippet"] != result["found_snippet"]

    def test_old_text_extends_past_file(self) -> None:
        """old_text has more lines than the matched file region."""
        old = "alpha\nbeta\ngamma"
        file_content = "alpha\nbeta"
        result = find_closest_match(old, file_content)
        assert result["closest_match_line"] == 3
        assert result["found_snippet"] == ""
        assert result["expected_snippet"] == "gamma"

    def test_multiline_all_lines_match_returns_empty(self) -> None:
        """Every old_text line matches the file region — no diagnostic."""
        old = "alpha\nbeta\ngamma"
        file_content = "intro\nalpha\nbeta\ngamma\ntail"
        result = find_closest_match(old, file_content)
        assert result == {}


# A paragraph as Agora's docs keep it: one line, far longer than an anchor.
_FILLER = " ".join(f"Sentence {i} speaks of matter {i * 7} and of nothing else." for i in range(60))
_TARGET = 'The reader keeps the place where "she" stopped, and returns to it on the next morning.'
_LONG = f"# Title\n\n{_FILLER} {_TARGET} {_FILLER}\n\ntail\n"


class TestFindClosestMatchInsideALine:
    """An anchor inside a long line (a paragraph on one line) is located, and the file's own text returned."""

    def test_a_drifted_anchor_inside_a_long_line_returns_the_files_text(self) -> None:
        old = "The reader keeps the spot where she stopped, and returns to it on the next morning."
        result = find_closest_match(old, _LONG)
        assert result["file_text"] == _TARGET
        assert result["closest_match_line"] == 3
        line = _LONG.split("\n")[2]
        assert line[: result["first_diff_char"]].endswith("The reader keeps the ")

    def test_a_long_text_is_a_bounded_slice_of_the_file_and_says_it_is_cut(self) -> None:
        para = " ".join(f"Item{i} concerns the thing called name{i} and its use{i}." for i in range(70))
        content = f"intro\n\n{para}\n\ntail"
        result = find_closest_match(para.replace("name30 and", "name thirty and"), content)
        text = result["file_text"]
        assert text in content
        assert len(text) == FILE_TEXT_MAX_CHARS
        assert result["file_text_cut"] is True

    def test_an_800_character_passage_is_returned_whole(self) -> None:
        para = " ".join(f"Item{i} concerns the thing called name{i}." for i in range(22))
        assert 750 < len(para) < 1000
        result = find_closest_match(para.replace("name11.", "elsewhere."), f"{_FILLER} {para} {_FILLER}")
        assert result["file_text"] == para
        assert "file_text_cut" not in result

    def test_a_cjk_anchor_is_located(self) -> None:
        target = "她把讀到的地方記下來，第二天早上再回來接著讀。"  # noqa: RUF001
        content = "前言。" * 200 + target + "後記。" * 200
        result = find_closest_match("她把讀過的地方記下來，第二天早上再回來接著讀。", content)  # noqa: RUF001
        assert target[:-1] in result["file_text"]

    def test_text_wrapped_differently_is_located(self) -> None:
        content = f"{_FILLER} The reader keeps the place\nwhere she stopped today. {_FILLER}\n"
        result = find_closest_match("The reader keeps the place where she stopped today.", content)
        assert result["file_text"] == "The reader keeps the place\nwhere she stopped today."
        assert result["closest_match_line"] == 1

    def test_an_unrelated_anchor_returns_nothing(self) -> None:
        assert find_closest_match("Of the ships that left the harbour none came back of late.", _LONG) == {}

    def test_shared_common_words_are_not_a_match(self) -> None:
        assert find_closest_match("and of nothing but the cold and of the sea she wrote no more", _LONG) == {}

    def test_a_two_word_anchor_returns_nothing(self) -> None:
        assert find_closest_match("reader kepps", _LONG) == {}

    def test_a_near_line_also_returns_its_text(self) -> None:
        result = find_closest_match("the quick brown fax", "one\nthe quick brown fox\nthree")
        assert result["file_text"] == "the quick brown fox"

    def test_past_the_end_still_returns_the_text_there(self) -> None:
        result = find_closest_match("alpha\nbeta\ngamma", "alpha\nbeta")
        assert result["file_text"] == "alpha\nbeta"

    @pytest.mark.parametrize("shape", ["paragraphs", "one_line", "repeats"])
    def test_a_large_file_is_searched_in_bounded_time(self, shape: str) -> None:
        """edit holds the write lock while this runs."""
        if shape == "repeats":
            content = "the same words again and " * 80_000
        else:
            content = ("\n" if shape == "paragraphs" else " ").join(_FILLER + f" {i}" for i in range(600))
        assert len(content) > 1_500_000
        content += " " + _TARGET
        old = ("the same words again but " * 400) if shape == "repeats" else _TARGET.replace("place", "spot")
        start = time.perf_counter()
        find_closest_match(old, content)
        assert time.perf_counter() - start < 5.0

_APPLES = "The orchard keeps its apples in the north shed until the frost has passed."
_BOATS = "Every boat in the harbour carries a lamp, a rope and one spare oar."


class TestFindClosestMatchWrongPlace:
    """A wrong suggestion is worse than none."""

    def test_a_leading_blank_line_does_not_point_at_the_first_paragraph(self) -> None:
        content = f"# Title\n\nAn opening paragraph of no account.\n\n{_APPLES}\n"
        old = "\n" + _APPLES.replace("north", "south")
        assert find_closest_match(old, content)["file_text"] == _APPLES

    def test_a_repeated_heading_points_at_the_section_whose_text_is_near(self) -> None:
        content = f"## Notes\n\n{_BOATS}\n\n## Notes\n\n{_APPLES}\n"
        old = "## Notes\n\n" + _APPLES.replace("north", "south")
        result = find_closest_match(old, content)
        assert _APPLES in result["file_text"]
        assert _BOATS not in result["file_text"]
        assert result["closest_match_line"] == 7

    def test_a_rule_line_does_not_point_at_the_frontmatter(self) -> None:
        content = f"---\ntitle: T\n---\n\n{_BOATS}\n\n---\n\n{_APPLES}\n"
        result = find_closest_match("---\n\n" + _APPLES.replace("north", "south"), content)
        assert _APPLES in result["file_text"]
        assert "title" not in result["file_text"]
        assert result["closest_match_line"] == 9

    def test_a_paragraph_without_its_start_does_not_point_at_the_opening(self) -> None:
        para = f"Before all this there was a lane. {_APPLES} {_BOATS}"
        old = f"{_APPLES} {_BOATS}".replace("spare oar", "broken oar")
        result = find_closest_match(old, para)
        assert result["file_text"] == f"{_APPLES} {_BOATS}"
        assert result["first_diff_char"] == para.index("spare oar")

    @pytest.mark.parametrize("first", ["", "## Notes", "---"])
    def test_a_first_line_alone_is_not_a_place(self, first: str) -> None:
        content = f"---\na: b\n---\n\n## Notes\n\n{_BOATS}\n"
        assert find_closest_match(f"{first}\nqqq zzz vvv www kkk jjj xxx yyy", content) == {}

    def test_two_places_equally_near_are_named_and_neither_is_shown(self) -> None:
        a = _APPLES.replace("apples", "pears")
        b = _APPLES.replace("apples", "plums")
        result = find_closest_match(_APPLES, f"{a}\n\n{_BOATS}\n\n{b}\n")
        assert result == {"near_lines": [1, 5]}

    def test_two_places_side_by_side_are_both_seen(self) -> None:
        result = find_closest_match("- [ ] water the tall ferns", "- [x] water the tall ferns\n- [y] water the tall ferns\n")
        assert result == {"near_lines": [1, 2]}

    def test_a_clearly_nearer_place_is_shown(self) -> None:
        far = "The orchard keeps its ladders in the old barn until the frost has gone."
        near = _APPLES.replace("north", "south")
        assert find_closest_match(_APPLES, f"{far}\n\n{near}\n")["file_text"] == near


class TestFindClosestMatchTooWide:
    """A stray common word at either end does not stretch the text."""

    def test_at_the_start(self) -> None:
        content = f"{_FILLER} The vote was close. Our committee approved the new budget for the coming year. {_FILLER}"
        result = find_closest_match("The committee approved the new budget for the coming year.", content)
        assert result["file_text"] == "Our committee approved the new budget for the coming year."

    def test_at_the_end(self) -> None:
        content = f"{_FILLER} The committee approved the new budget for next spring, and nobody said a word about it. {_FILLER}"
        result = find_closest_match("The committee approved the new budget for it", content)
        assert "nobody" not in result["file_text"]
        assert result["file_text"].startswith("The committee approved the new budget for")

    def test_an_estimated_start_does_not_cross_a_paragraph(self) -> None:
        content = f"{_BOATS}\n\n{_APPLES}\n"
        old = "On most days in late autumn " + _APPLES[4:]
        assert find_closest_match(old, content)["file_text"] == _APPLES

    def test_two_halves_far_apart_are_not_one_place(self) -> None:
        content = f"{_APPLES} {_FILLER} {_BOATS}"
        result = find_closest_match(f"{_APPLES} {_BOATS}", content)
        assert "Sentence 9" not in result.get("file_text", "")


class TestFindClosestMatchPastTheWordCap:
    """Only old_text's first words are located, but the first difference may stand after them."""

    @pytest.mark.parametrize("drift", [3, 30, 42, 54])
    def test_a_drift_on_any_line_of_a_long_passage_is_the_one_named(self, drift: int) -> None:
        lines = [f"Item{i} tells of the thing called name{i}, and of the use that use{i} had." for i in range(55)]
        content = "# Title\n\n" + "\n".join(lines) + "\n\ntail\n"
        old = "\n".join(lines).replace(f"name{drift},", f"other{drift},")
        result = find_closest_match(old, content)
        assert result["closest_match_line"] == drift + 3
        assert result["expected_snippet"] != result["found_snippet"]
        assert f"name{drift}," in result["file_text"]
        assert result["file_text"] in content
        assert result["file_text_cut"] is True

    @pytest.mark.parametrize("alphabet", ["אבגדהוזחטיכלמנסעפצקרשת", "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往"])
    def test_seven_hundred_characters_of_another_script(self, alphabet: str) -> None:
        rnd = random.Random(5)
        gap = " " if alphabet[0] == "א" else ""
        para = gap.join("".join(rnd.choices(alphabet, k=4)) for _ in range(240))[:700].strip()
        old = para[:650] + "X" + para[651:]
        result = find_closest_match(old, f"{para[:90][::-1]}\n\n{para}\n\nend\n")
        assert result["closest_match_line"] == 3
        assert result["first_diff_char"] == 650
        assert result["expected_snippet"] != result["found_snippet"]
        assert result["file_text"] == para
        assert "file_text_cut" not in result

    def test_a_tie_on_one_line_lists_each_place(self) -> None:
        two = "we water the tall red ferns, then we water the tall pale ferns"
        assert find_closest_match("we water the tall old ferns", two) == {"near_lines": [1, 1]}
