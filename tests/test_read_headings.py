"""read(headings_only=), section= by number or §N, headings the index lacks (Agora Plan 323, AGO-1010);
the read misses' texts (AGO-854 step 2); a parent's sub-sections are never left out silently (AGO-1085)."""

from __future__ import annotations

import threading

import pytest

from markdown_vault_mcp.exceptions import DocumentNotFoundError
from markdown_vault_mcp.fts_index import FTSIndex
from markdown_vault_mcp.managers.document import DocumentManager
from markdown_vault_mcp.note_section import (
    body_headings,
    section_number,
    strip_section_sign,
)
from markdown_vault_mcp.scanner import HeadingChunker, scan_directory


def _words(tag: str, n: int) -> str:
    """*n* words on lines of ten, each word carrying *tag*."""
    ws = [f"{tag}{i}" for i in range(n)]
    return "\n".join(" ".join(ws[i : i + 10]) for i in range(0, n, 10))


def _mgr(
    tmp_path, files: dict[str, str], *, max_chunk_words: int | None = 400, **kwargs
) -> tuple[FTSIndex, DocumentManager]:
    """A vault of *files*, indexed by prod's chunker (``max_chunk_words=400``, the collection default)."""
    for name, body in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    fts = FTSIndex(db_path=":memory:")
    chunker = HeadingChunker(max_chunk_words=max_chunk_words)
    for note in scan_directory(tmp_path, chunk_strategy=chunker):
        fts.upsert_note(note)
    return fts, DocumentManager(
        fts=fts,
        source_dir=tmp_path,
        write_lock=threading.RLock(),
        chunk_strategy=chunker,
        read_only=False,
        **kwargs,
    )


# The three shapes of heading the index never holds (Plan 323 §3 item 5), in one document.
LACKING = (
    "---\ntitle: Arch\n# not a heading: a YAML comment\n---\n"
    "# Arch\n" + "\n".join(["intro"] * 12) + "\n"
    "## 8. Before\n" + "\n".join(["before body"] * 12) + "\n"
    # A parent lost to the split: oversize, and its first H3 follows it at once.
    "## 9. Tool surfaces\n"
    "### Anthropic-provided tools\n" + _words("anth", 450) + "\n"
    "### Our tools\n" + _words("ours", 30) + "\nEND-OF-NINE\n"
    # A deep heading inside a short H2.
    "## 10. Short\n" + "short preamble\n"
    "### 10.1 Deep\n" + "deep body\n"
    "### 10.2 Other\n" + "other body\n"
    "```\n## 11. Fenced, not a heading\n```\n"
    "## 12. After\n" + "\n".join(["after body"] * 12) + "\n"
)
LACKING_HEADINGS = [
    ("Arch", 1),
    ("8. Before", 2),
    ("9. Tool surfaces", 2),
    ("Anthropic-provided tools", 3),
    ("Our tools", 3),
    ("10. Short", 2),
    ("10.1 Deep", 3),
    ("10.2 Other", 3),
    ("12. After", 2),
]
SHORT_DOC = "# T\n## A\na body\n## B\nb body line\nmore of b\n## C\nc body\n" + "\n" * 8

NUMBERED = (
    "# Map\n" + "\n".join(["intro"] * 12) + "\n"
    "## 6. Parent\n" + "\n".join(["parent body"] * 6) + "\n"
    "### 6.1 First\n" + "\n".join(["first body"] * 6) + "\n"
    "### 6.2 Second\n" + "\n".join(["second body"] * 6) + "\n"
    "## 2.203 Author\n" + "\n".join(["author body"] * 6) + "\n"
    "## 2.20 Twenty\n" + "\n".join(["twenty body"] * 6) + "\n"
    "## 8 ways\n" + "\n".join(["ways body"] * 6) + "\n"
    "## §7 Notes\n" + "\n".join(["notes body"] * 6) + "\n"
)


# ---------------------------------------------------------------------------
# The pure helpers (note_section.py)
# ---------------------------------------------------------------------------


def test_strip_section_sign():
    assert strip_section_sign("§6.3") == "6.3"
    assert strip_section_sign("§§ 6.3 Title") == "6.3 Title"
    assert strip_section_sign("6.3") == "6.3"
    assert strip_section_sign("Notes §6") == "Notes §6"


@pytest.mark.parametrize(
    ("heading", "number"),
    [
        ("6. Parent", "6"),
        ("6.1 First", "6.1"),
        ("2.203 Author", "2.203"),
        ("8 ways", "8"),
        ("§7 Notes", "7"),
        ("8", "8"),
        ("6) Paren", "6"),
        ("2.20x Odd", None),
        ("10a Mixed", None),
        ("Part 6", None),
    ],
)
def test_section_number(heading, number):
    assert section_number(heading) == number


def test_body_headings_skips_frontmatter_and_fences():
    assert [(h.text, h.level) for h in body_headings(LACKING)] == LACKING_HEADINGS


# ---------------------------------------------------------------------------
# 1-7: listing headings (§4.1)
# ---------------------------------------------------------------------------


def test_headings_only_lists_every_heading_with_its_level(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": "# H1\n## H2\n### H3\n#### H4\n## H2b\n"})
    out = mgr.headings("a.md")
    assert out["headings"] == [
        {"heading": "H1", "level": 1},
        {"heading": "H2", "level": 2},
        {"heading": "H3", "level": 3},
        {"heading": "H4", "level": 4},
        {"heading": "H2b", "level": 2},
    ]
    assert out["count"] == 5
    assert out["path"] == "a.md"
    assert out["etag"]


def test_headings_only_returns_no_body(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": "# H1\nSECRET-BODY-TEXT\n## H2\nmore body\n"})
    out = mgr.headings("a.md")
    assert "content" not in out
    assert "SECRET-BODY-TEXT" not in repr(out)


def test_headings_only_skips_fenced_code_and_frontmatter(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": LACKING})
    names = [h["heading"] for h in mgr.headings("a.md")["headings"]]
    assert "not a heading: a YAML comment" not in names
    assert "11. Fenced, not a heading" not in names


def test_headings_only_lists_headings_the_index_lacks(tmp_path):
    fts, mgr = _mgr(tmp_path, {"a.md": LACKING, "s.md": SHORT_DOC})
    indexed = fts.list_section_headings("a.md", limit=None)
    # The fixture must lose a parent and a deep heading, or the test proves nothing.
    assert "9. Tool surfaces" not in indexed
    assert "10.1 Deep" not in indexed
    assert fts.list_section_headings("s.md", limit=None) == []
    assert [
        (h["heading"], h["level"]) for h in mgr.headings("a.md")["headings"]
    ] == LACKING_HEADINGS
    assert [h["heading"] for h in mgr.headings("s.md")["headings"]] == [
        "T",
        "A",
        "B",
        "C",
    ]


# 5 (both arguments refused) is tool-level: tests/test_server.py::TestReadTool::test_headings_only_and_section_together_are_refused


def test_headings_only_unknown_path_raises_document_not_found(tmp_path):
    _, mgr = _mgr(tmp_path, {"docs/a.md": LACKING})
    assert (
        mgr.headings("a.md") is None
    )  # the tool raises read's own not-found with its hint


# ---------------------------------------------------------------------------
# 8-14: § and numbers (§4.2)
# ---------------------------------------------------------------------------

DOTTED = (
    "# Doc\n" + "\n".join(["intro"] * 12) + "\n"
    "## 6.3 Title\n" + "\n".join(["six three body"] * 6) + "\n"
    "## 6.4 Next\n" + "\n".join(["six four body"] * 6) + "\n"
)


def test_section_sign_opens_the_numbered_heading(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED})
    for q in ("§6.3", "§ 6.3"):
        nc = mgr.read("a.md", section=q)
        assert "six three body" in nc.content
        assert "six four body" not in nc.content


def test_section_sign_with_heading_text_opens_it(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED, "n.md": NUMBERED})
    nc = mgr.read("a.md", section="§6.3 Title")
    assert "six three body" in nc.content
    nc = mgr.read("n.md", section="§7 Notes")
    assert nc.content.startswith(
        "notes body"
    )  # matched as written: exact, no announcement


def test_bare_number_opens_the_parent_not_its_children(tmp_path):
    fts, mgr = _mgr(tmp_path, {"n.md": NUMBERED}, max_chunk_words=20)
    indexed = fts.list_section_headings("n.md", limit=None)
    assert {"6. Parent", "6.1 First", "6.2 Second"} <= set(indexed), (
        "parent and children must all be indexed"
    )
    for q in ("6", "6."):
        nc = mgr.read("n.md", section=q)
        assert "parent body" in nc.content
        assert nc.content.startswith("[section opened by its number: '6. Parent']")


def test_number_matches_a_whole_token(tmp_path):
    _, mgr = _mgr(tmp_path, {"n.md": NUMBERED})
    nc = mgr.read("n.md", section="2.20")
    assert "twenty body" in nc.content
    assert "author body" not in nc.content
    nc = mgr.read("n.md", section="2.203")
    assert "author body" in nc.content


def test_a_number_on_two_headings_is_ambiguous_and_names_both(tmp_path):
    body = (
        "# Doc\n" + "\n".join(["intro"] * 12) + "\n"
        "## 1. Intro\n" + "\n".join(["a"] * 6) + "\n"
        "## Part two\n" + "\n".join(["b"] * 6) + "\n"
        "## 1. Again\n" + "\n".join(["c"] * 6) + "\n"
        "## 1.1 Child\n" + "\n".join(["d"] * 6) + "\n"
    )
    _, mgr = _mgr(tmp_path, {"a.md": body})
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section="1")
    msg = str(excinfo.value)
    assert "2 headings carry the number 1" in msg
    assert "'1. Intro'" in msg
    assert "'1. Again'" in msg
    assert "'1.1 Child'" not in msg
    assert "Part two" not in msg
    assert "Nothing was read" in msg


def test_a_number_open_is_announced(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED})
    nc = mgr.read("a.md", section="§6.3")
    assert nc.content.startswith("[section opened by its number: '6.3 Title']")


def test_a_number_with_no_numbered_heading_falls_back_to_opening_words(tmp_path):
    body = (
        "# Doc\n"
        + "\n".join(["intro"] * 12)
        + "\n## 8ish ways\n"
        + "\n".join(["ways"] * 6)
        + "\n"
    )
    _, mgr = _mgr(tmp_path, {"a.md": body})
    # "8ish" carries no number, and "8" does not open it (an opening ends on a word): refused as today.
    with pytest.raises(ValueError):
        mgr.read("a.md", section="8")
    body2 = (
        "# Doc\n"
        + "\n".join(["intro"] * 12)
        + "\n## 8: ways\n"
        + "\n".join(["ways"] * 6)
        + "\n"
    )
    _, mgr2 = _mgr(tmp_path / "two", {"a.md": body2})
    nc = mgr2.read(
        "a.md", section="8:"
    )  # not a number: the opening-words step opens it, as today
    assert nc.content.startswith("[section opened by its opening words: '8: ways']")


# ---------------------------------------------------------------------------
# 15-20: headings the index lacks (§4.3)
# ---------------------------------------------------------------------------


def test_a_parent_lost_to_the_split_is_read_from_the_file(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": LACKING})
    for q in ("9. Tool surfaces", "9", "§9"):
        nc = mgr.read("a.md", section=q)
        for marker in (
            "### Anthropic-provided tools",
            "anth0",
            "anth449",
            "### Our tools",
            "END-OF-NINE",
        ):
            assert marker in nc.content, (q, marker)
        assert "## 10. Short" not in nc.content
        assert "before body" not in nc.content
    assert mgr.read("a.md", section="9").content.startswith(
        "[section opened by its number: '9. Tool surfaces']"
    )


def test_a_deep_heading_in_a_short_section_is_read_from_the_file(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": LACKING})
    nc = mgr.read("a.md", section="10.1 Deep")
    assert "deep body" in nc.content
    assert "other body" not in nc.content
    assert "short preamble" not in nc.content


def test_a_heading_in_a_short_document_is_read_from_the_file(tmp_path):
    _, mgr = _mgr(tmp_path, {"s.md": SHORT_DOC})
    nc = mgr.read("s.md", section="B")
    assert "b body line" in nc.content
    assert "more of b" in nc.content
    assert "a body" not in nc.content
    assert "c body" not in nc.content


def test_a_file_read_section_is_cut_at_the_cap_and_says_so(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": LACKING}, max_note_read_bytes=1500)
    nc = mgr.read("a.md", section="9. Tool surfaces")
    assert "END-OF-NINE" not in nc.content
    assert "[section '9. Tool surfaces' continues:" in nc.content
    assert "bytes not returned" in nc.content
    # The next act names the sub-section the cut fell in, so nothing past the cut is skipped.
    assert (
        "read('a.md', section='Anthropic-provided tools') for the part from there"
        in nc.content
    )
    assert len(nc.content.encode("utf-8")) < 1500 + 400


def test_miss_listing_names_headings_the_index_lacks(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": LACKING})
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section="No Such Heading")
    msg = str(excinfo.value)
    assert f"all {len(LACKING_HEADINGS)} headings in this document" in msg
    for name, _level in LACKING_HEADINGS:
        assert repr(name) in msg


def test_every_listed_heading_opens(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": LACKING, "n.md": NUMBERED, "s.md": SHORT_DOC})
    for path in ("a.md", "n.md", "s.md"):
        for h in mgr.headings(path)["headings"]:
            nc = mgr.read(path, section=h["heading"])
            assert nc is not None, (path, h)


# ---------------------------------------------------------------------------
# 22: a heading the index holds reads as before
# ---------------------------------------------------------------------------


def test_index_found_section_is_served_from_the_index_as_before(tmp_path):
    fts, mgr = _mgr(tmp_path, {"a.md": LACKING})
    chunks = fts.get_section_chunks("a.md", "8. Before")
    nc = mgr.read("a.md", section="8. Before")
    assert nc.content == "\n\n".join(c["content"] for c in chunks)
    assert not nc.content.startswith("[section opened by")


# ---------------------------------------------------------------------------
# AGO-1085: a parent with text before its first sub-heading is read whole
# ---------------------------------------------------------------------------

PREAMBLE_PARENT = (
    "# Doc\n" + "\n".join(["intro"] * 12) + "\n"
    "## 6. Parent\n" + "PARENT-PREAMBLE\n"
    "### 6.1 One\n" + _words("one", 250) + "\n"
    "### 6.2 Two\n" + _words("two", 250) + "\nEND-OF-SIX\n"
    "## 7. Later\n" + "\n".join(["later body"] * 12) + "\n"
)


def test_a_parent_with_a_preamble_names_the_sub_sections_it_leaves_out(tmp_path):
    """The index holds the preamble under the parent's heading; the read keeps that text and names 6.1, 6.2."""
    fts, mgr = _mgr(tmp_path, {"a.md": PREAMBLE_PARENT})
    chunks = fts.get_section_chunks("a.md", "6. Parent")
    assert chunks and "one0" not in chunks[0]["content"], (
        "the index must hold the preamble alone"
    )
    nc = mgr.read("a.md", section="6. Parent")
    preamble = "\n\n".join(c["content"] for c in chunks)
    assert nc.content.startswith(preamble)
    assert nc.content[len(preamble) :] == (
        "\n\n[section '6. Parent': 2 sub-section(s) under it not returned — the index holds them apart; "
        "read('a.md', section=...) for each: '6.1 One', '6.2 Two']"
    )
    # Each named sub-section opens.
    assert "one249" in mgr.read("a.md", section="6.1 One").content
    assert "END-OF-SIX" in mgr.read("a.md", section="6.2 Two").content


def test_a_parent_by_number_names_the_sub_sections_it_leaves_out(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": PREAMBLE_PARENT})
    nc = mgr.read("a.md", section="§6")
    assert nc.content.startswith("[section opened by its number: '6. Parent']")
    assert "2 sub-section(s) under it not returned" in nc.content


def test_a_parent_whose_sub_sections_are_in_its_chunk_reads_as_before(tmp_path):
    """A short parent: the index chunk holds the sub-headings, so the index read is kept, byte for byte."""
    fts, mgr = _mgr(tmp_path, {"a.md": LACKING})
    chunks = fts.get_section_chunks("a.md", "10. Short")
    nc = mgr.read("a.md", section="10. Short")
    assert nc.content == "\n\n".join(c["content"] for c in chunks)
    assert "### 10.1 Deep" in nc.content


# ---------------------------------------------------------------------------
# AGO-854 step (2): the read misses carry the rule, "Nothing was read" and one Next:
# ---------------------------------------------------------------------------


def test_section_miss_names_rule_and_next(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED})
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section="zz")
    msg = str(excinfo.value)
    assert msg.startswith(
        "Section 'zz' is not in a.md (rule: section= names a heading as written, the words it starts with, or its number"
    )
    assert "Nothing was read. Next: name one of these" in msg
    assert "headings_only=true" in msg
    assert "'6.3 Title'" in msg


def _ki_shaped_map() -> str:
    """145 headings of ~200 characters, some non-ASCII: the AGO-849 shape."""
    body = "# Map — Ki\n" + "\n".join(["intro"] * 12) + "\n"
    for i in range(145):
        body += (
            f"## 2.{i} Author {i}, *A Long Title of Work {i}* (Paris, 1925) — Halbwachs, la mémoire, "
            f"lane B, drawn under run {i}'s rule as the test of the section before it; not in the book "
            "(search, with a working control)\n"
            + "\n".join([f"body of part {i}"] * 3)
            + "\n"
        )
    return body


def test_section_miss_stays_under_a_clients_cut_with_a_long_query(tmp_path):
    """AGO-849's budget holds with the rule clause and Next: added, and with a long query echoed."""
    _, mgr = _mgr(tmp_path, {"a.md": _ki_shaped_map()})
    long_query = "2.999 " + "a very long heading recalled from memory " * 20
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section=long_query)
    msg = str(excinfo.value)
    assert len(msg) < 9_000
    assert len(msg.encode("utf-8")) < 10_000
    assert "all 146 headings in this document" in msg
    for i in range(145):
        assert f"'2.{i} Author {i}," in msg


def test_section_miss_on_a_document_with_no_headings(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": "\n".join(["plain text line"] * 60) + "\n"})
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section="Anything")
    msg = str(excinfo.value)
    assert "(document has no headings)" in msg
    assert "Next: read it without section=" in msg


def test_empty_section_names_the_next_act(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED})
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section="  ")
    assert "Next: omit section=" in str(excinfo.value)


def test_shared_opening_names_rule_and_next(tmp_path):
    body = (
        "# Doc\n" + "\n".join(["intro"] * 12) + "\n"
        "## Notes on A, one\n" + "\n".join(["x"] * 6) + "\n"
        "## Notes on A, two\n" + "\n".join(["y"] * 6) + "\n"
    )
    _, mgr = _mgr(tmp_path, {"a.md": body})
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md", section="Notes on A,")
    msg = str(excinfo.value)
    assert "2 headings open with these words" in msg
    assert (
        "(rule: section= opens exactly one heading). Nothing was read. Next: name one more fully"
        in msg
    )


def test_whole_read_cap_has_no_operator_half(tmp_path):
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED}, max_note_read_bytes=100)
    with pytest.raises(ValueError) as excinfo:
        mgr.read("a.md")
    msg = str(excinfo.value)
    assert "increase" not in msg
    assert "headings_only=True" in msg


def test_section_cap_line_has_no_operator_half(tmp_path):
    _, mgr = _mgr(
        tmp_path, {"a.md": PREAMBLE_PARENT}, max_chunk_words=50, max_note_read_bytes=600
    )
    nc = mgr.read("a.md", section="6.1 One")
    assert "continues:" in nc.content
    assert "raise the cap" not in nc.content


def test_attachment_caps_have_no_operator_half(tmp_path):
    (tmp_path / "f.pdf").write_bytes(b"%PDF" + b"x" * 4096)
    _, mgr = _mgr(tmp_path, {"a.md": DOTTED}, max_attachment_size_mb=0.001)
    with pytest.raises(ValueError) as excinfo:
        mgr.read_attachment("f.pdf")
    assert "increase" not in str(excinfo.value)
    assert "create_download_link" in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        mgr.write_attachment("g.pdf", b"x" * 4096)
    assert "increase" not in str(excinfo.value)
    assert "create_upload_link" in str(excinfo.value)


def test_reading_a_folder_says_it_is_a_folder(tmp_path):
    _, mgr = _mgr(tmp_path, {"docs/a.md": DOTTED})
    with pytest.raises(ValueError) as excinfo:
        mgr.read_attachment("docs")
    msg = str(excinfo.value)
    assert "is a folder" in msg
    assert "Extension" not in msg
    assert "Next: list_documents(folder='docs')" in msg


def test_reading_an_extensionless_path_names_the_md_path(tmp_path):
    _, mgr = _mgr(tmp_path, {"docs/a.md": DOTTED})
    with pytest.raises(ValueError) as excinfo:
        mgr.read_attachment("docs/a")
    msg = str(excinfo.value)
    assert "has no extension" in msg
    assert "MARKDOWN_VAULT_MCP_ATTACHMENT_EXTENSIONS" not in msg
    assert "'docs/a.md'" in msg


def test_not_found_on_edit_delete_rename_names_where_it_may_be(tmp_path):
    _, mgr = _mgr(tmp_path, {"docs/a.md": DOTTED})
    for call in (
        lambda: mgr.edit("a.md", "intro", "x"),
        lambda: mgr.delete("a.md"),
        lambda: mgr.rename("a.md", "b.md"),
    ):
        with pytest.raises(DocumentNotFoundError) as excinfo:
            call()
        msg = str(excinfo.value)
        assert msg.startswith("Document not found: a.md.")
        assert "'docs/a.md'" in msg


def test_attachment_not_found_says_how_to_look_it_up(tmp_path):
    _, mgr = _mgr(tmp_path, {"docs/a.md": DOTTED})
    with pytest.raises(ValueError) as excinfo:
        mgr.read_attachment("missing.pdf")
    msg = str(excinfo.value)
    assert msg.startswith("Attachment not found: missing.pdf.")
    assert "list_documents(include_attachments=True)" in msg
    with pytest.raises(DocumentNotFoundError) as excinfo:
        mgr.delete("missing.pdf")
    assert "list_documents(include_attachments=True)" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Review of 6c93140: a repeated child heading, the closing line's bound, a non-UTF-8 note
# ---------------------------------------------------------------------------


def test_a_repeated_child_heading_does_not_hide_an_omission(tmp_path):
    """A sub-heading counts as returned by its LINE, not its text: '#### Notes' in the preamble is not the later one."""
    body = (
        "# Doc\n" + "\n".join(["intro"] * 12) + "\n"
        "## 6. Parent\nPRE\n#### Notes\npre notes\n"
        "### 6.1 One\n" + _words("one", 250) + "\n#### Notes\nlater notes\n"
        "### 6.2 Two\n" + _words("two", 250) + "\n"
        "## 7. Later\n" + "\n".join(["later body"] * 12) + "\n"
    )
    _, mgr = _mgr(tmp_path, {"a.md": body})
    nc = mgr.read("a.md", section="6. Parent")
    assert "pre notes" in nc.content
    assert "later notes" not in nc.content
    assert "3 sub-section(s) under it not returned" in nc.content
    assert "'6.1 One', 'Notes', '6.2 Two'" in nc.content


def _many_children(n: int) -> str:
    body = "# Big title\n" + "\n".join(["intro"] * 12) + "\n"
    for i in range(n):
        body += (
            f"## {i}. A child section with a fairly long descriptive heading number {i}\n"
            + _words(f"c{i}x", 60)
            + "\n"
        )
    return body


def test_the_held_apart_line_is_bounded(tmp_path):
    """An H1 whose H2s are chunks of their own names at most 8 sub-headings in at most ~600 characters."""
    _, mgr = _mgr(tmp_path, {"a.md": _many_children(40)}, max_chunk_words=100)
    nc = mgr.read("a.md", section="Big title")
    line = nc.content[nc.content.index("[section 'Big title':") :]
    assert "40 sub-section(s) under it not returned" in line
    assert "(+32 more; headings_only=true lists all)" in line
    listed = line[
        line.index("for each: ") + len("for each: ") : line.index(" (+32 more")
    ]
    assert len(listed) <= 600
    assert len(line) <= 800


def test_the_held_apart_line_names_fewer_when_names_are_long(tmp_path):
    body = "# T\n" + "\n".join(["intro"] * 12) + "\n"
    for i in range(5):
        body += f"## {i} " + "long " * 60 + "\n" + _words(f"c{i}x", 60) + "\n"
    _, mgr = _mgr(tmp_path, {"a.md": body}, max_chunk_words=100)
    nc = mgr.read("a.md", section="T")
    line = nc.content[nc.content.index("[section 'T':") :]
    assert "5 sub-section(s)" in line
    assert "more; headings_only=true lists all)" in line
    assert len(line) <= 800


def test_headings_only_on_a_non_utf8_note_says_so(tmp_path):
    (tmp_path / "bad.md").write_bytes(b"# T\n\xff\xfe broken\n")
    _, mgr = _mgr(tmp_path, {})
    with pytest.raises(ValueError, match="not UTF-8"):
        mgr.headings("bad.md")


def test_a_sub_heading_ending_a_size_split_first_fragment_counts_as_returned(tmp_path):
    """Re-review of 629b480: a first fragment cut for size drops the blank lines after the heading, so its
    span is anchored on its content's first line; an H5 on its last line was returned and is not named."""
    body = (
        "# Doc\n" + "\n".join(["intro"] * 12) + "\n"
        "## 6. Parent\n\n"
        + _words("pre", 40)
        + "\n##### Fifth\n\n"
        + _words("post", 40)
        + "\n"
        "### 6.1 One\n" + _words("one", 30) + "\n"
        "## 7. Later\n" + "\n".join(["later body"] * 12) + "\n"
    )
    fts, mgr = _mgr(tmp_path, {"a.md": body}, max_chunk_words=60)
    chunks = fts.get_section_chunks("a.md", "6. Parent")
    assert len(chunks) > 1 and chunks[0]["content"].rstrip().endswith("##### Fifth"), (
        "the fixture must end fragment 1 on the H5"
    )
    nc = mgr.read("a.md", section="6. Parent")
    assert "1 sub-section(s) under it not returned" in nc.content
    assert nc.content.endswith("for each: '6.1 One']")
