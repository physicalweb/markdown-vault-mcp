"""Tests for ``notes_naming``, the daemon read behind Agora's source line (Plan 502 step 2).

``tests/fixtures/source-in-notes-cases.json`` is a copy of the file of that name in the
agora repo, which runs the same cases over its own rules and its bench's form of this
tool.  Every text in it, and here, is invented: none of a resident's is copied.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from markdown_vault_mcp import notes_naming
from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.git import GitWriteStrategy
from markdown_vault_mcp.note_passages import cut_passage, named_passages
from markdown_vault_mcp.server import make_server
from markdown_vault_mcp.source_names import (
    NameMatcher,
    SourceNames,
    title_forms,
    title_of_document,
)

CASES = json.loads(
    (Path(__file__).parent / "fixtures/source-in-notes-cases.json").read_text("utf-8")
)
WHO = {
    "ki": ("Ki", "ki@personas.agora.local"),
    "lin": ("Lín", "lin@personas.agora.local"),
    "cc": ("CC", "cc@example.com"),
}
ARXIV = SourceNames(numbers=(("arxiv", "2611.01718"),))
HERS = "My own word on 2611.01718 is that it asks too little."


def _names(wire: dict[str, Any]) -> SourceNames:
    return SourceNames(
        numbers=tuple((n["kind"], n["value"]) for n in wire.get("numbers", [])),
        addresses=tuple(wire.get("addresses", [])),
        titles=tuple(wire.get("titles", [])),
        paths=tuple(wire.get("paths", [])),
        file_names=tuple(wire.get("file_names", [])),
    )


def _whys(key: str) -> Any:
    return pytest.mark.parametrize("case", CASES[key], ids=lambda c: c["why"][:60])


# ---------------------------------------------------------------------------
# The shared cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", CASES["titles"], ids=lambda c: c["raw"][:40] or "empty"
)
def test_title_forms(case: dict[str, Any]) -> None:
    assert title_forms(case["raw"]) == case["forms"]


@_whys("matches")
def test_whether_a_text_names_it(case: dict[str, Any]) -> None:
    found = NameMatcher(_names(case["names"])).matches_in(case["text"])
    assert [m.kind for m in found] == case["kinds"]


@_whys("passages")
def test_the_passage(case: dict[str, Any]) -> None:
    found = named_passages(case["content"], NameMatcher(_names(case["names"])))
    assert [
        {
            "place": p.place,
            "first": p.first,
            "last": p.last,
            "text": p.text,
            "matched": list(p.matched),
        }
        for p in found
    ] == case["passages"]


@_whys("cuts")
def test_the_cut(case: dict[str, Any]) -> None:
    # The file's places are in UTF-16 units, as the daemon's language counts them.
    units = case["text"].encode("utf-16-le")
    start, end = (len(units[: 2 * u].decode("utf-16-le")) for u in case["at"])
    cut = cut_passage(case["text"], (start, end), case["max"])
    assert cut == (case["cut"], case["chars"])


def test_a_documents_title() -> None:
    assert title_of_document("---\ntitle: 'One'\n---\nText\n\n## Two ##\n") == "Two"
    assert title_of_document("---\ntitle: 'One: a book'\n---\nText\n") == "One: a book"
    assert title_of_document("Text only\n") is None


# ---------------------------------------------------------------------------
# Whose, and since when, over a scratch repository
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(env or {})},
    ).stdout


def _commit(repo: Path, who: str, when: str, files: dict[str, str | None]) -> None:
    for name, text in files.items():
        file = repo / name
        if text is None:
            file.unlink()
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    name, email = WHO[who]
    _git(
        repo,
        "-c",
        f"user.name={name}",
        "-c",
        f"user.email={email}",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
        env={"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when},
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "vault"
    r.mkdir()
    _git(r, "init", "-q")
    return r


def _ask(repo: Path, author: str = "ki", **ask: Any) -> dict[str, Any]:
    col = Collection(source_dir=repo, git_strategy=GitWriteStrategy())
    return col.notes_naming(
        author_email=WHO[author][1],
        open_path=ask.pop("open_path", None),
        names=ask.pop("names", ARXIV),
        quote_chars=ask.pop("quote_chars", 600),
        as_of=ask.pop("as_of", None),
        time_limit_s=ask.pop("time_limit_s", 60.0),
    )


def _on_the_wire(got: dict[str, Any]) -> dict[str, Any]:
    """The answer with people for addresses, as the tool gives it."""
    people = {email: who for who, (_, email) in WHO.items()}
    for note in (got["oldest"], got["latest"]):
        if note is not None:
            note["others"] = [
                {
                    "author": people[o["author_email"]],
                    "claude": o["by_claude"],
                    "what": o["what"],
                    "at": o["at"],
                }
                for o in note["others"]
            ]
    return got


@pytest.mark.parametrize("graph", [False, True], ids=["", "graph"])
@_whys("histories")
def test_whose_and_since_when(case: dict[str, Any], repo: Path, graph: bool) -> None:
    for c in case["commits"]:
        _commit(repo, c["who"], c["at"], c["files"])
    if graph:  # each file's history is then read by itself
        GitWriteStrategy._write_commit_graph(repo)
        assert (repo / ".git/objects/info/commit-graph").exists()
    ask = case["ask"]
    got = _ask(
        repo,
        ask["author"],
        open_path=ask.get("open_path"),
        names=_names(ask),
        quote_chars=ask["quote_chars"],
        as_of=ask.get("as_of"),
    )
    assert _on_the_wire(got) == case["answer"]


def test_a_title_of_any_length_takes_no_time() -> None:
    n = 100_000
    t0 = time.monotonic()
    for raw in ("a" * n + " b…", "a " * n + "- b", " " * n):
        title_forms(raw)
    for doc in (
        "# a" + " " * n + "b",
        "# a" + " #" * n + "b",
        "---\ntitle: a" + " " * n + "b\n---\n",
    ):
        title_of_document(doc)
    assert time.monotonic() - t0 < 0.5


def _day(n: int) -> str:
    return f"2026-11-{n:02d}T10:00:00Z"


NOTE = "docs/research/map.md"


@pytest.mark.parametrize(
    ("title", "said"),
    [
        ("The kites of March", "> The ***kites***\n> of\n> March"),
        ("The kites of March", "THE KITES™ OF… MARCH"),
        ("Zoë's 7 grey kites", "zoe\u2019s 007 grey kites"),
        ("The field of kites", "field notes\n\nThe \ufb01eld of kites"),
        (
            "Scientific findings of a field",
            "Scienti\ufb01c \ufb01ndings of a \ufb01eld today",
        ),
        ("The kites of March", "| The kites of " + " " * 5000 + "| March |"),
        ("Of \u03f9\u03f9 and kites", "of \u03f9\u03f9 and kites"),
        ("Kites 0 0 1", "kites 00 0 001"),
        ("The ΟΔΟΣ of kites", "the ΟΔΟΣ\u00ad of kites"),
        ("Kites \u00bd of March", "kites \u00bd of march"),
        ("Über kühle Äpfel", "uber ku\u0308hle A\u0308pfel"),
    ],
)
def test_the_quick_look_does_not_pass_over_a_title(title: str, said: str) -> None:
    """The quick look at a whole note finds what the word-by-word one does, whatever stands between."""
    matcher = NameMatcher(SourceNames(titles=(title,)))
    long = "Scientific findings vary: kites and fields, one march.\n\n" * 200
    for text in (said, long + said + "\n\n" + long):
        assert matcher.matches_in(said)
        assert matcher.may_name(text)
        assert named_passages(text, matcher)
    assert not matcher.may_name(long)


def test_a_title_without_a_letter_is_looked_for_on_each_line() -> None:
    """Its words are folded to nothing that could be looked for."""
    title = "\uff9e \uff9e \uff9e \uff9e"
    matcher = NameMatcher(SourceNames(titles=(title,)))
    assert matcher.lines_worth_reading(f"One.\n\n{title}\n") == {0, 1, 2}
    assert [p.first for p in named_passages(f"One.\n\n{title}\n", matcher)] == [2]


def test_no_title_makes_the_quick_look_slow() -> None:
    """Titles of zeros and of signs that are no letters, and texts with long runs of what may stand between."""
    titles = ("0 " * 11 + "1", "007 0 kites of 0", "\u037a " * 4 + "kites")
    matcher = NameMatcher(SourceNames(titles=titles))
    for text in (
        "commit 1" + "0" * 100_000 + " is none",
        "0 " * 50_000,
        "\u03b9" + " " * 100_000 + "x",
        "kites" + " " * 100_000 + "x",
    ):
        t = time.monotonic()
        matcher.may_name(text)
        named_passages(text, matcher)
        assert time.monotonic() - t < 2


def test_the_quick_look_finds_a_number_an_address_and_a_path() -> None:
    """Their parts, in their order, on one line."""
    names = SourceNames(
        numbers=(("arxiv", "2611.01718"),),
        addresses=("example.org/a-b/c",),
        paths=("reference/Kites of Málaga/02-wind", "reference/\u0130zmir/03-sea"),
    )
    for said in (
        "see 2611.01718v2",
        "(https://www.example.org/A-B/c)",
        "docs/reference/Kites%20of%20M%C3%A1laga/02-wind.md",
        "docs/reference/%C4%B0zmir/03-sea.md",
    ):
        text = f"One.\n\nTwo.\n\n- {said}\n"
        assert NameMatcher(names).may_name(text)
        assert NameMatcher(names).lines_worth_reading(text) == {4}
    assert not NameMatcher(names).may_name("01718 and 2611\nexample.org\n02 kites")


def test_a_renamed_file_is_followed(repo: Path) -> None:
    body = "# Map\n\n" + "A line that stays.\n\n" * 20
    _commit(repo, "ki", _day(1), {"docs/old/first.md": f"{body}{HERS}\n"})
    _git(repo, "mv", "docs/old/first.md", "docs/old/second.md")
    _commit(repo, "cc", _day(2), {})
    (repo / "docs/research").mkdir()
    _git(repo, "mv", "docs/old/second.md", NOTE)
    _commit(repo, "cc", _day(3), {})
    _commit(repo, "cc", _day(4), {NOTE: f"{body}{HERS}\n\nCC's line.\n"})
    got = _ask(repo)
    assert (got["count"], got["oldest"]["named_on"]) == (1, _day(1))
    assert got["oldest"]["path"] == NOTE


def test_a_long_history_gives_the_days_git_log_gives(repo: Path) -> None:
    """A thousand commits to one file, imported in one go; the day by halving is `git log -S`'s."""
    stream: list[str] = []
    text = "# Ledger\n\n"
    for n in range(1000):
        text += f"Entry {n}.\n\n"
        if n == 417:
            text += f"{HERS}\n\n"
        data = text.encode()
        when = 1_780_000_000 + n * 3600
        who = f"Ki <{WHO['ki'][1]}> {when} +0000"
        stream.append(
            f"commit refs/heads/main\nauthor {who}\ncommitter {who}\ndata 1\nx\n"
            f"M 100644 inline {NOTE}\ndata {len(data)}\n{text}\n"
        )
    subprocess.run(
        ["git", "-C", str(repo), "fast-import", "--quiet"],
        input="".join(stream).encode(),
        check=True,
    )
    _git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    _git(repo, "reset", "-q", "--hard")
    by_log = _git(repo, "log", "-S", HERS, "--format=%at", "--", NOTE).split()
    got = _ask(repo)
    assert len(by_log) == 1
    assert got["oldest"]["named_on"] == _git(
        repo, "log", "-1", "--format=%ad", "--date=format-local:%Y-%m-%dT%H:%M:%SZ", "-S", HERS, "--", NOTE,
        env={"TZ": "UTC"},
    ).strip()  # fmt: skip
    assert got["count"] == 1


def test_a_file_with_windows_line_ends_is_dated(repo: Path) -> None:
    _git(repo, "config", "core.autocrlf", "false")
    (repo / NOTE).parent.mkdir(parents=True)
    (repo / NOTE).write_bytes(f"Open.\r\n\r\n{HERS}\r\n".encode())
    _commit(repo, "ki", _day(1), {})
    got = _ask(repo)
    assert (got["count"], got["partial"]) == (1, False)


def test_a_search_that_fails_is_no_answer(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n"})
    monkeypatch.setattr(
        GitWriteStrategy,
        "_read_until",
        lambda *a: "false" if a[3] == "rev-parse" else None,
    )
    with pytest.raises(RuntimeError, match="git rev-list"):
        _ask(repo)


def test_past_its_time_it_answers_partial(repo: Path) -> None:
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n"})
    got = _ask(repo, time_limit_s=0.0)
    assert (got["count"], got["partial"], got["oldest"]) == (0, True, None)
    assert got["git"] == "ok"


def test_what_is_not_committed_yet_is_not_there_yet(repo: Path) -> None:
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n"})
    (repo / NOTE).write_text(f"Open.\n\n{HERS} More.\n\nAnd 2611.01718 again.\n")
    got = _ask(repo)
    assert (got["count"], got["partial"], got["oldest"]["places"]) == (1, False, 1)
    assert got["oldest"]["text"] == HERS


def test_before_the_first_commit_there_is_nothing(repo: Path) -> None:
    _commit(repo, "ki", _day(2), {NOTE: f"Open.\n\n{HERS}\n"})
    assert _ask(repo, as_of=_day(1))["count"] == 0
    assert _ask(repo, as_of=_day(2))["count"] == 1


def test_as_of_is_the_day_a_commit_came_here(repo: Path, tmp_path: Path) -> None:
    """An older commit that a pull brings in during the turn wasn't there when it began."""
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n"})
    there = tmp_path / "there"
    when = {"GIT_COMMITTER_DATE": _day(3), "GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": "x"}  # fmt: skip
    _git(tmp_path, "clone", "-q", str(repo), str(there), env=when)
    _commit(repo, "ki", _day(2), {"docs/research/late.md": f"Open.\n\n{HERS}\n"})
    _git(there, "pull", "-q", "--ff-only", env={**when, "GIT_COMMITTER_DATE": _day(6)})
    assert _ask(there, as_of=_day(5))["count"] == 1
    assert _ask(there, as_of=_day(7))["count"] == 2


# ---------------------------------------------------------------------------
# Two branches are not one line
# ---------------------------------------------------------------------------

BASE = "# T\n\n" + "".join(f"para {i} stays\n\n" for i in range(20))


def _merge(repo: Path, who: str, when: str, *how: str) -> None:
    name, email = WHO[who]
    _git(
        repo, "-c", f"user.name={name}", "-c", f"user.email={email}",
        "merge", "-q", "--no-ff", "--no-edit", *how, "side",
        env={"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when},
    )  # fmt: skip


def _two_sided(repo: Path, side: str, main: str) -> str:
    """A passage by *side* on a branch, two edits elsewhere by *main*, merged by CC; return the text."""
    _commit(repo, main, _day(1), {NOTE: BASE})
    trunk = _git(repo, "branch", "--show-current").strip()
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, side, _day(2), {NOTE: f"{BASE}{HERS}\n"})
    _git(repo, "checkout", "-q", trunk)
    for k in (3, 4):
        _commit(repo, main, _day(k), {NOTE: BASE.replace("para 0", f"para 0.{k}")})
    _merge(repo, "cc", _day(5))
    return (repo / NOTE).read_text()


@pytest.mark.parametrize("later", ["ki", "cc", None])
def test_a_passage_from_a_merged_branch_is_never_the_other_sides(
    repo: Path, later: str | None
) -> None:
    text = _two_sided(repo, side="cc", main="ki")
    if later:
        _commit(repo, later, _day(6), {NOTE: text.replace("para 9", "para nine")})
    got = _ask(repo)
    # Whose it is can't be told past the merge, and the answer says that it is not whole.
    assert (got["count"], got["partial"]) == (0, True)


def test_her_own_passage_from_a_merged_branch_is_not_lost_in_silence(
    repo: Path,
) -> None:
    text = _two_sided(repo, side="ki", main="cc")
    _commit(repo, "cc", _day(6), {NOTE: text.replace("para 9", "para nine")})
    got = _ask(repo)
    assert (got["count"], got["partial"]) == (0, True)
    # What is written after the merge is dated as ever.
    _commit(repo, "ki", _day(7), {NOTE: f"{BASE}See 2611.01718, which I now have.\n"})
    got = _ask(repo)
    assert (got["count"], got["partial"]) == (1, False)
    assert got["oldest"]["named_on"] == _day(7)


def test_a_merge_that_leaves_the_note_as_one_side_had_it_is_followed(
    repo: Path,
) -> None:
    _commit(repo, "ki", _day(1), {NOTE: f"{BASE}{HERS}\n"})
    trunk = _git(repo, "branch", "--show-current").strip()
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, "cc", _day(2), {NOTE: f"{BASE}{HERS} And so on.\n"})
    _git(repo, "checkout", "-q", trunk)
    _commit(repo, "ki", _day(3), {"docs/research/other.md": "Another.\n"})
    _merge(repo, "cc", _day(4))
    got = _ask(repo)
    assert (got["count"], got["partial"]) == (1, False)
    assert got["oldest"]["named_on"] == _day(1)
    assert [(o["what"], o["at"]) for o in got["oldest"]["others"]] == [
        ("changed", _day(2))
    ]


def test_a_note_moved_in_from_outside_is_not_read_there(repo: Path) -> None:
    body = "# Map\n\n" + "A line that stays.\n\n" * 20
    for start in ("private/first.md", "docs/reference/first.md"):
        _commit(repo, "ki", _day(1), {start: f"{body}{HERS}\n"})
        (repo / NOTE).parent.mkdir(parents=True, exist_ok=True)
        _git(repo, "mv", start, NOTE)
        _commit(repo, "ki", _day(2), {})
        got = _ask(repo)
        assert (got["count"], got["partial"], got["oldest"]) == (0, True, None)
        _commit(repo, "ki", _day(3), {NOTE: None})


def test_a_commit_that_names_claude_says_so(repo: Path) -> None:
    text = f"Open.\n\n{HERS}\n"
    _commit(repo, "ki", _day(1), {NOTE: text})
    for n, message in ((2, "x"), (3, "x\n\nCo-Authored-By: Claude Opus 5.6 <n@a.com>")):  # fmt: skip
        (repo / NOTE).write_text(text.replace("little", "little" + "!" * n) + "\n")
        (repo / NOTE).write_text(text.replace("My own", f"My own {n}"))
        _git(
            repo, "-c", "user.name=Wren", "-c", "user.email=wren@example.com",
            "commit", "-qam", message,
            env={"GIT_AUTHOR_DATE": _day(n), "GIT_COMMITTER_DATE": _day(n)},
        )  # fmt: skip
    others = _ask(repo)["oldest"]["others"]
    assert [(o["author_email"], o["by_claude"], o["at"]) for o in others] == [
        ("wren@example.com", False, _day(2)),
        ("wren@example.com", True, _day(3)),
    ]


def test_items_nested_a_thousand_deep_cost_only_their_own_note(repo: Path) -> None:
    deep = "".join(f"{' ' * k}- a 2611.01718\n" for k in range(1100))
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n", "docs/a-deep.md": deep})
    got = _ask(repo)
    assert (got["count"], got["partial"], got["oldest"]["path"]) == (1, True, NOTE)


# ---------------------------------------------------------------------------
# The limit, and the processes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stuck", ["--is-shallow-repository", "rev-list", "grep", "log", "cat-file"]
)
def test_a_git_that_hangs_is_ended_at_the_limit(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stuck: str
) -> None:
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n"})
    real = shutil.which("git")
    pids = tmp_path / "pids"
    fake = tmp_path / "bin/git"
    fake.parent.mkdir()
    fake.write_text(
        f'#!/bin/sh\ncase " $* " in *" {stuck} "*) echo $$ >> "{pids}"; exec sleep 30;; esac\n'
        f'exec "{real}" "$@"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    t0 = time.monotonic()
    got = _ask(repo, time_limit_s=0.8)
    assert time.monotonic() - t0 < 2.5
    assert (got["count"], got["partial"]) == (0, True)
    started = [int(p) for p in pids.read_text().split()]
    assert started
    for pid in started:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_a_book_is_given_only_when_it_is_sure_that_no_note_names_the_chapter(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = "docs/reference/Kites"
    _commit(repo, "cc", _day(1), {f"{book}/01-one.md": "# 1", f"{book}/02-two.md": "#"})
    _commit(repo, "ki", _day(2), {NOTE: f"Open.\n\nSee {book}/ first.\n"})
    opened = f"{book}/01-one.md"
    assert _ask(repo, open_path=opened)["of"] == "book"
    real = notes_naming._notes_of
    monkeypatch.setattr(
        notes_naming,
        "_notes_of",
        lambda *a: (*real(*a)[:2], True),
    )
    got = _ask(repo, open_path=opened)
    assert (got["of"], got["count"], got["partial"]) == ("source", 0, True)


def test_a_link_on_the_shelf_to_a_file_elsewhere_is_not_read(repo: Path) -> None:
    title = "What the Tide Leaves Behind"
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{title}, to read.\n"})
    away = repo / "private.md"
    away.write_text(f"# {title}\n")
    shelf = repo / "docs/reference/Kites"
    shelf.mkdir(parents=True)
    (shelf / "one.md").symlink_to(away)
    assert _ask(repo, open_path="docs/reference/Kites/one.md")["count"] == 0
    (shelf / "two.md").write_text(f"# {title}\n")
    assert _ask(repo, open_path="docs/reference/Kites/two.md")["count"] == 1


def test_a_note_with_thousands_of_passages_stops_at_the_limit(repo: Path) -> None:
    items = "".join(f"- Item {n} on 2611.01718.\n" for n in range(8000))
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{items}"})
    _commit(repo, "ki", _day(2), {NOTE: f"Open.\n\n{items.replace('on', 'about')}"})
    t0 = time.monotonic()
    assert _ask(repo, time_limit_s=1.0)["partial"]
    assert time.monotonic() - t0 < 2.5


def test_a_shallow_clone_and_no_repository_answer_no_git(
    repo: Path, tmp_path: Path
) -> None:
    for n in (1, 2):
        _commit(repo, "ki", _day(n), {NOTE: f"Open {n}.\n\n{HERS}\n"})
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))
    for where in (shallow, tmp_path):
        got = _ask(where)
        assert (got["git"], got["count"], got["oldest"]) == ("no_git", 0, None)


def test_a_shelf_files_name_and_folder_stand_alone_only_when_no_other_has_them(
    repo: Path,
) -> None:
    alone = "docs/reference/Paper Kites in Winter - Orrin/orrin-2026.md"
    twice = "chapter-01-on-the-making-of-kites.md"
    files: dict[str, str | None] = {
        alone: "No heading.\n",
        "docs/reference/Paper Kites in Winter - Orrin/00-index.md": "# Index\n",
        f"docs/reference/One/{twice}": "x\n",
        f"docs/reference/Two/{twice}": "x\n",
        NOTE: "Open.\n\nI read *Paper Kites in Winter* (Orrin).\n\nAnd chapter 1, on the making of kites.\n",
    }
    _commit(repo, "lin", _day(1), files)
    none = SourceNames()
    got = _ask(repo, "lin", open_path=alone, names=none)
    assert (got["count"], got["matched"]) == (1, ["path"])
    assert got["oldest"]["text"] == "I read *Paper Kites in Winter* (Orrin)."
    assert (
        _ask(repo, "lin", open_path=f"reference/One/{twice}", names=none)["count"] == 0
    )
    # A file that isn't there is still looked for by its path and name.
    gone = "docs/reference/Three/chapter-01-on-the-making-of-paper-kites.md"
    assert _ask(repo, "lin", open_path=gone, names=none)["git"] == "ok"
    # Nothing outside the shelf has names here.
    assert _ask(repo, "lin", open_path=NOTE, names=ARXIV)["count"] == 0
    up = "docs/reference/../research/map.md"
    assert _ask(repo, "lin", open_path=up, names=none)["count"] == 0


# ---------------------------------------------------------------------------
# The tool, on the wire
# ---------------------------------------------------------------------------


@pytest.fixture
def _tool_env(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _commit(repo, "ki", _day(1), {NOTE: f"Open.\n\n{HERS}\n"})
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text(
        "mappings:\n"
        + "".join(
            f"  - participant_id: {who}\n    git_name: {WHO[who][0]}\n"
            f"    git_email: {WHO[who][1]}\n"
            for who in ("ki", "lin")
        )
    )
    monkeypatch.setenv("MARKDOWN_VAULT_MCP_SOURCE_DIR", str(repo))
    monkeypatch.setenv("MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING", str(mapping))
    for var in (
        "MARKDOWN_VAULT_MCP_READ_ONLY",
        "MARKDOWN_VAULT_MCP_INDEX_PATH",
        "MARKDOWN_VAULT_MCP_EMBEDDINGS_PATH",
        "MARKDOWN_VAULT_MCP_STATE_PATH",
        "MARKDOWN_VAULT_MCP_EXCLUDE",
        "MARKDOWN_VAULT_MCP_WRITE_PREFIX",
        "MARKDOWN_VAULT_MCP_BEARER_TOKEN",
        "MARKDOWN_VAULT_MCP_AUTH_MODE",
    ):
        monkeypatch.delenv(var, raising=False)


ASK = {
    "author": "ki:partner",
    "quote_chars": 600,
    "open_path": None,
    "numbers": [{"kind": "arxiv", "value": "2611.01718"}],
    "addresses": [],
    "titles": [],
    "as_of": None,
}


@pytest.mark.usefixtures("_tool_env")
class TestTool:
    async def test_the_wire_contract_the_daemon_parses(self) -> None:
        async with Client(make_server()) as client:
            result = await client.call_tool("notes_naming", ASK)
            lin = await client.call_tool("notes_naming", {**ASK, "author": "lin"})
        body = json.loads("".join(b.text for b in result.content if hasattr(b, "text")))
        assert body == {
            "of": "source",
            "count": 1,
            "partial": False,
            "matched": ["arxiv"],
            "oldest": {
                "path": NOTE,
                "place": "passage",
                "text": HERS,
                "chars": len(HERS),
                "places": 1,
                "named_on": _day(1),
                "changed_on": None,
                "others": [],
            },
            "latest": None,
            "git": "ok",
        }
        assert lin.structured_content is not None
        assert lin.structured_content["count"] == 0

    async def test_what_it_refuses(self) -> None:
        async with Client(make_server()) as client:
            for bad, says in (
                ({"quote_chars": 3}, "quote_chars"),
                ({"author": "wren"}, "no git email"),
                ({"numbers": [{"kind": "isbn", "value": "1"}]}, "kind"),
                ({"numbers": [{"kind": "doi", "value": "-"}]}, "kind"),
                ({"titles": ["A title of four words"] * 21}, "at most 20"),
                ({"titles": ["a " * 1001]}, "2000 characters"),
                ({"addresses": ["a.example/\x00"]}, "control"),
                ({"open_path": "docs/reference/\x00.md"}, "control"),
                ({"as_of": "yesterday"}, "as_of"),
            ):
                with pytest.raises(ToolError, match=says):
                    await client.call_tool("notes_naming", {**ASK, **bad})

    async def test_who_else_is_given_as_a_person_and_never_as_an_address(
        self, repo: Path
    ) -> None:
        for n, who in ((2, "lin"), (3, "cc")):
            _commit(repo, who, _day(n), {NOTE: f"Open.\n\n{HERS} Changed {n}.\n"})
        async with Client(make_server()) as client:
            result = await client.call_tool("notes_naming", ASK)
        assert result.structured_content is not None
        assert result.structured_content["oldest"]["others"] == [
            {"author": "lin", "claude": False, "what": "changed", "at": _day(2)},
            {"author": None, "claude": True, "what": "changed", "at": _day(3)},
        ]
        assert "@" not in str(result.structured_content)

    async def test_one_lookup_at_a_time_and_the_wait_is_within_the_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("markdown_vault_mcp.notes_naming.TIME_LIMIT_S", 0.5)
        running: list[int] = [0, 0]
        limits: list[float] = []

        def slow(_self: Collection, **ask: Any) -> dict[str, Any]:
            running[0] += 1
            running[1] = max(running)
            limits.append(ask["time_limit_s"])
            time.sleep(0.3)
            running[0] -= 1
            return {"count": 0, "partial": False, "oldest": None, "latest": None}

        monkeypatch.setattr(Collection, "notes_naming", slow)
        async with Client(make_server()) as client:
            t0 = time.monotonic()
            got = await asyncio.gather(
                *(client.call_tool("notes_naming", ASK) for _ in range(5))
            )
            took = time.monotonic() - t0
        assert running[1] == 1
        assert took < 1.2
        assert len(limits) == 2  # the third was still waiting when its time was up
        assert limits[1] < 0.25
        partial = [r.structured_content["partial"] for r in got]  # type: ignore[index]
        assert sorted(partial) == [False, False, True, True, True]

    async def test_listed_read_only_and_said_to_be_a_daemon_read(self) -> None:
        async with Client(make_server()) as client:
            tools = {t.name: t for t in await client.list_tools()}
        tool = tools["notes_naming"]
        assert tool.annotations is not None
        assert tool.annotations.readOnlyHint is True
        assert (tool.description or "").startswith(
            "A daemon read for the Agora source line"
        )
        assert sorted(tool.inputSchema["properties"]) == sorted(ASK)
