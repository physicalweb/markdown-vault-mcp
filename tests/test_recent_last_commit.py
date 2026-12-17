"""get_recent's two dates (Agora AGO-379).

``modified_at`` is the file time on the server's copy: when a checkout or a
pull wrote the file.  ``last_commit_at`` is when the file's text last changed
in git.  These tests hold that the second is the commit's time, not the
copy's, and that git's silences come back as ``None``, never as a wrong date.
"""

from __future__ import annotations

import calendar
import json
import os
import subprocess
import time
from typing import TYPE_CHECKING

import pytest
from fastmcp import Client

from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.git import GitWriteStrategy
from markdown_vault_mcp.server import make_server

if TYPE_CHECKING:
    from pathlib import Path

WHO = ("Ki", "ki@example.com")


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **(env or {})},
    ).stdout


def _commit(repo: Path, when: str, message: str) -> str:
    _git(repo, "add", "-A")
    _git(
        repo,
        "-c",
        f"user.name={WHO[0]}",
        "-c",
        f"user.email={WHO[1]}",
        "commit",
        "-q",
        "-m",
        message,
        env={"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when},
    )
    return _git(repo, "rev-parse", "HEAD").strip()


def _ts(iso: str) -> float:
    return float(calendar.timegm(time.strptime(iso, "%Y-%m-%dT%H:%M:%SZ")))


OLD = "2026-01-05T10:00:00Z"
MID = "2026-06-01T10:00:00Z"
NEW = "2026-11-20T10:00:00Z"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo whose collection is its docs/ folder, as on the Agora server."""
    r = tmp_path / "repo"
    (r / "docs" / "notes").mkdir(parents=True)
    _git(r, "init", "-q")
    (r / "docs" / "notes" / "old.md").write_text("# Old\n\nWritten early.\n")
    (r / "docs" / "notes" / "edited.md").write_text("# Edited\n\nFirst.\n")
    (r / "README.md").write_text("outside the collection\n")
    _commit(r, OLD, "c1")
    (r / "docs" / "notes" / "edited.md").write_text("# Edited\n\nSecond.\n")
    _commit(r, MID, "c2")
    (r / "docs" / "notes" / "edited.md").write_text("# Edited\n\nThird.\n")
    (r / "docs" / "notes" / "fresh name.md").write_text("# Fresh\n\nNew.\n")
    _commit(r, NEW, "c3")
    return r


def _col(source: Path) -> Collection:
    return Collection(source_dir=source, git_strategy=GitWriteStrategy())


class TestCollection:
    def test_each_file_gets_its_own_last_commit_not_the_copys_time(
        self, repo: Path
    ) -> None:
        times = _col(repo / "docs").last_commit_times(
            ["notes/old.md", "notes/edited.md", "notes/fresh name.md"]
        )
        assert times == {
            "notes/old.md": _ts(OLD),
            "notes/edited.md": _ts(NEW),
            "notes/fresh name.md": _ts(NEW),
        }

    def test_an_uncommitted_file_is_none_and_does_not_stop_the_others(
        self, repo: Path
    ) -> None:
        (repo / "docs" / "notes" / "draft.md").write_text("# Draft\n")
        times = _col(repo / "docs").last_commit_times(
            ["notes/draft.md", "notes/old.md"]
        )
        assert times == {"notes/draft.md": None, "notes/old.md": _ts(OLD)}

    def test_a_local_edit_not_yet_committed_keeps_the_last_commits_time(
        self, repo: Path
    ) -> None:
        (repo / "docs" / "notes" / "old.md").write_text("# Old\n\nTouched.\n")
        times = _col(repo / "docs").last_commit_times(["notes/old.md"])
        assert times == {"notes/old.md": _ts(OLD)}

    def test_a_shallow_clones_boundary_date_is_not_given_as_the_files(
        self, repo: Path, tmp_path: Path
    ) -> None:
        clone = tmp_path / "clone"
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(clone)],
            check=True,
            capture_output=True,
        )
        times = _col(clone / "docs").last_commit_times(
            ["notes/old.md", "notes/edited.md"]
        )
        # Both files sit in the one boundary commit, which stands for every older
        # change: old.md's text dates from OLD, so NEW would be wrong for it.
        assert times == {"notes/old.md": None, "notes/edited.md": None}

    def test_names_git_would_quote_are_still_found(self, repo: Path) -> None:
        names = ['q"uote.md', "b\\sl.md", "t\tab.md", "ünï cödé.md"]
        for n in names:
            (repo / "docs" / "notes" / n).write_text("# Odd\n")
        _commit(repo, MID, "odd names")
        times = _col(repo / "docs").last_commit_times(
            [f"notes/{n}" for n in names] + ["notes/old.md"]
        )
        assert times == {
            **{f"notes/{n}": _ts(MID) for n in names},
            "notes/old.md": _ts(OLD),
        }

    def test_without_git_every_file_is_none(self, tmp_path: Path) -> None:
        v = tmp_path / "plain"
        v.mkdir()
        (v / "a.md").write_text("# A\n")
        assert _col(v).last_commit_times(["a.md"]) == {"a.md": None}
        assert Collection(source_dir=v).last_commit_times(["a.md"]) == {"a.md": None}

    def test_no_paths_is_an_empty_answer(self, repo: Path) -> None:
        assert _col(repo / "docs").last_commit_times([]) == {}


class TestTool:
    @pytest.fixture
    def _env(self, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MARKDOWN_VAULT_MCP_SOURCE_DIR", str(repo / "docs"))
        for var in (
            "MARKDOWN_VAULT_MCP_READ_ONLY",
            "MARKDOWN_VAULT_MCP_INDEX_PATH",
            "MARKDOWN_VAULT_MCP_EMBEDDINGS_PATH",
            "MARKDOWN_VAULT_MCP_STATE_PATH",
            "MARKDOWN_VAULT_MCP_EXCLUDE",
            "MARKDOWN_VAULT_MCP_WRITE_PREFIX",
            "MARKDOWN_VAULT_MCP_BEARER_TOKEN",
            "MARKDOWN_VAULT_MCP_AUTH_MODE",
            "MARKDOWN_VAULT_MCP_GIT_REPO_URL",
            "MARKDOWN_VAULT_MCP_GIT_TOKEN",
        ):
            monkeypatch.delenv(var, raising=False)

    @pytest.mark.usefixtures("_env")
    async def test_every_note_carries_both_dates(self, repo: Path) -> None:
        # The copy's file times say nothing about authorship: make old.md the
        # newest file on disk, as a fresh checkout or pull can.
        os.utime(repo / "docs" / "notes" / "old.md")
        server = make_server()
        async with Client(server) as client:
            result = await client.call_tool("get_recent", {"limit": 10})
        body = json.loads("".join(b.text for b in result.content if hasattr(b, "text")))
        by_path = {d["path"]: d for d in body}
        assert set(by_path) == {
            "notes/old.md",
            "notes/edited.md",
            "notes/fresh name.md",
        }
        for d in body:
            assert set(d) == {
                "path",
                "title",
                "folder",
                "frontmatter",
                "modified_at",
                "last_commit_at",
                "kind",
            }
        assert body[0]["path"] == "notes/old.md"
        assert by_path["notes/old.md"]["last_commit_at"] == _ts(OLD)
        assert by_path["notes/edited.md"]["last_commit_at"] == _ts(NEW)
        mtimes = [d["modified_at"] for d in body]
        assert mtimes == sorted(mtimes, reverse=True)

    @pytest.mark.usefixtures("_env")
    async def test_the_description_says_which_question_each_date_answers(
        self,
    ) -> None:
        server = make_server()
        async with Client(server) as client:
            tools = {t.name: t for t in await client.list_tools()}
        desc = tools["get_recent"].description or ""
        assert "modified_at" in desc
        assert "last_commit_at" in desc
        assert "not when its text was" in desc
