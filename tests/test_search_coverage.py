"""A zero-hit search says what the index covers (Agora Plan 321, AGO-954)."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

from markdown_vault_mcp import fts_index
from markdown_vault_mcp.collection import Collection
from tests.conftest import MockEmbeddingProvider

if TYPE_CHECKING:
    from pathlib import Path

NONSENSE = "qqzzxv"


def _vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "docs" / "design" / "sub").mkdir(parents=True)
    (vault / "docs" / "plans").mkdir(parents=True)
    (vault / "docs" / "design" / "a.md").write_text("# A\n\nalpha text\n")
    (vault / "docs" / "design" / "sub" / "b.md").write_text("# B\n\nbeta text\n")
    (vault / "docs" / "plans" / "p.md").write_text("# P\n\nplan text\n")
    (vault / "root.md").write_text("# Root\n\nroot text\n")
    return vault


def _col(vault: Path, **kw) -> Collection:
    col = Collection(source_dir=vault, **kw)
    col.build_index()
    return col


def test_search_with_hits_is_unchanged(tmp_path):
    """A hit is the plain result list, never the coverage object."""
    col = _col(_vault(tmp_path))
    assert col.search("alpha", folder="docs/design")
    assert col.search_coverage(query="alpha", folder="docs/design", mode="keyword")[
        "coverage"
    ]


def test_coverage_counts_indexed_documents_in_folder(tmp_path):
    """documents_indexed counts the folder and its sub-folders, not its siblings."""
    col = _col(_vault(tmp_path))
    cov = col.search_coverage(query=NONSENSE, folder="docs/design", mode="keyword")
    assert cov["coverage"]["folder"] == "docs/design"
    assert cov["coverage"]["documents_indexed"] == 2
    assert cov["coverage"]["files_on_disk"] == 2
    assert cov["coverage"]["on_disk_not_indexed"] == 0
    assert cov["coverage"]["changed_on_disk_since_indexed"] == 0
    assert cov["note"].startswith(
        "No match in 2 indexed documents under docs/design (newest indexed "
    )
    assert "not absence" not in cov["note"]
    whole = col.search_coverage(query=NONSENSE, folder=None, mode="keyword")["coverage"]
    assert whole["documents_indexed"] == 4 and whole["files_on_disk"] == 4
    root = col.search_coverage(query=NONSENSE, folder="", mode="keyword")["coverage"]
    assert root["documents_indexed"] == 1 and root["files_on_disk"] == 1


def test_coverage_reports_newest_indexed_at(tmp_path, monkeypatch):
    """After an upsert, newest_indexed_at is the upsert's time."""
    vault = _vault(tmp_path)
    col = _col(vault, read_only=False)
    monkeypatch.setattr(fts_index, "_index_clock", lambda: 1_900_000_000.0)
    col.write("docs/design/new.md", "# New\n\nnew text\n")
    cov = col.search_coverage(query=NONSENSE, folder="docs/design", mode="keyword")[
        "coverage"
    ]
    assert cov["newest_indexed_at"] == "2030-03-17T17:46:40Z"
    assert cov["documents_indexed"] == 3


def test_file_on_disk_not_in_index_is_named(tmp_path):
    """A file written straight to disk, not indexed, is counted and named, and the miss is not absence."""
    vault = _vault(tmp_path)
    col = _col(vault)
    (vault / "docs" / "design" / "new-note.md").write_text("# N\n\nunindexed\n")
    cov = col.search_coverage(query=NONSENSE, folder="docs/design", mode="keyword")
    assert cov["coverage"]["on_disk_not_indexed"] == 1
    assert cov["coverage"]["on_disk_not_indexed_paths"] == ["docs/design/new-note.md"]
    assert cov["coverage"]["files_on_disk"] == 3
    assert "1 file on disk under docs/design is not in the index" in cov["note"]
    assert "a miss there is not absence" in cov["note"]


def test_excluded_file_is_not_counted_as_unindexed(tmp_path):
    """A file under an exclude_patterns glob is in neither count."""
    vault = _vault(tmp_path)
    (vault / "docs" / "design" / "_drafts").mkdir()
    (vault / "docs" / "design" / "_drafts" / "d.md").write_text("# D\n\ndraft\n")
    col = _col(vault, exclude_patterns=["**/_drafts/**"])
    cov = col.search_coverage(query=NONSENSE, folder="docs/design", mode="keyword")[
        "coverage"
    ]
    assert cov["files_on_disk"] == 2
    assert cov["documents_indexed"] == 2
    assert cov["on_disk_not_indexed"] == 0


def test_file_changed_since_indexed_is_counted(tmp_path):
    """An indexed file rewritten on disk with a later mtime is counted; one only touched is not."""
    vault = _vault(tmp_path)
    col = _col(vault)
    later = time.time() + 60
    a = vault / "docs" / "design" / "a.md"
    a.write_text("# A\n\nalpha text, rewritten\n")
    os.utime(a, (later, later))
    b = vault / "docs" / "design" / "sub" / "b.md"
    os.utime(b, (later, later))  # same bytes: not a change
    cov = col.search_coverage(query=NONSENSE, folder="docs/design", mode="keyword")
    assert cov["coverage"]["changed_on_disk_since_indexed"] == 1
    assert cov["coverage"]["on_disk_not_indexed"] == 0
    assert "changed on disk since it was indexed" in cov["note"]
    assert "a miss there is not absence" in cov["note"]


def test_unindexed_paths_capped_at_five(tmp_path):
    """Seven unindexed files: seven counted, five named."""
    vault = _vault(tmp_path)
    col = _col(vault)
    for i in range(7):
        (vault / "docs" / "plans" / f"n{i}.md").write_text(f"# N{i}\n\nx\n")
    cov = col.search_coverage(query=NONSENSE, folder="docs/plans", mode="keyword")[
        "coverage"
    ]
    assert cov["on_disk_not_indexed"] == 7
    assert len(cov["on_disk_not_indexed_paths"]) == 5


def test_unknown_folder_says_so(tmp_path):
    """A folder in neither the index nor the disk gives zeros and points at list_folders."""
    col = _col(_vault(tmp_path))
    cov = col.search_coverage(query=NONSENSE, folder="docs/nope", mode="keyword")
    assert cov["coverage"]["documents_indexed"] == 0
    assert cov["coverage"]["files_on_disk"] == 0
    assert (
        cov["note"]
        == "No folder docs/nope in the index or on disk; list_folders names the folders."
    )


def test_folder_outside_the_vault_walks_no_disk(tmp_path):
    """A folder that climbs out of the vault is never walked."""
    (tmp_path / "outside.md").write_text("# O\n\nx\n")
    col = _col(_vault(tmp_path))
    cov = col.search_coverage(query=NONSENSE, folder="..", mode="keyword")["coverage"]
    assert cov["files_on_disk"] == 0
    assert cov["on_disk_not_indexed_paths"] == []


def test_keyword_clause_only_for_several_terms(tmp_path):
    """The every-word clause appears in keyword mode with two or more terms."""
    col = _col(_vault(tmp_path))
    two = col.search_coverage(query="alpha qqzzxv", folder=None, mode="keyword")["note"]
    one = col.search_coverage(query=NONSENSE, folder=None, mode="keyword")["note"]
    assert "Keyword mode needs every word of the query in one section." in two
    assert "every word" not in one


def test_semantic_miss_reports_embeddings_state(tmp_path):
    """In semantic mode with no vectors built, the coverage and note say so; keyword mode has null embeddings."""
    vault = _vault(tmp_path)
    col = _col(
        vault,
        embedding_provider=MockEmbeddingProvider(),
        embeddings_path=tmp_path / "vec",
    )
    assert col.search(NONSENSE, mode="semantic") == []
    cov = col.search_coverage(query=NONSENSE, folder=None, mode="semantic")
    assert cov["coverage"]["embeddings"]["chunk_count"] == 0
    assert "no embeddings are built" in cov["note"]
    assert (
        col.search_coverage(query=NONSENSE, folder=None, mode="keyword")["coverage"][
            "embeddings"
        ]
        is None
    )
