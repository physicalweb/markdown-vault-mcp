"""A file whose real path is outside the vault is never read, listed, indexed or found (AGO-1098)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from markdown_vault_mcp._server_prompts import _load_user_prompt_defs
from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.scanner import parse_note, scan_directory
from markdown_vault_mcp.tracker import ChangeTracker

OUTSIDE = ["out_dir/secret.md", "out_file.md"]
INSIDE = {"home.md", "real/note.md", "in_file.md"}
if sys.version_info >= (3, 13):  # folder links are walked from 3.13
    INSIDE |= {"in_dir/note.md"}


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    """A vault with links to a folder and a file, each once inside and once outside it.

    The outside folder's name starts with the vault's, so a string-prefix check would pass it.
    """
    outside = tmp_path / "vault-private"
    outside.mkdir()
    (outside / "secret.md").write_text(
        "# Secret\n\nxylophone\n\n## Part\n\nxylophone\n"
    )
    (outside / "secret.png").write_bytes(b"png")
    root = tmp_path / "vault"
    (root / "real").mkdir(parents=True)
    (root / "home.md").write_text("# Home\n\nhello\n")
    (root / "real" / "note.md").write_text("# Note\n\nmarimba\n")
    (root / "real" / "pic.png").write_bytes(b"png")
    try:
        (root / "out_dir").symlink_to(outside, target_is_directory=True)
        (root / "out_file.md").symlink_to(outside / "secret.md")
        (root / "out_pic.png").symlink_to(outside / "secret.png")
        (root / "in_dir").symlink_to(root / "real", target_is_directory=True)
        (root / "in_file.md").symlink_to(root / "real" / "note.md")
        (root / "in_pic.png").symlink_to(root / "real" / "pic.png")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not supported here: {exc}")
    return root


def _collection(vault: Path, tmp_path: Path, provider=None, **kw) -> Collection:
    if provider is not None:
        kw |= {"embedding_provider": provider, "embeddings_path": tmp_path / "emb"}
    return Collection(source_dir=vault, state_path=tmp_path / "state.json", **kw)


def _paths(items) -> set[str]:
    return {i.path for i in items}


def _hold_secret(col: Collection, vault: Path, path: str = OUTSIDE[0]) -> None:
    """Put the outside note in *col*'s index (and live vectors), as a release before AGO-1098 did."""
    target = (vault / "out_dir").resolve()
    note = parse_note(target / "secret.md", target)
    note.path = path
    col._fts.upsert_note(note)
    if col._vectors is not None:
        for c in note.chunks:
            meta = {"path": path, "title": note.title, "folder": "out_dir"}
            meta |= {"heading": c.heading, "content": c.content, "start_line": 0}
            col._vectors.add([c.content], [meta])


def test_scan_and_tracker_skip_links_that_leave_the_vault(vault, tmp_path) -> None:
    assert _paths(scan_directory(vault)) == INSIDE
    changes = ChangeTracker(tmp_path / "s.json").detect_changes(vault)
    assert set(changes.added) == INSIDE


@pytest.mark.parametrize("path", OUTSIDE)
def test_parse_note_refuses_and_reads_nothing(vault, path) -> None:
    with pytest.raises(PermissionError, match="outside the vault"):
        parse_note(vault / path, vault)


def test_list_and_keyword_search(vault, tmp_path) -> None:
    col = _collection(vault, tmp_path)
    col.build_index()
    listed = _paths(col.list(include_attachments=True))
    assert listed >= INSIDE | {"real/pic.png", "in_pic.png"}
    assert not {p for p in listed if p.startswith("out_")}
    assert col.search("xylophone") == []
    assert "in_file.md" in _paths(col.search("marimba"))


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_vector_search(vault, tmp_path, mock_provider, mode) -> None:
    col = _collection(vault, tmp_path, mock_provider)
    col.build_index()
    col.build_embeddings()
    hits = _paths(col.search("xylophone", mode=mode, limit=50))
    assert hits
    assert hits <= INSIDE


def test_vectors_saved_by_an_older_release_are_not_served(
    vault, tmp_path, mock_provider
) -> None:
    col = _collection(vault, tmp_path, mock_provider)
    col.build_index()
    col.build_embeddings()
    _hold_secret(col, vault)
    for mode in ("semantic", "hybrid"):
        hits = _paths(col.search("marimba", mode=mode, limit=50))
        assert hits
        assert hits <= INSIDE
    similar = _paths(col.get_similar("home.md", limit=50))
    assert similar
    assert similar <= INSIDE


def test_coverage_counts_only_files_inside(vault, tmp_path) -> None:
    col = _collection(vault, tmp_path)
    col.build_index()
    assert set(col._disk_files(None)) == INSIDE
    assert col._disk_files("out_dir") == []


@pytest.mark.parametrize("path", OUTSIDE)
def test_every_read_is_refused_even_when_indexed(vault, tmp_path, path) -> None:
    col = _collection(vault, tmp_path)
    col.build_index()
    _hold_secret(col, vault, path)
    assert col.read(path) is None
    with pytest.raises(ValueError, match="not found"):
        col.read(path, section="Secret")
    with pytest.raises(ValueError, match="traversal"):
        col.get_toc(path)
    with pytest.raises(ValueError, match="traversal"):
        col.read_attachment("out_pic.png")


def test_reads_through_links_inside_still_work(vault, tmp_path) -> None:
    col = _collection(vault, tmp_path)
    col.build_index()
    assert "marimba" in col.read("in_file.md").content
    assert "marimba" in col.read("in_dir/note.md").content
    assert "marimba" in col.read("in_file.md", section="Note").content


def test_a_vault_root_that_is_itself_a_link_is_indexed(vault, tmp_path) -> None:
    link = tmp_path / "link"
    link.symlink_to(vault, target_is_directory=True)
    assert _paths(scan_directory(link)) == INSIDE


def test_reindex_drops_a_folder_replaced_by_a_link_outside(vault, tmp_path) -> None:
    (vault / "sub").mkdir()
    (vault / "sub" / "secret.md").write_text("# Old\n\nbassoon\n")
    col = _collection(vault, tmp_path)
    col.build_index()
    assert _paths(col.search("bassoon")) == {"sub/secret.md"}
    (vault / "sub" / "secret.md").unlink()
    (vault / "sub").rmdir()
    (vault / "sub").symlink_to((vault / "out_dir").resolve(), target_is_directory=True)
    col.reindex()
    assert col.search("bassoon") == []
    assert col.search("xylophone") == []


def test_build_purges_rows_an_older_release_indexed(vault, tmp_path) -> None:
    """A persistent index, with no exclude patterns set, loses them at the next start."""
    db = tmp_path / "index.db"
    old = _collection(vault, tmp_path, index_path=db)
    old.build_index()
    _hold_secret(old, vault)
    assert "out_dir/secret.md" in _paths(old.search("xylophone"))
    old.close()
    col = _collection(vault, tmp_path, index_path=db)
    col.build_index()
    assert col.search("xylophone") == []
    assert _paths(col.list()) == INSIDE


def test_moving_a_folder_holding_a_link_outside(vault, tmp_path) -> None:
    (vault / "real" / "leak.md").symlink_to((vault / "out_file.md").resolve())
    col = _collection(vault, tmp_path, read_only=False)
    col.build_index()
    col.rename("real", "moved")
    assert "moved/note.md" in _paths(col.list())
    assert col.search("xylophone") == []


def test_a_prompts_folder_in_the_vault_is_confined(vault) -> None:
    prompts = vault / "prompts"
    prompts.mkdir()
    (prompts / "ok.md").symlink_to(vault / "home.md")
    (prompts / "leak.md").symlink_to((vault / "out_file.md").resolve())
    assert set(_load_user_prompt_defs(str(prompts), vault)) == {"ok"}
    assert _load_user_prompt_defs(str(vault / "out_dir"), vault) == {}
    # A folder the operator put outside the vault still loads.
    away = (vault / "out_dir").resolve()
    assert set(_load_user_prompt_defs(str(away), vault)) == {"secret"}


def test_a_path_that_cannot_be_resolved_is_not_inside(vault) -> None:
    from markdown_vault_mcp.utils.fs import is_inside_vault

    assert not is_inside_vault(Path("/elsewhere/x.md"), vault)
    assert not is_inside_vault(vault / "nul\0.md", vault)
    assert is_inside_vault(vault / "not_there_yet.md", vault)


def test_rows_whose_outside_link_was_removed_are_purged(vault, tmp_path) -> None:
    """A removed link's path resolves inside the vault, so "outside" alone misses it."""
    db = tmp_path / "index.db"
    old = _collection(vault, tmp_path, index_path=db)
    old.build_index()
    _hold_secret(old, vault)
    old.close()
    (vault / "out_dir").unlink()
    col = _collection(vault, tmp_path, index_path=db)
    col.build_index()
    assert col.search("xylophone") == []
    assert _paths(col.list()) == INSIDE


def test_vectors_whose_outside_link_was_removed_are_not_served(
    vault, tmp_path, mock_provider
) -> None:
    col = _collection(vault, tmp_path, mock_provider)
    col.build_index()
    col.build_embeddings()
    _hold_secret(col, vault)
    (vault / "out_dir").unlink()
    for mode in ("semantic", "hybrid"):
        hits = _paths(col.search("marimba", mode=mode, limit=50))
        assert hits
        assert hits <= INSIDE
    assert _paths(col.get_similar("home.md", limit=50)) <= INSIDE


def test_a_note_recreated_during_the_scan_keeps_its_row(
    vault, tmp_path, monkeypatch
) -> None:
    """The scan missed it, but its file is there when the purge looks."""
    from markdown_vault_mcp.managers import index

    db = tmp_path / "index.db"
    old = _collection(vault, tmp_path, index_path=db)
    old.build_index()
    old.close()
    real_scan = index.scan_directory

    def scan_without_home(*a, **kw):
        return (n for n in real_scan(*a, **kw) if n.path != "home.md")

    monkeypatch.setattr(index, "scan_directory", scan_without_home)
    col = _collection(vault, tmp_path, index_path=db)
    col.build_index()
    assert "home.md" in _paths(col.list())


@pytest.mark.parametrize("patterns", [None, ["drafts/**"]])
def test_a_purge_does_not_read_the_vector_index_at_startup(
    vault, tmp_path, mock_provider, patterns
) -> None:
    """An unreadable vector file does not end the start (AGO-932); the vectors go at the flush."""
    db = tmp_path / "index.db"
    old = _collection(vault, tmp_path, mock_provider, index_path=db)
    old.build_index()
    old.build_embeddings()
    _hold_secret(old, vault)
    old._vectors.save(tmp_path / "emb")
    old.close()
    saved = (tmp_path / "emb.npz").read_bytes()

    (tmp_path / "emb.npz").write_bytes(b"not an array")
    col = _collection(
        vault, tmp_path, mock_provider, index_path=db, exclude_patterns=patterns
    )
    col.build_index()
    assert col.search("xylophone") == []

    (tmp_path / "emb.npz").write_bytes(saved)
    col._index_mgr.flush_dirty_embeddings()
    held = {m["path"] for m in col._vectors._metadata}
    assert "home.md" in held
    assert held <= INSIDE
    assert b"xylophone" not in (tmp_path / "emb.npz").read_bytes()


def test_prompts_are_confined_however_the_root_is_spelled(vault, tmp_path) -> None:
    """SOURCE_DIR is a link and PROMPTS_FOLDER its real path, and the reverse."""
    prompts = vault / "prompts"
    prompts.mkdir()
    (prompts / "leak.md").symlink_to((vault / "out_file.md").resolve())
    link = tmp_path / "link"
    link.symlink_to(vault, target_is_directory=True)
    for root, seen in ((link, vault), (vault, link)):
        assert _load_user_prompt_defs(str(seen / "prompts"), root) == {}
        assert _load_user_prompt_defs(str(seen / "out_dir"), root) == {}


def test_a_note_reads_under_a_vault_root_that_is_a_link(vault, tmp_path) -> None:
    link = tmp_path / "link"
    link.symlink_to(vault, target_is_directory=True)
    col = _collection(link, tmp_path)
    col.build_index()
    assert "hello" in col.read("home.md").content
