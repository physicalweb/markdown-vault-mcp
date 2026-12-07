"""The saved vectors survive a restart, a crash and an absent vault (AGO-1046)."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.managers import index as index_module
from markdown_vault_mcp.vector_index import (
    VectorIndex,
    VectorIndexCompatibilityError,
    sweep_stale_temps,
)
from tests.conftest import MockEmbeddingProvider


class _Provider(MockEmbeddingProvider):
    """Records what it embeds; can fail after N calls, or wait at a gate."""

    recommended_batch_size = 4  # a plain attribute: tests set it

    def __init__(self) -> None:
        super().__init__()
        self.embedded: list[str] = []
        self.fail_after: int | None = None
        self.gate: threading.Event | None = None
        self.entered = threading.Event()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10), "test gate never opened"
        if self.fail_after is not None:
            if self.fail_after == 0:
                raise RuntimeError("provider down")
            self.fail_after -= 1
        self.embedded.extend(texts)
        return super().embed(texts)


def _wait_for(pred, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


@pytest.fixture()
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    root.mkdir()
    for i in range(6):
        (root / f"n{i}.md").write_text(f"# Note {i}\n\nBody number {i}.\n")
    return root


@pytest.fixture()
def snapshot(tmp_path: Path) -> Path:
    (tmp_path / "vectors").mkdir()
    return tmp_path / "vectors" / "embeddings.npz"


def _collection(vault: Path, snapshot: Path, provider: _Provider) -> Collection:
    """A fresh task: only the vectors' volume is kept from the one before."""
    col = Collection(
        source_dir=vault,
        embeddings_path=snapshot.with_suffix(""),
        embedding_provider=provider,
        read_only=False,
        state_path=snapshot.parent.parent / f"state-{id(provider)}.json",
    )
    col.build_index()
    return col


def _start(vault: Path, snapshot: Path, provider: _Provider | None = None):
    provider = provider or _Provider()
    col = _collection(vault, snapshot, provider)
    col.start_background_embeddings()
    _wait_for(lambda: col.embeddings_status()["state"] == "ready")
    thread = col._index_mgr._startup_thread
    assert thread is not None
    thread.join(10)
    return col, provider


def _fill(vault: Path, snapshot: Path) -> int:
    col, _ = _start(vault, snapshot)
    count = col._vectors.count
    col.close()
    assert count > 0
    return count


def _saved(snapshot: Path) -> list[dict]:
    return VectorIndex.load(snapshot, MockEmbeddingProvider())._metadata


class TestStartupReconcile:
    def test_an_unchanged_vault_embeds_nothing_and_writes_nothing(
        self, vault: Path, snapshot: Path
    ) -> None:
        count = _fill(vault, snapshot)
        before = snapshot.read_bytes()
        col, provider = _start(vault, snapshot)
        assert provider.embedded == []
        assert col._vectors.count == count
        col.close()
        assert snapshot.read_bytes() == before

    def test_a_path_with_other_text_loses_its_saved_vectors(
        self, vault: Path, snapshot: Path
    ) -> None:
        """The 12-07 case: a link's old text must not come back from search."""
        (vault / "n0.md").write_text("# Note 0\n\nThe xylophone secret.\n")
        _fill(vault, snapshot)
        assert any("xylophone" in r["content"] for r in _saved(snapshot))

        (vault / "n0.md").write_text("# Note 0\n\nA plain marimba.\n")
        (vault / "n1.md").unlink()
        col, provider = _start(vault, snapshot)
        try:
            assert len(provider.embedded) == 1
            rows = col._vectors._metadata
            assert not any("xylophone" in r["content"] for r in rows)
            assert "n1.md" not in {r["path"] for r in rows}
            hits = col.search("xylophone secret", mode="semantic", limit=50)
            assert hits
            assert "xylophone" not in repr(hits)
            # And it is gone from the file.
            assert b"xylophone" not in snapshot.read_bytes()
        finally:
            col.close()

    def test_a_link_out_of_the_vault_brings_nothing_back(
        self, vault: Path, snapshot: Path, tmp_path: Path
    ) -> None:
        (vault / "n0.md").write_text("# Note 0\n\nThe xylophone secret.\n")
        _fill(vault, snapshot)
        outside = tmp_path / "outside.md"
        (vault / "n0.md").rename(outside)
        (vault / "n0.md").symlink_to(outside)
        col, provider = _start(vault, snapshot)
        assert provider.embedded == []
        assert "n0.md" not in {r["path"] for r in col._vectors._metadata}
        col.close()
        assert b"xylophone" not in snapshot.read_bytes()

    def test_a_failed_build_resumes_from_its_checkpoint(
        self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(index_module, "_STARTUP_RETRY_DELAYS_S", (0.2,))
        provider = _Provider()
        provider.recommended_batch_size = 2
        provider.fail_after = 2
        col = _collection(vault, snapshot, provider)
        col._index_mgr._checkpoint_every_chunks = 2
        col.start_background_embeddings()
        try:
            _wait_for(lambda: col.embeddings_status()["state"] == "retrying")
            assert len(_saved(snapshot)) == 4
            assert col._vectors is None
            provider.fail_after = None
            _wait_for(lambda: col.embeddings_status()["state"] == "ready")
            assert sorted(provider.embedded) == sorted(set(provider.embedded))
            assert col._vectors.count == len(provider.embedded) == 6
        finally:
            col.close()

    def test_a_checkpoint_that_cannot_be_written_does_not_end_the_build(
        self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_space(*_args):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(VectorIndex, "save", no_space)
        provider = _Provider()
        provider.recommended_batch_size = 1
        col = _collection(vault, snapshot, provider)
        col._index_mgr._checkpoint_every_chunks = 1
        col.start_background_embeddings()
        _wait_for(lambda: col.embeddings_status()["state"] == "ready")
        assert len(provider.embedded) == col._vectors.count == 6
        monkeypatch.undo()
        col.close()

    def test_reindex_during_startup_build_does_not_write_snapshot(
        self, vault: Path, snapshot: Path
    ) -> None:
        """B6: until the swap, only the build writes the file."""
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        (vault / "n0.md").write_text("# Note 0\n\nEdited before the start.\n")
        provider = _Provider()
        provider.gate = threading.Event()
        col = _collection(vault, snapshot, provider)
        col.start_background_embeddings()
        try:
            assert provider.entered.wait(5)
            (vault / "n1.md").write_text("# Note 1\n\nPulled during the build.\n")
            col.reindex()
            mgr = col._index_mgr
            mgr.flush_dirty_embeddings()
            other = VectorIndex(MockEmbeddingProvider())
            other.add(["other"], [{"path": "o.md", "content": "other"}])
            mgr._persist(other, force=True)  # any in-task save
            mgr.persist_pending()
            assert snapshot.read_bytes() == before

            provider.gate.set()
            _wait_for(lambda: col.embeddings_status()["state"] == "ready")
            thread = mgr._startup_thread
            assert thread is not None
            thread.join(10)
            texts = " ".join(r["content"] for r in col._vectors._metadata)
            assert "Edited before the start" in texts
            assert "Pulled during the build" in texts
            assert "Body number 0" not in texts
            assert "Body number 1" not in texts
        finally:
            provider.gate.set()
            col.close()


class TestSaveGuard:
    @pytest.mark.parametrize("absent", ["emptied", "unmounted"])
    def test_a_start_on_an_absent_vault_keeps_the_saved_vectors(
        self,
        vault: Path,
        snapshot: Path,
        absent: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        hidden = vault.with_name("hidden")
        vault.rename(hidden)
        if absent == "emptied":
            vault.mkdir()

        with caplog.at_level(logging.ERROR):
            col, provider = _start(vault, snapshot)
        # The purge still happens: nothing is served.
        assert col._vectors.count == 0
        col._index_mgr._persist(col._vectors, force=True)
        col.close()
        assert snapshot.read_bytes() == before
        assert caplog.text.count("VECTOR SNAPSHOT KEPT") == 1

        # The vault is back: nothing is paid for again.
        if vault.exists():
            for p in sorted(vault.rglob("*"), reverse=True):
                p.rmdir() if p.is_dir() else p.unlink()
            vault.rmdir()
        hidden.rename(vault)
        col, provider = _start(vault, snapshot)
        assert provider.embedded == []
        assert col._vectors.count == 6
        col.close()

    def test_a_vault_that_vanishes_mid_run_keeps_the_saved_vectors(
        self, vault: Path, snapshot: Path
    ) -> None:
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        col, _ = _start(vault, snapshot)
        for p in vault.glob("*.md"):
            p.unlink()
        col.reindex()
        assert col._vectors.count == 0
        col.close()
        assert snapshot.read_bytes() == before

    def test_a_few_notes_do_not_replace_a_large_snapshot(
        self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A half-cloned vault is not empty, and must not overwrite either."""
        monkeypatch.setattr(index_module, "_SAVE_GUARD_MIN_ROWS", 4)
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        for i in range(1, 6):
            (vault / f"n{i}.md").unlink()
        (vault / "new.md").write_text("# New\n\nWritten on a half clone.\n")
        col, _ = _start(vault, snapshot)
        assert {r["path"] for r in col._vectors._metadata} == {"n0.md", "new.md"}
        assert snapshot.read_bytes() == before

        # The vault really did shrink: an asked-for rebuild replaces the file.
        col.build_embeddings(force=True)
        assert {r["path"] for r in _saved(snapshot)} == {"n0.md", "new.md"}
        col.close()

    def test_a_forced_rebuild_of_an_empty_vault_keeps_the_saved_vectors(
        self, vault: Path, snapshot: Path
    ) -> None:
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        for p in vault.glob("*.md"):
            p.unlink()
        col = _collection(vault, snapshot, _Provider())
        col.build_embeddings(force=True)
        col._index_mgr._persist(col._vectors, force=True)
        col.close()
        assert snapshot.read_bytes() == before

    def test_an_ordinary_deletion_is_saved(self, vault: Path, snapshot: Path) -> None:
        _fill(vault, snapshot)
        col, _ = _start(vault, snapshot)
        col.delete("n0.md")
        col.close()
        paths = {r["path"] for r in _saved(snapshot)}
        assert paths == {f"n{i}.md" for i in range(1, 6)}


class TestGuardDuringABuild:
    """The review of 908ea2a: what the guard must and must not hold."""

    @staticmethod
    def _rechunk(vault: Path) -> None:
        """Every chunk's hash misses, as after a chunker change."""
        for p in vault.glob("*.md"):
            p.write_text(p.read_text().replace("Body", "Rechunked"))

    def test_a_rechunked_build_that_fails_early_keeps_its_checkpoints(
        self,
        vault: Path,
        snapshot: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(index_module, "_SAVE_GUARD_MIN_ROWS", 4)
        monkeypatch.setattr(index_module, "_STARTUP_RETRY_DELAYS_S", (60,))
        _fill(vault, snapshot)
        self._rechunk(vault)
        provider = _Provider()
        provider.recommended_batch_size = 1
        provider.fail_after = 2  # under half of the saved 6
        col = _collection(vault, snapshot, provider)
        col._index_mgr._checkpoint_every_chunks = 1
        with caplog.at_level(logging.INFO):
            col.start_background_embeddings()
            _wait_for(lambda: col.embeddings_status()["state"] == "retrying")
        col.close()
        assert "VECTOR SNAPSHOT KEPT" not in caplog.text
        assert caplog.text.count("checkpoint at") == 2
        assert len(_saved(snapshot)) == 2

        # The next start pays only for the rest.
        col, second = _start(vault, snapshot)
        assert len(second.embedded) == 4
        col.close()

    def test_a_held_checkpoint_is_not_logged_as_written(
        self,
        vault: Path,
        snapshot: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A half-cloned vault: the whole build would end under half."""
        monkeypatch.setattr(index_module, "_SAVE_GUARD_MIN_ROWS", 4)
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        for i in range(2, 6):
            (vault / f"n{i}.md").unlink()
        self._rechunk(vault)
        provider = _Provider()
        provider.recommended_batch_size = 1
        col = _collection(vault, snapshot, provider)
        col._index_mgr._checkpoint_every_chunks = 1
        with caplog.at_level(logging.INFO):
            col.start_background_embeddings()
            _wait_for(lambda: col.embeddings_status()["state"] == "ready")
        col.close()
        assert len(provider.embedded) == 2
        assert "VECTOR SNAPSHOT KEPT" in caplog.text
        assert "checkpoint at" not in caplog.text
        assert snapshot.read_bytes() == before

    def test_a_file_that_could_not_be_read_is_not_replaced_by_a_checkpoint(
        self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(index_module, "_SAVE_GUARD_MIN_ROWS", 4)
        monkeypatch.setattr(index_module, "_STARTUP_RETRY_DELAYS_S", (60,))
        _fill(vault, snapshot)
        before = snapshot.read_bytes()

        def stale_handle(*_args):
            raise OSError(116, "Stale file handle")

        monkeypatch.setattr(VectorIndex, "load", stale_handle)
        provider = _Provider()
        provider.recommended_batch_size = 1
        provider.fail_after = 2
        col = _collection(vault, snapshot, provider)
        col._index_mgr._checkpoint_every_chunks = 1
        col.start_background_embeddings()
        _wait_for(lambda: col.embeddings_status()["state"] == "retrying")
        col.close()
        assert snapshot.read_bytes() == before

    def test_a_refused_forced_rebuild_then_a_flush_keeps_the_good_file(
        self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(index_module, "_SAVE_GUARD_MIN_ROWS", 4)
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        col, provider = _start(vault, snapshot)
        provider.fail_after = 0
        with pytest.raises(RuntimeError, match="provider down"):
            col.build_embeddings(force=True)
        provider.fail_after = None
        col.write("n0.md", "# Note 0\n\nOne edit after the refusal.\n")
        col._index_mgr.flush_dirty_embeddings()
        assert col._vectors.count == 1
        col.close()
        assert snapshot.read_bytes() == before

        col, provider = _start(vault, snapshot)
        assert len(provider.embedded) == 1
        assert col._vectors.count == 6
        col.close()


    def test_a_plain_build_after_a_refused_forced_one_keeps_the_good_file(
        self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The live index is empty now; its checkpoints must not replace the file."""
        monkeypatch.setattr(index_module, "_SAVE_GUARD_MIN_ROWS", 4)
        _fill(vault, snapshot)
        before = snapshot.read_bytes()
        col, provider = _start(vault, snapshot)
        provider.recommended_batch_size = 1
        col._index_mgr._checkpoint_every_chunks = 1
        for force, calls in ((True, 0), (False, 2)):
            provider.fail_after = calls
            with pytest.raises(RuntimeError, match="provider down"):
                col.build_embeddings(force=force)
        assert snapshot.read_bytes() == before
        col.close()


class TestUnwritableVolume:
    @pytest.fixture()
    def broken(self, vault: Path, snapshot: Path, monkeypatch: pytest.MonkeyPatch):
        """A running server with an unsaved edit, whose volume then fails."""
        _fill(vault, snapshot)
        col, _ = _start(vault, snapshot)
        col.write("n0.md", "# Note 0\n\nAn edited marimba.\n")

        def io_error(*_args):
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(VectorIndex, "save", io_error)
        return col

    def test_a_search_still_answers_and_the_save_is_retried(
        self,
        broken: Collection,
        snapshot: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        hits = broken.search("marimba", mode="semantic", limit=50)
        assert "n0.md" in {h.path for h in hits}
        assert "VECTOR SNAPSHOT NOT SAVED" in caplog.text
        monkeypatch.undo()  # the volume is back
        broken.close()
        assert any("marimba" in r["content"] for r in _saved(snapshot))

    @pytest.mark.parametrize("failing", ["save", "flush"])
    def test_close_still_closes_git_and_sqlite(
        self,
        broken: Collection,
        failing: str,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        closed: list[str] = []

        class _Git:
            def flush(self) -> None: ...

            def close(self) -> None:
                closed.append("git")

        real_close = broken._fts.close

        def close_sqlite() -> None:
            closed.append("sqlite")
            real_close()

        def boom() -> None:
            raise RuntimeError("flush failed")

        monkeypatch.setattr(broken, "_git_strategy", _Git())
        monkeypatch.setattr(broken, "_on_write", None)
        monkeypatch.setattr(broken._fts, "close", close_sqlite)
        if failing == "flush":
            monkeypatch.setattr(broken._index_mgr, "flush_dirty_embeddings", boom)
        broken.close()
        assert closed == ["git", "sqlite"]
        assert "VECTOR SNAPSHOT NOT SAVED" in caplog.text


def _truncate(good: bytes) -> bytes:
    return good[: len(good) // 2]


def _flip(good: bytes) -> bytes:
    """One byte wrong inside the matrix: the zip checksum must see it."""
    at = good.index(b"\x93NUMPY") + 200
    return good[:at] + bytes([good[at] ^ 0xFF]) + good[at + 1 :]


CORRUPTIONS = {
    "truncated": _truncate,
    "flipped": _flip,
    "empty": lambda _good: b"",
    "garbage": lambda _good: b"not an archive at all",
}


class TestCorruptFile:
    @pytest.mark.parametrize("how", CORRUPTIONS)
    def test_load_names_it(self, vault: Path, snapshot: Path, how: str) -> None:
        _fill(vault, snapshot)
        snapshot.write_bytes(CORRUPTIONS[how](snapshot.read_bytes()))
        with pytest.raises(VectorIndexCompatibilityError):
            VectorIndex.load(snapshot, MockEmbeddingProvider())

    @pytest.mark.parametrize("how", CORRUPTIONS)
    def test_the_start_rebuilds_and_replaces_it(
        self, vault: Path, snapshot: Path, how: str
    ) -> None:
        count = _fill(vault, snapshot)
        snapshot.write_bytes(CORRUPTIONS[how](snapshot.read_bytes()))
        col = _collection(vault, snapshot, _Provider())
        assert col.embeddings_status()["chunk_count"] in (0, count)  # never raises
        col.close()

        col, provider = _start(vault, snapshot)
        assert len(provider.embedded) == col._vectors.count == count
        col.close()
        assert len(_saved(snapshot)) == count


def test_a_process_killed_mid_save_leaves_the_previous_file(
    vault: Path, snapshot: Path
) -> None:
    """SIGKILL with half the temporary file written: no cleanup code runs."""
    count = _fill(vault, snapshot)
    before = snapshot.read_bytes()
    script = textwrap.dedent(
        """
        import os, signal, sys
        from pathlib import Path
        from markdown_vault_mcp import vector_index as vi
        from tests.conftest import MockEmbeddingProvider

        def half(fh, **arrays):
            fh.write(b"PK" + b"x" * 100)
            fh.flush()
            os.kill(os.getpid(), signal.SIGKILL)

        vi.np.savez = half
        index = vi.VectorIndex(MockEmbeddingProvider())
        index.add(["other"], [{"path": "o.md", "content": "other"}])
        index.save(Path(sys.argv[1]))
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(snapshot)],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr
    temps = list(snapshot.parent.glob("*.tmp-*"))
    assert len(temps) == 1
    assert snapshot.read_bytes() == before

    old = time.time() - 7200
    os.utime(temps[0], (old, old))
    col, provider = _start(vault, snapshot)
    assert provider.embedded == []
    assert col._vectors.count == count
    col.close()
    assert not list(snapshot.parent.glob("*.tmp-*"))
    assert sweep_stale_temps(snapshot) == 0


def test_changes_during_a_manual_build_leave_no_stale_or_ghost_rows(
    vault: Path, snapshot: Path
) -> None:
    """An edit and a delete land while build_embeddings holds the old chunks."""
    provider = _Provider()
    provider.recommended_batch_size = 1
    col = _collection(vault, snapshot, provider)
    provider.gate = threading.Event()
    builder = threading.Thread(target=col.build_embeddings)
    builder.start()
    try:
        assert provider.entered.wait(5)
        mgr = col._index_mgr
        _wait_for(lambda: col._vectors is not None)
        # reindex embeds inline under the lock: let it through the gate.
        gate, provider.gate = provider.gate, None
        (vault / "n4.md").write_text("# Note 4\n\nRewritten.\n")
        (vault / "n5.md").unlink()
        col.reindex()
        gate.set()
        builder.join(10)
        assert not builder.is_alive()
        assert mgr._active_builds == []
        mgr.flush_dirty_embeddings()
        rows = [(r["path"], r["content"]) for r in col._vectors._metadata]
        assert len(rows) == len(set(rows)) == 5
        assert "n5.md" not in {p for p, _ in rows}
        assert [c for p, c in rows if p == "n4.md"] == ["# Note 4\n\nRewritten."]
    finally:
        gate.set()
        col.close()
