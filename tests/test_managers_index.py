"""Tests for IndexManager in isolation (no Collection dependency)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from markdown_vault_mcp.fts_index import FTSIndex
from markdown_vault_mcp.managers.index import IndexManager
from markdown_vault_mcp.scanner import HeadingChunker
from markdown_vault_mcp.tracker import ChangeTracker
from markdown_vault_mcp.types import IndexStats, ParsedNote, ReindexResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def index_vault(tmp_path: Path) -> Path:
    """Create a small vault suitable for index tests.

    Contains:
        alpha.md   (root, tags: [a, b])
        beta.md    (root, tags: [b])
        notes/gamma.md (subfolder, tags: [c])
        notes/delta.md (subfolder, no tags)
    """
    alpha = tmp_path / "alpha.md"
    alpha.write_text(
        "---\ntitle: Alpha\ntags:\n  - a\n  - b\n---\n# Alpha\n\nHello world.\n",
        encoding="utf-8",
    )
    beta = tmp_path / "beta.md"
    beta.write_text(
        "---\ntitle: Beta\ntags:\n  - b\n---\n# Beta\n\nGoodbye world.\n",
        encoding="utf-8",
    )
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    gamma = notes_dir / "gamma.md"
    gamma.write_text(
        "---\ntitle: Gamma\ntags:\n  - c\n---\n# Gamma\n\nUnique gamma content.\n",
        encoding="utf-8",
    )
    delta = notes_dir / "delta.md"
    delta.write_text(
        "---\ntitle: Delta\n---\n# Delta\n\nDelta content.\n",
        encoding="utf-8",
    )
    return tmp_path


def _make_index_mgr(
    vault: Path,
    state_dir: Path,
    **overrides,
) -> tuple[IndexManager, FTSIndex, dict]:
    """Build an IndexManager with default wiring.

    Returns (index_mgr, fts, vectors_holder) so tests can inspect state.
    """
    fts = overrides.pop("fts", None) or FTSIndex(db_path=":memory:")
    tracker = overrides.pop("tracker", None) or ChangeTracker(
        state_dir / ".state" / "state.json"
    )
    vectors_holder: dict = {"vectors": None}
    defaults = {
        "fts": fts,
        "tracker": tracker,
        "source_dir": vault,
        "write_lock": threading.RLock(),
        "chunk_strategy": HeadingChunker(),
        "get_vectors": lambda: vectors_holder["vectors"],
        "set_vectors": lambda v: vectors_holder.__setitem__("vectors", v),
    }
    defaults.update(overrides)
    mgr = IndexManager(**defaults)
    return mgr, fts, vectors_holder


@pytest.fixture()
def index_mgr(index_vault: Path, tmp_path: Path) -> tuple[IndexManager, FTSIndex, dict]:
    """Build an IndexManager from the test vault."""
    return _make_index_mgr(index_vault, tmp_path)


# ---------------------------------------------------------------------------
# build_index
# ---------------------------------------------------------------------------


class TestBuildIndex:
    """Tests for IndexManager.build_index()."""

    def test_returns_index_stats(self, index_mgr):
        mgr, _fts, _ = index_mgr
        result = mgr.build_index()
        assert isinstance(result, IndexStats)
        assert result.documents_indexed >= 4

    def test_document_count(self, index_mgr):
        mgr, fts, _ = index_mgr
        mgr.build_index()
        notes = fts.list_notes()
        assert len(notes) == 4

    def test_idempotent_rebuild(self, index_mgr):
        """Second build_index without force re-scans (no early exit at mgr level)."""
        mgr, _fts, _ = index_mgr
        result1 = mgr.build_index()
        result2 = mgr.build_index()
        # IndexManager always rescans; the Collection wrapper handles the no-op.
        assert result2.documents_indexed == result1.documents_indexed

    def test_force_rebuild(self, index_mgr):
        mgr, _fts, _ = index_mgr
        mgr.build_index()
        result = mgr.build_index(force=True)
        assert result.documents_indexed >= 4

    def test_respects_exclude_patterns(self, index_vault: Path, tmp_path: Path):
        mgr, fts, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            exclude_patterns=["notes/*"],
        )
        mgr.build_index()
        notes = fts.list_notes()
        paths = {n["path"] for n in notes}
        assert "alpha.md" in paths
        assert "beta.md" in paths
        assert not any(p.startswith("notes/") for p in paths)

    def test_continues_on_upsert_error(self, index_vault: Path, tmp_path: Path):
        """If one document fails to upsert, others still get indexed."""
        fts = FTSIndex(db_path=":memory:")
        original_upsert = fts.upsert_note
        call_count = {"n": 0}

        def failing_upsert(note):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("Simulated upsert failure")
            return original_upsert(note)

        fts.upsert_note = failing_upsert  # type: ignore[assignment]
        mgr, _, _ = _make_index_mgr(index_vault, tmp_path, fts=fts)
        result = mgr.build_index()
        # One errored, rest succeeded.
        assert result.documents_indexed == 3

    def test_updates_tracker_state(self, index_mgr):
        """build_index updates the change tracker baseline."""
        mgr, _fts, _ = index_mgr
        mgr.build_index()
        # After build_index, detect_changes should report no changes.
        changes = mgr._tracker.detect_changes(mgr._source_dir)
        assert len(changes.added) == 0
        assert len(changes.modified) == 0
        assert len(changes.deleted) == 0

    def test_resolves_wikilinks(self, index_vault: Path, tmp_path: Path):
        """build_index calls resolve_vault_wikilinks on the FTS index."""
        fts = MagicMock(spec=FTSIndex)
        fts.list_notes.return_value = []
        mgr, _, _ = _make_index_mgr(index_vault, tmp_path, fts=fts)
        mgr.build_index()
        fts.resolve_vault_wikilinks.assert_called_once()


# ---------------------------------------------------------------------------
# reindex
# ---------------------------------------------------------------------------


class TestReindex:
    """Tests for IndexManager.reindex()."""

    def test_detects_new_file(self, index_vault: Path, tmp_path: Path):
        mgr, fts, _ = _make_index_mgr(index_vault, tmp_path)
        mgr.build_index()

        # Add a new file.
        new_file = index_vault / "new_note.md"
        new_file.write_text(
            "---\ntitle: New\n---\n# New\n\nNew content.\n",
            encoding="utf-8",
        )

        result = mgr.reindex()
        assert isinstance(result, ReindexResult)
        assert result.added >= 1

        paths = {n["path"] for n in fts.list_notes()}
        assert "new_note.md" in paths

    def test_detects_deleted_file(self, index_vault: Path, tmp_path: Path):
        mgr, fts, _ = _make_index_mgr(index_vault, tmp_path)
        mgr.build_index()

        # Delete a file.
        (index_vault / "beta.md").unlink()

        result = mgr.reindex()
        assert result.deleted >= 1

        paths = {n["path"] for n in fts.list_notes()}
        assert "beta.md" not in paths

    def test_detects_modified_file(self, index_vault: Path, tmp_path: Path):
        mgr, _fts, _ = _make_index_mgr(index_vault, tmp_path)
        mgr.build_index()

        # Modify a file.
        (index_vault / "alpha.md").write_text(
            "---\ntitle: Alpha Updated\n---\n# Alpha\n\nUpdated.\n",
            encoding="utf-8",
        )

        result = mgr.reindex()
        assert result.modified >= 1


class TestReindexEmbeddingsDecoupled:
    """The FTS refresh must land even when the embedding leg fails (AGO-576)."""

    @staticmethod
    def _mgr_with_vectors(index_vault: Path, tmp_path: Path, provider):
        pytest.importorskip("numpy")
        from markdown_vault_mcp.vector_index import VectorIndex

        mgr, fts, holder = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=tmp_path / "embeddings",
            embedding_provider=provider,
        )
        mgr.build_index()
        holder["vectors"] = VectorIndex(provider)
        return mgr, fts, holder

    def test_provider_error_leaves_fts_fresh_and_names_the_path(
        self, index_vault: Path, tmp_path: Path
    ):
        from tests.conftest import MockEmbeddingProvider

        class _Throwing(MockEmbeddingProvider):
            def embed(self, texts):  # noqa: ARG002 — always refuses
                raise RuntimeError(
                    "OpenAI API error 400: Requested 547830 tokens, "
                    "max 300000 tokens per request"
                )

        mgr, fts, holder = self._mgr_with_vectors(index_vault, tmp_path, _Throwing())

        (index_vault / "alpha.md").write_text(
            "---\ntitle: Alpha\n---\n# Alpha\n\nFreshly pulled zebra text.\n",
            encoding="utf-8",
        )
        (index_vault / "pulled.md").write_text(
            "---\ntitle: Pulled\n---\n# Pulled\n\nAlso new.\n", encoding="utf-8"
        )

        result = mgr.reindex()  # must not raise

        assert result.modified == 1 and result.added == 1
        assert sorted(result.embeddings_failed) == ["alpha.md", "pulled.md"]
        # Full-text index is current for both documents...
        paths = {n["path"] for n in fts.list_notes()}
        assert "pulled.md" in paths
        assert any("zebra" in r.content for r in fts.search("zebra"))
        # ...the tracker moved on (a second reindex sees nothing to do)...
        again = mgr.reindex()
        assert (again.added, again.modified, again.embeddings_failed) == (0, 0, [])
        # ...and the failed documents simply have no vectors.
        assert holder["vectors"].count == 0

    def test_one_oversized_document_fails_alone(
        self, index_vault: Path, tmp_path: Path
    ):
        from tests.conftest import MockEmbeddingProvider

        class _Capped(MockEmbeddingProvider):
            """Refuse a single text over 100 estimated tokens (400 chars)."""

            def embed(self, texts):
                if any(len(t) > 400 for t in texts):
                    raise RuntimeError(
                        "OpenAI API error 400: Requested 9999 tokens, "
                        "max 100 tokens per request"
                    )
                return super().embed(texts)

        mgr, fts, holder = self._mgr_with_vectors(index_vault, tmp_path, _Capped())

        (index_vault / "huge.md").write_text(
            "---\ntitle: Huge\n---\n# Huge\n\n" + "word " * 500 + "\n",
            encoding="utf-8",
        )
        (index_vault / "small.md").write_text(
            "---\ntitle: Small\n---\n# Small\n\nSmall body.\n", encoding="utf-8"
        )

        result = mgr.reindex()

        assert result.added == 2
        assert result.embeddings_failed == ["huge.md"]
        assert {n["path"] for n in fts.list_notes()} >= {"huge.md", "small.md"}
        vec_paths = {m["path"] for m in holder["vectors"]._metadata}
        assert "small.md" in vec_paths and "huge.md" not in vec_paths


# ---------------------------------------------------------------------------
# build_embeddings
# ---------------------------------------------------------------------------


class TestBuildEmbeddings:
    """Tests for IndexManager.build_embeddings()."""

    def test_returns_zero_without_provider(self, index_vault: Path, tmp_path: Path):
        """build_embeddings raises ValueError when no provider is configured."""
        mgr, _fts, _ = _make_index_mgr(index_vault, tmp_path)
        mgr.build_index()
        with pytest.raises(ValueError, match="Embeddings require"):
            mgr.build_embeddings()

    def test_builds_with_provider(self, index_vault: Path, tmp_path: Path):
        """build_embeddings returns chunk count when provider is configured."""
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        embeddings_path = tmp_path / "embeddings"
        vectors_holder: dict = {"vectors": None}
        mgr, _fts, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=embeddings_path,
            embedding_provider=provider,
            get_vectors=lambda: vectors_holder["vectors"],
            set_vectors=lambda v: vectors_holder.__setitem__("vectors", v),
        )
        mgr.build_index()
        count = mgr.build_embeddings()
        assert count >= 4
        assert vectors_holder["vectors"] is not None


# ---------------------------------------------------------------------------
# embeddings_status
# ---------------------------------------------------------------------------


class TestEmbeddingsStatus:
    """Tests for IndexManager.embeddings_status()."""

    def test_not_configured(self, index_mgr):
        mgr, _, _ = index_mgr
        status = mgr.embeddings_status()
        assert status["available"] is False
        assert status["provider"] is None
        assert status["chunk_count"] == 0
        assert status["path"] is None

    def test_configured(self, index_vault: Path, tmp_path: Path):
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        embeddings_path = tmp_path / "embeddings"
        mgr, _, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=embeddings_path,
            embedding_provider=provider,
        )
        status = mgr.embeddings_status()
        assert status["available"] is True
        assert status["provider"] == "MockEmbeddingProvider"
        assert status["path"] == str(embeddings_path)


# ---------------------------------------------------------------------------
# update_vector_index / mark_dirty / remove_from_dirty
# ---------------------------------------------------------------------------


class TestDeferredEmbeddings:
    """Tests for deferred embedding methods."""

    def test_update_vector_index_noop_without_embeddings(self, index_mgr):
        """update_vector_index is a no-op when embeddings are not configured."""
        mgr, _, _ = index_mgr
        note = ParsedNote(
            path="test.md",
            frontmatter={},
            title="Test",
            chunks=[],
            content_hash="abc123",
            modified_at=0.0,
        )
        mgr.update_vector_index(note)
        assert len(mgr._dirty_embeddings) == 0

    def test_update_vector_index_adds_to_dirty(self, index_vault: Path, tmp_path: Path):
        """update_vector_index adds path to dirty set when embeddings configured."""
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        mgr, _, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=tmp_path / "embeddings",
            embedding_provider=provider,
        )
        note = ParsedNote(
            path="test.md",
            frontmatter={},
            title="Test",
            chunks=[],
            content_hash="abc123",
            modified_at=0.0,
        )
        mgr.update_vector_index(note)
        # Cancel the timer to avoid background flush.
        mgr.cancel_flush_timer()
        assert "test.md" in mgr._dirty_embeddings

    def test_mark_dirty(self, index_vault: Path, tmp_path: Path):
        """mark_dirty adds path to dirty set."""
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        mgr, _, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=tmp_path / "embeddings",
            embedding_provider=provider,
        )
        mgr.mark_dirty("some/path.md")
        mgr.cancel_flush_timer()
        assert "some/path.md" in mgr._dirty_embeddings

    def test_remove_from_dirty(self, index_vault: Path, tmp_path: Path):
        """remove_from_dirty removes path from dirty set."""
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        mgr, _, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=tmp_path / "embeddings",
            embedding_provider=provider,
        )
        mgr._dirty_embeddings.add("target.md")
        mgr.remove_from_dirty("target.md")
        assert "target.md" not in mgr._dirty_embeddings

    def test_remove_from_dirty_nonexistent(self, index_mgr):
        """remove_from_dirty is safe when path is not in set."""
        mgr, _, _ = index_mgr
        mgr.remove_from_dirty("nonexistent.md")

    def test_flush_noop_when_nothing_dirty(self, index_mgr):
        """flush_dirty_embeddings is a no-op when nothing is dirty."""
        mgr, _, _ = index_mgr
        # Should not raise.
        mgr.flush_dirty_embeddings()

    def test_flush_noop_without_provider(self, index_mgr):
        """flush_dirty_embeddings is a no-op without embedding provider."""
        mgr, _, _ = index_mgr
        mgr._dirty_embeddings.add("something.md")
        mgr.flush_dirty_embeddings()
        # Still in dirty set because provider check skips the flush.
        assert "something.md" in mgr._dirty_embeddings

    def test_cancel_flush_timer(self, index_vault: Path, tmp_path: Path):
        """cancel_flush_timer cancels without flushing."""
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        mgr, _, _ = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=tmp_path / "embeddings",
            embedding_provider=provider,
        )
        mgr.mark_dirty("test.md")
        mgr.cancel_flush_timer()
        # Timer cancelled but dirty set still has the entry.
        assert "test.md" in mgr._dirty_embeddings
        assert mgr._embedding_flush_timer is None


# ---------------------------------------------------------------------------
# _is_path_excluded
# ---------------------------------------------------------------------------


class TestIsPathExcluded:
    """Tests for IndexManager._is_path_excluded()."""

    def test_no_patterns(self, index_mgr):
        mgr, _, _ = index_mgr
        assert mgr._is_path_excluded("anything.md") is False

    def test_matching_pattern(self, index_vault: Path, tmp_path: Path):
        mgr, _, _ = _make_index_mgr(index_vault, tmp_path, exclude_patterns=["notes/*"])
        assert mgr._is_path_excluded("notes/gamma.md") is True
        assert mgr._is_path_excluded("alpha.md") is False


# ---------------------------------------------------------------------------
# start_line propagation into vector metadata (#469)
# ---------------------------------------------------------------------------


def test_start_line_propagated_to_vector_metadata(tmp_path):
    """Each vector row carries start_line for stable section ordering (#469)."""
    from markdown_vault_mcp.collection import Collection
    from tests.conftest import MockEmbeddingProvider

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text(
        "# A\n\n"
        + ("first section body.\n" * 12)
        + "\n## B\n\n"
        + ("second.\n" * 12)
        + "\n## C\n\nthird.\n"
    )

    col = Collection(
        source_dir=vault,
        embedding_provider=MockEmbeddingProvider(),
        embeddings_path=tmp_path / "vectors",
    )
    col.build_index()
    col.build_embeddings()

    # Inspect the underlying VectorIndex metadata directly.
    assert col._vectors is not None
    metas = col._vectors._metadata
    assert metas, "vector index should have rows for the test note"
    assert all("start_line" in m for m in metas), (
        f"every metadata row must carry start_line; got keys {set(metas[0])}"
    )
    # Lines are monotonically non-decreasing within the document.
    starts = [m["start_line"] for m in metas if m["path"] == "note.md"]
    assert starts == sorted(starts), (
        f"start_line should be non-decreasing, got {starts}"
    )
    assert len(starts) >= 2, (
        f"fixture should produce multiple chunks; got starts={starts}.  "
        "If HeadingChunker.short_doc_lines changed, pad the fixture."
    )


# ---------------------------------------------------------------------------
# Restart reconcile: a persisted snapshot is a cache keyed by content
# (AGO-1046 step 2)
# ---------------------------------------------------------------------------


def _counting_provider():
    """A MockEmbeddingProvider that records every text it embeds."""
    from tests.conftest import MockEmbeddingProvider

    class _Counting(MockEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__()
            self.embedded: list[str] = []

        def embed(self, texts):
            self.embedded.extend(texts)
            return super().embed(texts)

    return _Counting()


def _start(vault: Path, root: Path, name: str, provider, **overrides):
    """One task start: a fresh FTS, tracker and vector holder on a shared path.

    The embeddings path is shared across starts (the persisted volume);
    everything else is per start (the fresh clone and in-memory index).
    """
    state = root / f"start-{name}"
    state.mkdir()
    mgr, fts, holder = _make_index_mgr(
        vault,
        state,
        embeddings_path=root / "vectors" / "embeddings",
        embedding_provider=provider,
        **overrides,
    )
    mgr.build_index()
    return mgr, fts, holder


def _rows(holder: dict) -> list[tuple[dict, object]]:
    vi = holder["vectors"]
    return list(zip(vi._metadata, vi._embeddings, strict=True))


def _chunk_texts(vault: Path, rel: str) -> list[str]:
    from markdown_vault_mcp.scanner import parse_note

    return [c.content for c in parse_note(vault / rel, vault, HeadingChunker()).chunks]


class TestRestartReconcile:
    @pytest.fixture()
    def root(self, tmp_path: Path) -> Path:
        pytest.importorskip("numpy")
        (tmp_path / "vectors").mkdir()
        return tmp_path

    def test_restart_reembeds_only_changed_chunks_and_drops_deleted(
        self, index_vault: Path, root: Path, caplog: pytest.LogCaptureFixture
    ):
        """D2: the restart embeds the edited file's new chunks, nothing else."""
        import logging

        import numpy as np

        mgr1, _, first = _start(index_vault, root, "1", _counting_provider())
        mgr1.build_embeddings()
        before = {(m["path"], m["content"]): v for m, v in _rows(first)}
        old_alpha = [m for m in first["vectors"]._metadata if m["path"] == "alpha.md"]
        beta_rows = [m for m in first["vectors"]._metadata if m["path"] == "beta.md"]
        assert old_alpha and beta_rows

        (index_vault / "alpha.md").write_text(
            "---\ntitle: Alpha\n---\n# Alpha\n\nA rewritten body.\n", encoding="utf-8"
        )
        (index_vault / "beta.md").unlink()

        provider = _counting_provider()
        mgr, _fts, second = _start(index_vault, root, "2", provider)
        with caplog.at_level(logging.INFO, logger="markdown_vault_mcp.managers.index"):
            mgr.build_embeddings()

        new_alpha = _chunk_texts(index_vault, "alpha.md")
        assert sorted(provider.embedded) == sorted(new_alpha)
        rows = _rows(second)
        assert not [m for m, _v in rows if m["path"] == "beta.md"]
        assert sorted(m["content"] for m, _v in rows if m["path"] == "alpha.md") == (
            sorted(new_alpha)
        )
        unchanged = [(m, v) for m, v in rows if m["path"] != "alpha.md"]
        assert unchanged
        for m, v in unchanged:
            assert np.array_equal(v, before[(m["path"], m["content"])])
        reused = len(unchanged)
        dropped = len(old_alpha) + len(beta_rows)
        assert (
            f"build_embeddings: reconcile reused {reused}, embedded {len(new_alpha)}, "
            f"dropped {dropped}"
        ) in caplog.text

        # The reconciled index is what the file now holds.
        mgr3, _f3, third = _start(index_vault, root, "3", _counting_provider())
        mgr3._load_vectors()
        assert third["vectors"].count == len(rows)

    def test_reconcile_reuses_vector_but_takes_current_path_and_heading(
        self, index_vault: Path, root: Path
    ):
        """D2b: a moved file reuses its vectors under its new path and folder."""
        mgr1, _, first = _start(index_vault, root, "1", _counting_provider())
        mgr1.build_embeddings()

        moved = index_vault / "moved"
        moved.mkdir()
        (index_vault / "notes" / "gamma.md").rename(moved / "gamma.md")

        provider = _counting_provider()
        mgr, _fts, second = _start(index_vault, root, "2", provider)
        mgr.build_embeddings()

        assert provider.embedded == []
        paths = {m["path"] for m in second["vectors"]._metadata}
        assert "notes/gamma.md" not in paths
        gamma = [
            m for m in second["vectors"]._metadata if m["path"] == "moved/gamma.md"
        ]
        assert gamma
        assert all(m["folder"] == "moved" for m in gamma)
        assert second["vectors"].count == first["vectors"].count

    def test_reconcile_reuses_one_vector_for_identical_chunks_in_two_files(
        self, index_vault: Path, root: Path
    ):
        """D2c: two files with the same chunk keep both rows, from one hash."""
        import hashlib

        body = "---\ntitle: Twin\n---\n# Twin\n\nThe same words in two places.\n"
        (index_vault / "twin1.md").write_text(body, encoding="utf-8")
        (index_vault / "twin2.md").write_text(body, encoding="utf-8")

        mgr1, _, _first = _start(index_vault, root, "1", _counting_provider())
        mgr1.build_embeddings()

        provider = _counting_provider()
        mgr, _fts, second = _start(index_vault, root, "2", provider)
        mgr.build_embeddings()

        assert provider.embedded == []
        twins = [m for m in second["vectors"]._metadata if m["path"].startswith("twin")]
        assert {m["path"] for m in twins} == {"twin1.md", "twin2.md"}
        hashes = {hashlib.sha256(m["content"].encode()).hexdigest() for m in twins}
        assert len(hashes) == len(twins) // 2

    def test_reconcile_without_snapshot_embeds_every_chunk(
        self, index_vault: Path, root: Path
    ):
        """Control: with no snapshot every current chunk is embedded once."""
        provider = _counting_provider()
        mgr, fts, holder = _start(index_vault, root, "1", provider)
        mgr.build_embeddings()

        expected = [
            t
            for row in fts.list_notes()
            for t in _chunk_texts(index_vault, row["path"])
        ]
        assert sorted(provider.embedded) == sorted(expected)
        assert holder["vectors"].count == len(expected)


# ---------------------------------------------------------------------------
# Checkpoints and the debounced snapshot (AGO-1046 step 3)
# ---------------------------------------------------------------------------


@pytest.fixture()
def save_count(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count every VectorIndex.save (a write of the snapshot file)."""
    pytest.importorskip("numpy")
    from markdown_vault_mcp.vector_index import VectorIndex

    calls = [0]
    real_save = VectorIndex.save

    def counting_save(self, path):
        calls[0] += 1
        return real_save(self, path)

    monkeypatch.setattr(VectorIndex, "save", counting_save)
    return calls


def _edit(vault: Path, n: int) -> None:
    (vault / "alpha.md").write_text(
        f"---\ntitle: Alpha\n---\n# Alpha\n\nRevision {n}.\n", encoding="utf-8"
    )


def _saved_contents(base: Path) -> set[str]:
    from markdown_vault_mcp.vector_index import VectorIndex
    from tests.conftest import MockEmbeddingProvider

    return {
        m["content"] for m in VectorIndex.load(base, MockEmbeddingProvider())._metadata
    }


class TestSnapshotCheckpointsAndDebounce:
    def test_build_failing_at_batch_k_keeps_checkpointed_batches(self, tmp_path: Path):
        """D4: a build that dies at batch k keeps every checkpointed batch."""
        pytest.importorskip("numpy")
        from markdown_vault_mcp.vector_index import VectorIndex, snapshot_path
        from tests.conftest import MockEmbeddingProvider

        vault = tmp_path / "vault"
        vault.mkdir()
        for i in range(30):
            (vault / f"n{i:02d}.md").write_text(
                f"---\ntitle: N{i}\n---\n# N{i}\n\nBody {i}.\n", encoding="utf-8"
            )
        (tmp_path / "vectors").mkdir()
        k = 5  # batches that succeed before the provider fails

        class _DiesAtBatchK(MockEmbeddingProvider):
            calls = 0

            def embed(self, texts):
                type(self).calls += 1
                if type(self).calls > k:
                    raise RuntimeError("insufficient_quota")
                return super().embed(texts)

        batch = MockEmbeddingProvider().recommended_batch_size
        mgr, _fts, _ = _start(
            vault, tmp_path, "1", _DiesAtBatchK(), checkpoint_every_chunks=2 * batch
        )
        with pytest.raises(RuntimeError, match="insufficient_quota"):
            mgr.build_embeddings()

        base = tmp_path / "vectors" / "embeddings"
        assert snapshot_path(base).exists()
        saved = VectorIndex.load(base, MockEmbeddingProvider()).count
        assert saved >= 2 * (k // 2) * batch

        provider = _counting_provider()
        mgr2, fts2, holder = _start(vault, tmp_path, "2", provider)
        mgr2.build_embeddings()
        total = sum(len(_chunk_texts(vault, r["path"])) for r in fts2.list_notes())
        assert len(provider.embedded) == total - saved
        assert holder["vectors"].count == total

    def test_snapshot_writes_are_debounced_by_save_interval(
        self, index_vault: Path, tmp_path: Path, save_count: list[int]
    ):
        """D5: within the interval, in-task changes only mark the snapshot pending."""
        from markdown_vault_mcp.vector_index import VectorIndex
        from tests.conftest import MockEmbeddingProvider

        now = [1000.0]
        base = tmp_path / "embeddings"
        provider = MockEmbeddingProvider()
        mgr, _fts, holder = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=base,
            embedding_provider=provider,
            save_interval_s=3600,
            clock=lambda: now[0],
        )
        mgr.build_index()
        holder["vectors"] = VectorIndex(provider)

        for n in range(10):
            _edit(index_vault, n)
            mgr.reindex()
            now[0] += 60
        assert save_count[0] == 1

        # The deferred flush is a save site too.
        mgr.mark_dirty("beta.md")
        mgr.flush_dirty_embeddings()
        assert save_count[0] == 1

        now[0] += 3600
        _edit(index_vault, 10)
        mgr.reindex()
        assert save_count[0] == 2
        assert "# Alpha\n\nRevision 10." in _saved_contents(base)

        _edit(index_vault, 11)
        mgr.reindex()
        assert save_count[0] == 2
        mgr.persist_pending()
        assert save_count[0] == 3
        assert "# Alpha\n\nRevision 11." in _saved_contents(base)
        mgr.persist_pending()  # nothing pending: no write
        assert save_count[0] == 3

    def test_save_interval_zero_saves_on_every_change(
        self, index_vault: Path, tmp_path: Path, save_count: list[int]
    ):
        """D5b: the default keeps upstream's save-every-time."""
        from markdown_vault_mcp.vector_index import VectorIndex
        from tests.conftest import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        mgr, _fts, holder = _make_index_mgr(
            index_vault,
            tmp_path,
            embeddings_path=tmp_path / "embeddings",
            embedding_provider=provider,
        )
        mgr.build_index()
        holder["vectors"] = VectorIndex(provider)

        for n in range(3):
            _edit(index_vault, n)
            mgr.reindex()
        assert save_count[0] == 3

    def test_collection_close_writes_a_pending_snapshot(self, tmp_path: Path):
        """close() persists what the debounce held back."""
        pytest.importorskip("numpy")
        from markdown_vault_mcp.collection import Collection
        from tests.conftest import MockEmbeddingProvider

        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "alpha.md").write_text("# Alpha\n\nFirst.\n", encoding="utf-8")
        base = tmp_path / "embeddings"
        col = Collection(
            source_dir=vault,
            embeddings_path=base,
            embedding_provider=MockEmbeddingProvider(),
            embeddings_save_interval_s=3600,
        )
        col.build_index()
        col.build_embeddings()  # the end of a build always writes
        assert "# Alpha\n\nFirst." in _saved_contents(base)

        _edit(vault, 1)
        col.reindex()
        assert "# Alpha\n\nRevision 1." not in _saved_contents(base)

        col.close()
        assert "# Alpha\n\nRevision 1." in _saved_contents(base)


# ---------------------------------------------------------------------------
# Review fixes (AGO-1046 non-author review)
# ---------------------------------------------------------------------------


class TestReconcileUnderConcurrentWrites:
    """A runtime build_embeddings (the MCP tool) races the pull thread."""

    @staticmethod
    def _assert_every_row_is_its_chunks_vector(vi) -> None:
        import numpy as np

        from tests.conftest import MockEmbeddingProvider

        assert vi._embeddings.shape[0] == len(vi._metadata)
        mock = MockEmbeddingProvider()
        for row, m in enumerate(vi._metadata):
            want = np.array(mock.embed([m["content"]])[0], dtype=np.float32)
            want /= np.linalg.norm(want)
            assert np.allclose(vi._embeddings[row], want, atol=1e-6), (
                f"row {row} ({m['path']}) carries another chunk's vector"
            )

    @pytest.mark.parametrize("mutation", ["delete", "modify"])
    def test_runtime_reconcile_racing_a_reindex_never_mismatches_rows(
        self,
        index_vault: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ):
        """A writer thread mutating the live index mid-reconcile waits for it."""
        pytest.importorskip("numpy")
        import markdown_vault_mcp.managers.index as im

        (tmp_path / "vectors").mkdir()
        mgr, _fts, holder = _start(index_vault, tmp_path, "1", _counting_provider())
        mgr.build_embeddings()

        def writer() -> None:
            # What reindex / flush do: take the lock, read the live index,
            # delete a path's rows (and append its new ones).
            with mgr._write_lock:
                live = holder["vectors"]
                old = [m for m in live._metadata if m["path"] == "alpha.md"]
                live.delete_by_path("alpha.md")
                if mutation == "modify":
                    new = [dict(m, content=m["content"] + " edited") for m in old]
                    live.add([m["content"] for m in new], new)

        real_hash = im._content_hash
        threads: list[threading.Thread] = []

        def racing_hash(text: str) -> str:
            if not threads:
                threads.append(threading.Thread(target=writer))
                threads[0].start()
                # Runs now unless the reconcile holds the lock.
                threads[0].join(timeout=0.5)
            return real_hash(text)

        monkeypatch.setattr(im, "_content_hash", racing_hash)
        mgr.build_embeddings()
        threads[0].join(timeout=5)  # the writer lands after the swap
        assert not threads[0].is_alive()
        self._assert_every_row_is_its_chunks_vector(holder["vectors"])

    def test_build_returns_the_number_newly_embedded(
        self, index_vault: Path, tmp_path: Path
    ):
        """The tool reports chunks_embedded: a no-change restart embeds 0."""
        pytest.importorskip("numpy")
        (tmp_path / "vectors").mkdir()
        mgr1, _f, first = _start(index_vault, tmp_path, "1", _counting_provider())
        assert mgr1.build_embeddings() == first["vectors"].count > 0
        mgr2, _f2, _h = _start(index_vault, tmp_path, "2", _counting_provider())
        assert mgr2.build_embeddings() == 0

    def test_checkpoint_every_zero_disables_checkpoints(
        self, tmp_path: Path, save_count: list[int]
    ):
        """checkpoint_every_chunks=0 keeps upstream's one save at the end."""
        vault = tmp_path / "vault"
        vault.mkdir()
        for i in range(20):
            (vault / f"n{i:02d}.md").write_text(f"# N{i}\n\nBody {i}.\n")
        (tmp_path / "vectors").mkdir()
        mgr, _fts, _ = _start(
            vault, tmp_path, "1", _counting_provider(), checkpoint_every_chunks=0
        )
        mgr.build_embeddings()
        assert save_count[0] == 1

    def test_startup_sweeps_stale_temp_files(self, index_vault: Path, tmp_path: Path):
        """A temp file a killed writer left behind (>1 h old) is removed at load."""
        import os
        import time

        pytest.importorskip("numpy")
        vec = tmp_path / "vectors"
        vec.mkdir()
        stale = vec / "embeddings.npz.tmp-1-deadbeef"
        fresh = vec / "embeddings.npz.tmp-2-cafef00d"
        stale.write_bytes(b"x")
        fresh.write_bytes(b"y")
        old = time.time() - 7200
        os.utime(stale, (old, old))

        mgr, _fts, _ = _start(index_vault, tmp_path, "1", _counting_provider())
        mgr.build_embeddings()
        assert not stale.exists()
        assert fresh.exists()  # another task's save in flight is left alone
