"""Unit tests for VectorIndex."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from markdown_vault_mcp.vector_index import VectorIndex, VectorIndexCompatibilityError

if TYPE_CHECKING:
    from .conftest import MockEmbeddingProvider


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_METADATA_KEYS = {"path", "title", "folder", "heading", "content"}


def _derive_folder(path: str) -> str:
    """Derive the folder string from a relative document path.

    Mirrors the logic in fts_index._derive_folder: parent directory of the
    path, with "." replaced by "" for root-level documents.

    Args:
        path: Relative document path (forward-slash separated).

    Returns:
        Parent directory string, or "" for root-level documents.
    """
    parent = Path(path).parent.as_posix()
    return "" if parent == "." else parent


def _make_meta(path: str, heading: str | None = None) -> dict:
    """Build a minimal metadata dict for testing.

    Args:
        path: Relative document path.
        heading: Optional section heading.

    Returns:
        Dict with all required metadata keys.
    """
    return {
        "path": path,
        "title": f"Title for {path}",
        "folder": _derive_folder(path),
        "heading": heading,
        "content": f"Content for {path} section {heading}",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestVectorIndexAdd:
    def test_add_stores_embeddings(self, mock_provider: MockEmbeddingProvider) -> None:
        """Adding 3 texts results in count == 3."""
        index = VectorIndex(mock_provider)
        texts = ["alpha", "beta", "gamma"]
        meta = [_make_meta(f"doc{i}.md") for i in range(3)]

        added = index.add(texts, meta)

        assert added == 3
        assert index.count == 3

    def test_add_empty_list_is_noop(self, mock_provider: MockEmbeddingProvider) -> None:
        """Adding an empty list returns 0 and leaves count unchanged."""
        index = VectorIndex(mock_provider)
        result = index.add([], [])
        assert result == 0
        assert index.count == 0

    def test_add_mismatched_lengths_raises(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Passing texts and metadata of different lengths raises ValueError."""
        index = VectorIndex(mock_provider)
        with pytest.raises(ValueError, match="same length"):
            index.add(["a", "b"], [_make_meta("x.md")])

    def test_multiple_adds_accumulate(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Successive add() calls accumulate rows."""
        index = VectorIndex(mock_provider)
        index.add(["first"], [_make_meta("a.md")])
        index.add(["second", "third"], [_make_meta("b.md"), _make_meta("c.md")])
        assert index.count == 3


class TestVectorIndexAddVectors:
    """Tests for VectorIndex.add_vectors() — pre-computed vector ingestion."""

    def test_add_vectors_stores_rows(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """add_vectors() with pre-computed floats stores the correct row count."""
        index = VectorIndex(mock_provider)
        raw = mock_provider.embed(["alpha", "beta", "gamma"])
        meta = [_make_meta(f"doc{i}.md") for i in range(3)]

        added = index.add_vectors(raw, meta)

        assert added == 3
        assert index.count == 3

    def test_add_vectors_empty_is_noop(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """add_vectors() with empty lists returns 0 and leaves count unchanged."""
        index = VectorIndex(mock_provider)
        result = index.add_vectors([], [])
        assert result == 0
        assert index.count == 0

    def test_add_vectors_mismatched_lengths_raises(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Mismatched raw_vectors / metadata lengths raise ValueError."""
        index = VectorIndex(mock_provider)
        raw = mock_provider.embed(["a", "b"])
        with pytest.raises(ValueError, match="same length"):
            index.add_vectors(raw, [_make_meta("x.md")])

    def test_add_vectors_dimension_mismatch_raises(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Appending vectors with a different dimension raises ValueError."""
        index = VectorIndex(mock_provider)
        # Seed with one vector.
        raw_first = mock_provider.embed(["first"])
        index.add_vectors(raw_first, [_make_meta("a.md")])
        # Construct a vector with a different (wrong) dimension.
        dim = len(raw_first[0])
        wrong_dim_raw = [[0.1] * (dim + 1)]
        with pytest.raises(ValueError, match="dimension mismatch"):
            index.add_vectors(wrong_dim_raw, [_make_meta("b.md")])

    def test_add_vectors_produces_same_results_as_add(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """add_vectors(provider.embed(texts)) produces the same index as add(texts)."""
        meta = [_make_meta("doc.md")]
        texts = ["hello world"]

        index_via_add = VectorIndex(mock_provider)
        index_via_add.add(texts, meta)

        index_via_add_vectors = VectorIndex(mock_provider)
        raw = mock_provider.embed(texts)
        index_via_add_vectors.add_vectors(raw, meta)

        # Both indexes should return the same top result for the same query.
        results_add = index_via_add.search("hello world")
        results_add_vectors = index_via_add_vectors.search("hello world")
        assert len(results_add) == len(results_add_vectors) == 1
        assert results_add[0]["path"] == results_add_vectors[0]["path"]


class TestVectorIndexSearch:
    def test_search_returns_results(self, mock_provider: MockEmbeddingProvider) -> None:
        """search() returns non-empty results with metadata and score after add()."""
        index = VectorIndex(mock_provider)
        texts = ["hello world", "foo bar", "something else"]
        meta = [_make_meta(f"note{i}.md") for i in range(3)]
        index.add(texts, meta)

        results = index.search("hello world")

        assert len(results) > 0
        first = results[0]
        assert "score" in first
        assert isinstance(first["score"], float)
        # All required metadata keys should be present.
        for key in _METADATA_KEYS:
            assert key in first

    def test_search_ranking(self, mock_provider: MockEmbeddingProvider) -> None:
        """The text that matches the query scores highest."""
        index = VectorIndex(mock_provider)
        target_text = "machine learning algorithms"
        other_texts = ["cooking recipes", "travel destinations", "sports news"]
        all_texts = [target_text, *other_texts]
        meta = [_make_meta(f"doc{i}.md") for i in range(len(all_texts))]
        index.add(all_texts, meta)

        results = index.search(target_text, limit=len(all_texts))

        assert len(results) > 0
        # The exact same text embedded should score highest.
        assert results[0]["content"] == "Content for doc0.md section None"

    def test_search_empty_index_returns_empty(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Searching an empty index returns an empty list."""
        index = VectorIndex(mock_provider)
        results = index.search("anything")
        assert results == []

    def test_search_limit_respected(self, mock_provider: MockEmbeddingProvider) -> None:
        """search() returns at most limit results."""
        index = VectorIndex(mock_provider)
        texts = [f"document {i}" for i in range(10)]
        meta = [_make_meta(f"doc{i}.md") for i in range(10)]
        index.add(texts, meta)

        results = index.search("document", limit=3)

        assert len(results) <= 3

    def test_metadata_preserved(self, mock_provider: MockEmbeddingProvider) -> None:
        """All metadata fields are preserved and returned in search results."""
        index = VectorIndex(mock_provider)
        specific_meta = {
            "path": "journal/2024.md",
            "title": "My Journal",
            "folder": "journal",
            "heading": "Introduction",
            "content": "This is the intro section",
        }
        index.add(["This is the intro section"], [specific_meta])

        results = index.search("intro section")

        assert len(results) == 1
        result = results[0]
        assert result["path"] == "journal/2024.md"
        assert result["title"] == "My Journal"
        assert result["folder"] == "journal"
        assert result["heading"] == "Introduction"
        assert result["content"] == "This is the intro section"
        assert "score" in result


class TestVectorIndexDelete:
    def test_delete_by_path_reduces_count(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """delete_by_path() removes rows and decrements count."""
        index = VectorIndex(mock_provider)
        index.add(
            ["alpha", "beta", "gamma"],
            [_make_meta("a.md"), _make_meta("b.md"), _make_meta("c.md")],
        )

        removed = index.delete_by_path("b.md")

        assert removed == 1
        assert index.count == 2

    def test_delete_by_path_removes_from_search(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Deleted document's path does not appear in subsequent search results."""
        index = VectorIndex(mock_provider)
        index.add(
            ["alpha content", "beta content"],
            [_make_meta("a.md"), _make_meta("b.md")],
        )
        index.delete_by_path("a.md")

        results = index.search("alpha content", limit=10)

        paths = [r["path"] for r in results]
        assert "a.md" not in paths

    def test_delete_all_chunks_for_path(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """delete_by_path() removes all chunks belonging to the given path."""
        index = VectorIndex(mock_provider)
        # Three chunks for "multi.md", one for "other.md".
        index.add(
            ["chunk one", "chunk two", "chunk three", "other content"],
            [
                _make_meta("multi.md", heading="Section 1"),
                _make_meta("multi.md", heading="Section 2"),
                _make_meta("multi.md", heading="Section 3"),
                _make_meta("other.md"),
            ],
        )

        removed = index.delete_by_path("multi.md")

        assert removed == 3
        assert index.count == 1

    def test_delete_nonexistent_path_returns_zero(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """delete_by_path() on a path not in the index returns 0."""
        index = VectorIndex(mock_provider)
        index.add(["content"], [_make_meta("a.md")])

        removed = index.delete_by_path("nonexistent.md")

        assert removed == 0
        assert index.count == 1

    def test_delete_only_path_empties_index(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """Deleting the only path resets the index to empty."""
        index = VectorIndex(mock_provider)
        index.add(["solo"], [_make_meta("solo.md")])

        index.delete_by_path("solo.md")

        assert index.count == 0
        # Search on empty index should not crash.
        assert index.search("solo") == []


class TestVectorIndexPersistence:
    def test_save_load_roundtrip(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """Saving and loading preserves count and search results."""
        index = VectorIndex(mock_provider)
        index.add(
            ["north star", "southern cross", "big dipper"],
            [
                _make_meta("stars.md", heading="North"),
                _make_meta("stars.md", heading="South"),
                _make_meta("stars.md", heading="Other"),
            ],
        )

        base = tmp_path / "embeddings"
        index.save(base)

        loaded = VectorIndex.load(base, mock_provider)

        assert loaded.count == index.count
        results = loaded.search("north star", limit=3)
        assert len(results) > 0
        paths = {r["path"] for r in results}
        assert "stars.md" in paths

    def test_save_empty_index(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """Saving and loading an empty index does not crash."""
        index = VectorIndex(mock_provider)
        base = tmp_path / "empty_embeddings"

        index.save(base)

        loaded = VectorIndex.load(base, mock_provider)
        assert loaded.count == 0
        assert loaded.search("anything") == []

    def test_save_creates_one_npz_file(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """save() writes one .npz file and no legacy sidecars (AGO-1046)."""
        index = VectorIndex(mock_provider)
        index.add(["hello"], [_make_meta("hello.md")])
        base = tmp_path / "idx"

        index.save(base)

        assert sorted(p.name for p in tmp_path.iterdir()) == ["idx.npz"]

    def test_load_missing_file_raises(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """load() raises FileNotFoundError when sidecar files are missing."""
        base = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError):
            VectorIndex.load(base, mock_provider)

    def test_save_load_metadata_integrity(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """All metadata fields survive a save/load cycle unchanged."""
        original_meta = {
            "path": "projects/report.md",
            "title": "Annual Report",
            "folder": "projects",
            "heading": "Executive Summary",
            "content": "Key findings from the year",
        }
        index = VectorIndex(mock_provider)
        index.add(["Key findings from the year"], [original_meta])

        base = tmp_path / "meta_check"
        index.save(base)
        loaded = VectorIndex.load(base, mock_provider)

        results = loaded.search("Key findings", limit=1)
        assert len(results) == 1
        result = results[0]
        for key, expected in original_meta.items():
            assert result[key] == expected

    def test_load_legacy_json_list_payload(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """load() accepts legacy JSON list metadata format."""
        index = VectorIndex(mock_provider)
        index.add(["legacy"], [_make_meta("legacy.md")])
        base = tmp_path / "legacy_idx"
        _write_legacy_pair(index, base, payload=[_make_meta("legacy.md")])

        loaded = VectorIndex.load(base, mock_provider)
        assert loaded.count == 1

    def test_load_raises_on_provider_model_mismatch(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """load() raises compatibility error when provider/model identity differs.

        Against the legacy pair; the new file's twin is in TestSnapshotFile.
        """
        index = VectorIndex(mock_provider)
        index.add(["alpha"], [_make_meta("alpha.md")])
        base = tmp_path / "compat_idx"
        _write_legacy_pair(index, base)

        json_path = tmp_path / "compat_idx.json"
        with json_path.open(encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["index_metadata"]["provider"] = "different-provider"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)

        with pytest.raises(VectorIndexCompatibilityError, match="mismatch"):
            VectorIndex.load(base, mock_provider)


class TestSearchByPath:
    """Tests for VectorIndex.search_by_path."""

    def test_returns_similar_from_other_docs(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """search_by_path returns chunks from other documents, not self."""
        index = VectorIndex(mock_provider)
        index.add(
            ["doc A content", "doc B content", "doc C content"],
            [_make_meta("a.md"), _make_meta("b.md"), _make_meta("c.md")],
        )
        results = index.search_by_path("a.md", limit=5)
        paths = {r["path"] for r in results}
        assert "a.md" not in paths
        assert len(results) == 2  # b.md and c.md

    def test_returns_empty_for_nonexistent_path(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """search_by_path returns [] if path has no stored embeddings."""
        index = VectorIndex(mock_provider)
        index.add(["content"], [_make_meta("a.md")])
        assert index.search_by_path("nonexistent.md") == []

    def test_returns_empty_for_empty_index(
        self, mock_provider: MockEmbeddingProvider
    ) -> None:
        """search_by_path returns [] on empty index."""
        index = VectorIndex(mock_provider)
        assert index.search_by_path("any.md") == []

    def test_multi_chunk_averaging(self, mock_provider: MockEmbeddingProvider) -> None:
        """Document with multiple chunks uses mean vector for similarity."""
        index = VectorIndex(mock_provider)
        # doc_a has 2 chunks, doc_b has 1
        index.add(
            ["chunk1 of a", "chunk2 of a", "content of b"],
            [
                _make_meta("a.md", "H1"),
                _make_meta("a.md", "H2"),
                _make_meta("b.md"),
            ],
        )
        results = index.search_by_path("a.md", limit=5)
        assert len(results) == 1
        assert results[0]["path"] == "b.md"
        assert "score" in results[0]

    def test_respects_limit(self, mock_provider: MockEmbeddingProvider) -> None:
        """search_by_path respects the limit parameter."""
        index = VectorIndex(mock_provider)
        texts = [f"doc {i}" for i in range(5)]
        meta = [_make_meta(f"doc{i}.md") for i in range(5)]
        index.add(texts, meta)
        results = index.search_by_path("doc0.md", limit=2)
        assert len(results) == 2


# ---------------------------------------------------------------------------
# One snapshot file, replaced atomically (AGO-1046 step 1)
# ---------------------------------------------------------------------------


def _write_legacy_pair(index: VectorIndex, base: Path, *, payload=None) -> None:
    """Write *index* in the pre-AGO-1046 two-file format (``.npy`` + ``.json``)."""
    import numpy as np

    np.save(str(base.with_suffix(".npy")), index._embeddings)
    if payload is None:
        payload = {
            "rows": index._metadata,
            "index_metadata": {
                "provider": index._provider.provider_name,
                "model": index._provider.model_name,
                "dimension": int(index._embeddings.shape[1]),
            },
        }
    with base.with_suffix(".json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)


class _ArrayWriteHook:
    """Stand-in for ``vector_index.np`` that intercepts the matrix write.

    Every attribute delegates to numpy, except ``save`` / ``savez`` (the
    two ways an implementation can write the matrix), which call
    ``on_write(target)`` before delegating, or after it when ``after``.
    ``on_write`` may raise.
    """

    def __init__(self, on_write, *, after: bool = False) -> None:
        import numpy as np

        self._np = np
        self._on_write = on_write
        self._after = after

    def __getattr__(self, name: str):
        return getattr(self._np, name)

    def _write(self, fn, target, *args, **kwargs):
        if not self._after:
            self._on_write(target)
        result = fn(target, *args, **kwargs)
        if self._after:
            self._on_write(target)
        return result

    def save(self, target, *args, **kwargs):
        return self._write(self._np.save, target, *args, **kwargs)

    def savez(self, target, *args, **kwargs):
        return self._write(self._np.savez, target, *args, **kwargs)


def _assert_whole_index(loaded: VectorIndex, writers: list[VectorIndex]) -> None:
    """Every loaded row's vector is the one its writer embedded for its content."""
    import hashlib

    import numpy as np

    expected = {}
    for n, w in enumerate(writers):
        for meta, vec in zip(w._metadata, w._embeddings, strict=True):
            expected[hashlib.sha256(meta["content"].encode()).hexdigest()] = (n, vec)
    assert loaded.count > 0
    assert loaded._embeddings.shape[0] == loaded.count
    owners = set()
    for i, meta in enumerate(loaded._metadata):
        key = hashlib.sha256(meta["content"].encode()).hexdigest()
        owner, vec = expected[key]
        assert np.array_equal(loaded._embeddings[i], vec), (
            f"row {i} ({meta['path']}) carries another writer's vector"
        )
        owners.add(owner)
    assert len(owners) == 1, f"rows from more than one writer: {owners}"
    assert loaded.count == writers[owners.pop()].count


class TestSnapshotFile:
    def test_alternating_writers_never_load_a_mixed_index(
        self,
        mock_provider: MockEmbeddingProvider,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """D3: two writers with equal row counts interleave; a load is one whole index."""
        import markdown_vault_mcp.vector_index as vi_mod

        a = VectorIndex(mock_provider)
        a.add(["a one", "a two"], [_make_meta("A/1.md"), _make_meta("A/2.md")])
        b = VectorIndex(mock_provider)
        b.add(["b one", "b two"], [_make_meta("B/1.md"), _make_meta("B/2.md")])
        base = tmp_path / "embeddings"

        for first, second in [(a, b), (b, a), (a, b), (b, a)]:
            fired = {"done": False}

            def interleave(_target, second=second, fired=fired) -> None:
                # Once the first writer's matrix is written, the second
                # writer saves whole before the first finishes (a task roll).
                if not fired["done"]:
                    fired["done"] = True
                    second.save(base)

            monkeypatch.setattr(vi_mod, "np", _ArrayWriteHook(interleave, after=True))
            first.save(base)
            monkeypatch.undo()

            loaded = VectorIndex.load(base, mock_provider)
            _assert_whole_index(loaded, [a, b])

    def test_save_interrupted_mid_write_keeps_previous_snapshot(
        self,
        mock_provider: MockEmbeddingProvider,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """D3b: a save that dies mid-write leaves the previous snapshot readable."""
        import markdown_vault_mcp.vector_index as vi_mod

        first = VectorIndex(mock_provider)
        first.add(["kept one", "kept two"], [_make_meta("k1.md"), _make_meta("k2.md")])
        base = tmp_path / "embeddings"
        first.save(base)

        second = VectorIndex(mock_provider)
        second.add(["lost"], [_make_meta("lost.md")])

        def die_mid_write(target) -> None:
            if isinstance(target, str):
                with open(target, "wb") as fh:  # noqa: PTH123 — np.save's own target
                    fh.write(b"\x93NUMPY partial")
            else:
                target.write(b"PK partial")
            raise OSError("No space left on device")

        monkeypatch.setattr(vi_mod, "np", _ArrayWriteHook(die_mid_write))
        with pytest.raises(OSError, match="No space"):
            second.save(base)
        monkeypatch.undo()

        loaded = VectorIndex.load(base, mock_provider)
        assert [m["path"] for m in loaded._metadata] == ["k1.md", "k2.md"]
        _assert_whole_index(loaded, [first])
        assert not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]

    def test_save_writes_one_npz_named_by_snapshot_path(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """One file, whatever suffix the configured base carries."""
        from markdown_vault_mcp.vector_index import snapshot_path

        index = VectorIndex(mock_provider)
        index.add(["hello"], [_make_meta("hello.md")])
        for base in (tmp_path / "idx", tmp_path / "embeddings.npy"):
            index.save(base)
            assert snapshot_path(base) == base.with_suffix(".npz")
            assert snapshot_path(base).exists()
            assert not base.with_suffix(".json").exists()
            assert VectorIndex.load(base, mock_provider).count == 1

    def test_load_falls_back_to_legacy_pair(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """An upstream user's ``.npy`` + ``.json`` pair still loads."""
        index = VectorIndex(mock_provider)
        index.add(
            ["legacy one", "legacy two"], [_make_meta("l1.md"), _make_meta("l2.md")]
        )
        base = tmp_path / "embeddings"
        _write_legacy_pair(index, base)

        loaded = VectorIndex.load(base, mock_provider)
        _assert_whole_index(loaded, [index])

        # The next save writes the new file, which wins from then on.
        loaded.delete_by_path("l2.md")
        loaded.save(base)
        assert VectorIndex.load(base, mock_provider).count == 1

    def test_load_npz_raises_on_provider_model_mismatch(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        """Control: the provider/model guard holds for the new file too."""
        import numpy as np

        from markdown_vault_mcp.vector_index import snapshot_path

        index = VectorIndex(mock_provider)
        index.add(["alpha"], [_make_meta("alpha.md")])
        base = tmp_path / "compat_idx"
        index.save(base)

        with np.load(snapshot_path(base), allow_pickle=False) as z:
            matrix = z["matrix"]
            payload = json.loads(z["meta"].tobytes().decode("utf-8"))
        payload["index_metadata"]["model"] = "another-model"
        meta = np.frombuffer(json.dumps(payload).encode("utf-8"), dtype=np.uint8)
        with snapshot_path(base).open("wb") as fh:
            np.savez(fh, matrix=matrix, meta=meta)

        with pytest.raises(VectorIndexCompatibilityError, match="mismatch"):
            VectorIndex.load(base, mock_provider)


class TestRowCountGuard:
    """A matrix whose row count differs from its rows is never saved or used."""

    def test_save_refuses_a_misaligned_index(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path
    ) -> None:
        from markdown_vault_mcp.vector_index import snapshot_path

        index = VectorIndex(mock_provider)
        index.add(["one", "two"], [_make_meta("a.md"), _make_meta("b.md")])
        index._metadata.pop()
        with pytest.raises(ValueError, match="rows"):
            index.save(tmp_path / "embeddings")
        assert not snapshot_path(tmp_path / "embeddings").exists()

    @pytest.mark.parametrize("fmt", ["npz", "legacy"])
    def test_load_treats_a_misaligned_file_as_incompatible(
        self, mock_provider: MockEmbeddingProvider, tmp_path: Path, fmt: str
    ) -> None:
        import numpy as np

        from markdown_vault_mcp.vector_index import snapshot_path

        index = VectorIndex(mock_provider)
        index.add(["one", "two"], [_make_meta("a.md"), _make_meta("b.md")])
        base = tmp_path / "embeddings"
        payload = {
            "rows": index._metadata[:1],
            "index_metadata": {
                "provider": mock_provider.provider_name,
                "model": mock_provider.model_name,
                "dimension": int(index._embeddings.shape[1]),
            },
        }
        if fmt == "npz":
            meta = np.frombuffer(json.dumps(payload).encode(), dtype=np.uint8)
            with snapshot_path(base).open("wb") as fh:
                np.savez(fh, matrix=index._embeddings, meta=meta)
        else:
            _write_legacy_pair(index, base, payload=payload)

        with pytest.raises(VectorIndexCompatibilityError, match="rows"):
            VectorIndex.load(base, mock_provider)
