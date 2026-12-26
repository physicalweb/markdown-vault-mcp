"""Index work hands its freed memory back to the operating system (AGO-1141)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.utils import memory
from tests.conftest import MockEmbeddingProvider

if TYPE_CHECKING:
    from collections.abc import Iterator


def _rss_mb() -> float:
    with Path("/proc/self/statm").open() as fh:
        return int(fh.read().split()[1]) * 4096 / 1048576


def _fragment() -> list[bytes]:
    """Free 80 MB of small blocks, keeping one in fifty so no heap end is free."""
    blocks = [bytes(1500) for _ in range(56_000)]
    return blocks[::50]


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_freed_memory_goes_back() -> None:
    """The control: without the call, the process keeps the freed space."""
    if memory._malloc_trim() is None:
        pytest.skip("this C library has no malloc_trim")
    memory.release_free_memory()
    before = _rss_mb()
    kept = _fragment()
    held = _rss_mb() - before
    assert memory.release_free_memory() is True
    after = _rss_mb() - before
    assert held > 60, held
    assert after < held / 3, (held, after)
    assert len(kept) == 1120


def test_no_malloc_trim_is_no_error(monkeypatch: pytest.MonkeyPatch) -> None:
    memory._malloc_trim.cache_clear()
    monkeypatch.setattr(ctypes, "CDLL", lambda _: object())
    try:
        assert memory.release_free_memory() is False
    finally:
        memory._malloc_trim.cache_clear()


@pytest.fixture
def trims(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    calls: list[str] = []

    def record() -> bool:
        calls.append("trim")
        return True

    monkeypatch.setattr(memory, "release_free_memory", record)
    monkeypatch.setattr("markdown_vault_mcp.managers.index.release_free_memory", record)
    yield calls


def test_each_kind_of_index_work_trims_once_it_ends(
    tmp_path: Path, trims: list[str]
) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a.md").write_text("# A\n\none\n")
    col = Collection(
        source_dir=vault,
        embeddings_path=tmp_path / "vectors",
        embedding_provider=MockEmbeddingProvider(),
    )

    def count(work: Any) -> int:
        trims.clear()
        work()
        return len(trims)

    index = col._index_mgr
    try:
        assert count(index.build_index) == 1
        assert count(index.build_embeddings) >= 1
        (vault / "a.md").write_text("# A\n\ntwo\n")
        assert count(index.reindex) == 1
        index.mark_dirty("a.md")
        assert count(index.flush_dirty_embeddings) == 1
        # Every semantic search flushes first: nothing dirty, nothing trimmed.
        assert count(index.flush_dirty_embeddings) == 0
    finally:
        col.close()


def test_it_trims_when_the_work_raises(trims: list[str]) -> None:
    @memory.releases_free_memory
    def fails() -> None:
        raise ValueError("x")

    with pytest.raises(ValueError, match="x"):
        fails()
    assert trims == ["trim"]
