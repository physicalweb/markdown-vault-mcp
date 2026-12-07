"""The server's startup embedding build runs in the background and fails soft (AGO-932).

A fresh docs-server task used to re-embed the whole vault inside the
lifespan; a provider out of credits ended the process.  Now the build runs
on a thread into an index of its own: keyword search answers at once,
semantic search refuses with a named reason until the swap, a failure is
logged loudly and retried on a bounded backoff, and writes and pulls made
during the build are folded in after the swap.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from markdown_vault_mcp._server_deps import make_collection_lifespan
from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.exceptions import SemanticSearchUnavailableError
from markdown_vault_mcp.managers import index as index_module
from markdown_vault_mcp.managers.index import _startup_retry_delay
from markdown_vault_mcp.providers import EmbeddingQuotaError, EmbeddingRateLimitError
from tests.conftest import MockEmbeddingProvider

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class _ControlledProvider(MockEmbeddingProvider):
    """A mock provider that can be made to fail, or held at a gate."""

    def __init__(self) -> None:
        super().__init__()
        self.fail: BaseException | None = None
        # When set, ``fail`` is raised only this many more times.
        self.fail_times: int | None = None
        self.gate: threading.Event | None = None
        self.calls = 0
        self.entered = threading.Event()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10), "test gate never opened"
        if self.fail is not None:
            if self.fail_times is None:
                raise self.fail
            if self.fail_times > 0:
                self.fail_times -= 1
                raise self.fail
        self.calls += 1
        return super().embed(texts)


def _wait_for(pred: Callable[[], bool], timeout: float = 10.0) -> None:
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
    (root / "alpha.md").write_text("# Alpha\n\nApples grow on trees.\n")
    (root / "beta.md").write_text("# Beta\n\nBananas are yellow.\n")
    (root / "gamma.md").write_text("# Gamma\n\nGrapes come in bunches.\n")
    return root


@pytest.fixture()
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_module, "_STARTUP_RETRY_DELAYS_S", (0.05,))
    monkeypatch.setattr(index_module, "_QUOTA_RETRY_DELAY_S", 0.05)
    monkeypatch.setattr(index_module, "_RATE_LIMIT_BATCH_DELAYS_S", (0.01, 0.01))


def _collection(
    vault: Path,
    tmp_path: Path,
    provider: _ControlledProvider,
    exclude_patterns: list[str] | None = None,
) -> Collection:
    col = Collection(
        source_dir=vault,
        embedding_provider=provider,
        embeddings_path=tmp_path / "vectors",
        read_only=False,
        exclude_patterns=exclude_patterns,
    )
    col.build_index()
    return col


def _state(col: Collection) -> str:
    return col.embeddings_status()["state"]


def _vector_rows(col: Collection) -> list[dict]:
    vectors = col._vectors
    assert vectors is not None
    return list(vectors._metadata)


class TestRetrySchedule:
    def test_backoff_then_hourly(self) -> None:
        delays = [_startup_retry_delay(n, quota_seen=False) for n in range(1, 6)]
        assert delays == [300, 900, 3600, 3600, 3600]

    def test_quota_is_hourly_from_the_first_failure(self) -> None:
        delays = [_startup_retry_delay(n, quota_seen=True) for n in range(1, 4)]
        assert delays == [3600, 3600, 3600]


class TestStartupBuildFailsSoft:
    @pytest.mark.usefixtures("fast_retries")
    def test_quota_error_degrades_to_keyword_and_names_the_state(
        self, vault: Path, tmp_path: Path, caplog
    ) -> None:
        caplog.set_level(logging.INFO, logger="markdown_vault_mcp.managers.index")
        provider = _ControlledProvider()
        provider.fail = EmbeddingQuotaError("OpenAI API error 429: insufficient_quota")
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "retrying")

            assert col.stats().semantic_search_available is False
            status = col.embeddings_status()
            assert status["available"] is False
            assert col.search("bananas", mode="keyword")
            for mode in ("semantic", "hybrid"):
                with pytest.raises(
                    SemanticSearchUnavailableError,
                    match=r"could not be built at startup \(EmbeddingQuotaError\)",
                ):
                    col.search("bananas", mode=mode)
            with pytest.raises(SemanticSearchUnavailableError):
                col.get_similar("alpha.md")
            # get_context treats the refusal as "no similar notes".
            assert col.get_context("alpha.md").similar == []
            with pytest.raises(SemanticSearchUnavailableError):
                col.build_embeddings()
            # No index was made live or written while gated.
            assert col._vectors is None
            assert not (tmp_path / "vectors.npz").exists()
            assert "EMBEDDINGS UNAVAILABLE at startup" in caplog.text

            # The balance is topped up: the next retry succeeds.
            provider.fail = None
            _wait_for(lambda: _state(col) == "ready")
            assert col.stats().semantic_search_available is True
            assert col.embeddings_status()["available"] is True
            assert col.search("bananas", mode="semantic")
            assert (tmp_path / "vectors.npz").exists()
            assert "EMBEDDINGS READY after retry" in caplog.text
        finally:
            col.close()

    def test_quota_error_retries_on_the_quota_schedule(
        self, vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After a quota refusal the wait is the quota delay, not the short backoff."""
        monkeypatch.setattr(index_module, "_STARTUP_RETRY_DELAYS_S", (60,))
        monkeypatch.setattr(index_module, "_QUOTA_RETRY_DELAY_S", 0.05)
        # No in-batch re-send: a rate limit ends the attempt at once.
        monkeypatch.setattr(index_module, "_RATE_LIMIT_BATCH_DELAYS_S", ())
        provider = _ControlledProvider()
        provider.fail = EmbeddingQuotaError("OpenAI API error 429: insufficient_quota")
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "retrying")
            # A later rate limit does not tighten the schedule either.
            provider.fail = EmbeddingRateLimitError("OpenAI API error 429: rate")
            time.sleep(0.2)
            provider.fail = None
            _wait_for(lambda: _state(col) == "ready", timeout=5.0)
        finally:
            col.close()

    @pytest.mark.usefixtures("fast_retries")
    def test_lifespan_comes_up_when_the_provider_is_out_of_credits(
        self, vault: Path, tmp_path: Path
    ) -> None:
        """Revision 19's failure: the lifespan no longer raises out of startup."""
        import asyncio

        provider = _ControlledProvider()
        provider.fail = EmbeddingQuotaError("OpenAI API error 429: insufficient_quota")
        config = MagicMock()
        config.source_dir = vault
        config.to_collection_kwargs.return_value = {
            "source_dir": vault,
            "embedding_provider": provider,
            "embeddings_path": tmp_path / "vectors",
        }

        async def run() -> None:
            async with make_collection_lifespan(config)(MagicMock()) as ctx:
                col = ctx["collection"]
                await asyncio.to_thread(_wait_for, lambda: _state(col) == "retrying")
                assert col.search("grapes", mode="keyword")
                with pytest.raises(SemanticSearchUnavailableError):
                    col.search("grapes", mode="semantic")

        asyncio.run(run())


class TestStartupBuildSucceeds:
    def test_positive_control_ready_after_build(
        self, vault: Path, tmp_path: Path
    ) -> None:
        provider = _ControlledProvider()
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "ready")
            assert col.stats().semantic_search_available is True
            assert col.search("apples", mode="semantic")
            assert {r["path"] for r in _vector_rows(col)} == {
                "alpha.md",
                "beta.md",
                "gamma.md",
            }
        finally:
            col.close()

    def test_index_on_disk_is_loaded_not_rebuilt(
        self, vault: Path, tmp_path: Path
    ) -> None:
        first = _collection(vault, tmp_path, _ControlledProvider())
        first.build_embeddings()
        first.close()

        provider = _ControlledProvider()
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "ready")
            assert provider.calls == 0
            assert len(_vector_rows(col)) > 0
        finally:
            col.close()

    def test_without_a_startup_build_nothing_is_gated(
        self, vault: Path, tmp_path: Path
    ) -> None:
        """Library and CLI use keep the synchronous, lazy behaviour."""
        col = _collection(vault, tmp_path, _ControlledProvider())
        try:
            assert _state(col) == "idle"
            assert col.stats().semantic_search_available is True
            col.build_embeddings()
            assert col.search("apples", mode="semantic")
        finally:
            col.close()


class TestChangesDuringTheBuild:
    def test_serves_keyword_while_building_and_folds_changes_in_after_the_swap(
        self, vault: Path, tmp_path: Path
    ) -> None:
        provider = _ControlledProvider()
        provider.gate = threading.Event()
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            assert _state(col) == "building"
            assert col.search("apples", mode="keyword")
            with pytest.raises(
                SemanticSearchUnavailableError, match="still being built"
            ):
                col.search("apples", mode="semantic")
            assert col.stats().semantic_search_available is False

            # A write, an edit on disk picked up by a pull's reindex, and a
            # delete, all while the build holds the old snapshot of the vault.
            col.write("delta.md", "# Delta\n\nDates are sweet.\n")
            (vault / "beta.md").write_text("# Beta\n\nBlueberries are blue.\n")
            col.reindex()
            col.delete("gamma.md")
            col._index_mgr.flush_dirty_embeddings()  # a timer firing: no-op

            # Nothing live, nothing written, before the swap.
            assert col._vectors is None
            assert not (tmp_path / "vectors.npz").exists()

            provider.gate.set()
            _wait_for(lambda: _state(col) == "ready")
            _wait_for(lambda: not col._index_mgr._dirty_embeddings)

            rows = _vector_rows(col)
            paths = {r["path"] for r in rows}
            assert paths == {"alpha.md", "beta.md", "delta.md"}
            beta = " ".join(r["content"] for r in rows if r["path"] == "beta.md")
            assert "Blueberries" in beta
            assert "Bananas" not in beta
        finally:
            col.close()

    def test_close_stops_a_running_build(self, vault: Path, tmp_path: Path) -> None:
        for i in range(12):  # several batches of 4 chunks
            (vault / f"extra{i}.md").write_text(f"# Extra {i}\n\nFiller {i}.\n")
        provider = _ControlledProvider()
        provider.gate = threading.Event()
        col = _collection(vault, tmp_path, provider)
        col.start_background_embeddings()
        thread = col._index_mgr._startup_thread
        assert thread is not None
        assert provider.entered.wait(5)  # the first batch is in flight
        # The batch in flight finishes after close has asked the build to
        # stop; the next batch sees the stop and the build never swaps in.
        opener = threading.Timer(0.2, provider.gate.set)
        opener.start()
        col.close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert provider.calls == 1
        assert col._index_mgr.embeddings_state == "building"
        assert col._vectors is None

    def test_a_build_finishing_after_a_timed_out_close_does_not_swap(
        self, vault: Path, tmp_path: Path
    ) -> None:
        """One batch only: the stop is seen before the swap, not between batches."""
        provider = _ControlledProvider()
        provider.gate = threading.Event()
        col = _collection(vault, tmp_path, provider)
        col.start_background_embeddings()
        assert provider.entered.wait(5)
        col._index_mgr.stop_background_build(timeout=0.01)  # close's join times out
        provider.gate.set()
        thread = col._index_mgr._startup_thread
        assert thread is not None
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert provider.calls == 1
        assert col._vectors is None
        assert not (tmp_path / "vectors.npz").exists()
        col.close()


class TestExcludePatternsDuringTheBuild:
    """Review must-fix: with exclude_patterns, build_index made an index live."""

    def test_pull_during_build_is_folded_in_and_nothing_saved_before_swap(
        self, vault: Path, tmp_path: Path
    ) -> None:
        provider = _ControlledProvider()
        provider.gate = threading.Event()
        col = _collection(vault, tmp_path, provider, exclude_patterns=[".obsidian/**"])
        try:
            col.start_background_embeddings()
            assert col._vectors is None
            assert provider.entered.wait(5)
            (vault / "beta.md").write_text("# Beta\n\nBlueberries are blue.\n")
            col.reindex()  # a git pull's reindex while the build holds old beta

            assert col._vectors is None
            assert not (tmp_path / "vectors.npz").exists()
            assert "beta.md" in col._index_mgr._dirty_embeddings

            provider.gate.set()
            _wait_for(lambda: _state(col) == "ready")
            # The flush empties the dirty set before it applies the new vectors.
            _wait_for(lambda: any("Blueberries" in r["content"] for r in _vector_rows(col)))
            rows = _vector_rows(col)
            beta = " ".join(r["content"] for r in rows if r["path"] == "beta.md")
            assert "Blueberries" in beta
            assert "Bananas" not in beta
        finally:
            col.close()

    def test_doc_excluded_during_build_leaves_no_vectors(
        self, vault: Path, tmp_path: Path
    ) -> None:
        """A doc the exclude purge drops mid-build is dropped after the swap too."""
        (vault / "drafts").mkdir()
        (vault / "drafts" / "wip.md").write_text("# Wip\n\nWork in progress.\n")
        provider = _ControlledProvider()
        provider.gate = threading.Event()
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            assert provider.entered.wait(5)
            # The configuration now excludes drafts/: the next reindex purges it.
            col._index_mgr._exclude_patterns = ["drafts/**"]
            col.reindex()
            assert "drafts/wip.md" in col._index_mgr._dirty_embeddings

            provider.gate.set()
            _wait_for(lambda: _state(col) == "ready")
            _wait_for(lambda: not col._index_mgr._dirty_embeddings)
            paths = {r["path"] for r in _vector_rows(col)}
            assert "drafts/wip.md" not in paths
            assert "alpha.md" in paths
        finally:
            col.close()


@pytest.mark.usefixtures("fast_retries")
class TestRetryDetails:
    def test_state_is_building_while_a_retry_runs(
        self, vault: Path, tmp_path: Path
    ) -> None:
        provider = _ControlledProvider()
        provider.fail = EmbeddingQuotaError("OpenAI API error 429: insufficient_quota")
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "retrying")
            provider.entered.clear()
            provider.gate = threading.Event()
            provider.fail = None
            assert provider.entered.wait(5)  # the retry's batch is in flight
            assert _state(col) == "building"
            provider.gate.set()
            _wait_for(lambda: _state(col) == "ready")
        finally:
            col.close()

    def test_a_rate_limited_batch_is_resent_within_the_build(
        self, vault: Path, tmp_path: Path, caplog
    ) -> None:
        caplog.set_level(logging.INFO, logger="markdown_vault_mcp.managers.index")
        provider = _ControlledProvider()
        provider.fail = EmbeddingRateLimitError("OpenAI API error 429: rate")
        provider.fail_times = 2
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "ready")
            assert "rate limited at chunks" in caplog.text
            assert "EMBEDDINGS UNAVAILABLE" not in caplog.text
            assert len(_vector_rows(col)) == 3
        finally:
            col.close()

    def test_rate_limit_past_the_last_resend_ends_the_attempt(
        self, vault: Path, tmp_path: Path, caplog
    ) -> None:
        caplog.set_level(logging.INFO, logger="markdown_vault_mcp.managers.index")
        provider = _ControlledProvider()
        provider.fail = EmbeddingRateLimitError("OpenAI API error 429: rate")
        provider.fail_times = 3  # two re-sends allowed by fast_retries
        col = _collection(vault, tmp_path, provider)
        try:
            col.start_background_embeddings()
            _wait_for(lambda: _state(col) == "ready")
            assert "EMBEDDINGS UNAVAILABLE at startup (attempt 1)" in caplog.text
            assert "EmbeddingRateLimitError" in caplog.text
            assert "EMBEDDINGS READY after retry" in caplog.text
        finally:
            col.close()
