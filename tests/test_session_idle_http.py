"""Abandoned MCP sessions are closed once idle, so memory stays flat (AGO-1141).

A client that opens a stateful session and never sends DELETE (it was killed,
or dropped the connection) left the session in the SDK's table for the life of
the process: measured at about 0.14 MB each on the docs server, rising without
bound.  ``serve`` now sets the SDK's ``session_idle_timeout`` (mcp>=1.27).
These tests run the app ``serve`` builds under uvicorn, as
``test_event_store_http`` does.
"""

from __future__ import annotations

import gc
import time
import tracemalloc
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import httpx
import pytest

from markdown_vault_mcp._cli_impl import _build_parser, _cmd_serve
from tests.test_event_store_http import (
    HEADERS,
    PROTOCOL,
    _answered,
    _initialize,
    _serving,
    _tiny_server,
)

if TYPE_CHECKING:
    from pathlib import Path

SESSIONS = 200


def _build_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, idle: str | None
) -> Any:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True)
    monkeypatch.setenv("MARKDOWN_VAULT_MCP_SOURCE_DIR", str(vault))
    monkeypatch.delenv("MARKDOWN_VAULT_MCP_EVENT_STORE_URL", raising=False)
    if idle is None:
        monkeypatch.delenv("MARKDOWN_VAULT_MCP_SESSION_IDLE_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("MARKDOWN_VAULT_MCP_SESSION_IDLE_TIMEOUT_S", idle)
    captured: dict[str, Any] = {}
    with (
        patch("markdown_vault_mcp.server.make_server", side_effect=_tiny_server),
        patch("uvicorn.run", side_effect=lambda app, **_: captured.update(app=app)),
    ):
        _cmd_serve(_build_parser().parse_args(["serve", "--transport", "http"]))
    return captured["app"]


def _manager(app: Any) -> Any:
    for route in app.routes:
        manager = getattr(getattr(route, "endpoint", None), "session_manager", None)
        if manager is not None:
            return manager
    raise AssertionError("no session manager")


def _abandon(url: str) -> str:
    """Open a session, finish the handshake, and walk away without DELETE."""
    sid, _, msgs = _initialize(url)
    assert sid and _answered(msgs)
    r = httpx.post(
        url,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers={**HEADERS, "mcp-session-id": sid, "mcp-protocol-version": PROTOCOL},
        timeout=5,
    )
    assert r.status_code == 202
    return sid


def _wait_for(cond: Any, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def _traced_growth(app: Any, url: str, settle: float) -> tuple[int, int]:
    """Traced bytes held after SESSIONS abandoned sessions, and sessions left."""
    for _ in range(5):  # warm up imports and caches before the baseline
        _abandon(url)
    _wait_for(lambda: not _manager(app)._server_instances, settle)
    gc.collect()
    before = tracemalloc.get_traced_memory()[0]
    for _ in range(SESSIONS):
        _abandon(url)
    _wait_for(lambda: not _manager(app)._server_instances, settle)
    gc.collect()
    return tracemalloc.get_traced_memory()[0] - before, len(
        _manager(app)._server_instances
    )


def test_default_is_thirty_minutes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_app(monkeypatch, tmp_path, None)
    with _serving(app):
        assert _manager(app).session_idle_timeout == 1800.0


def test_zero_turns_it_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    app = _build_app(monkeypatch, tmp_path, "0")
    with _serving(app):
        assert _manager(app).session_idle_timeout is None


def test_abandoned_sessions_are_closed_and_memory_is_flat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """200 abandoned sessions: none left, and traced memory back near baseline.

    The control (reaping off) shows the instrument sees the leak: every
    session stays, and memory grows by tens of KB per session.
    """
    tracemalloc.start()
    try:
        app = _build_app(monkeypatch, tmp_path, "0.5")
        with _serving(app) as url:
            grown, left = _traced_growth(app, url, settle=5)
            # A closed session answers 404, as the spec asks.
            sid = _abandon(url)
            assert _wait_for(lambda: sid not in _manager(app)._server_instances, 5)
            r = httpx.post(
                url,
                json={"jsonrpc": "2.0", "id": 9, "method": "tools/list"},
                headers={**HEADERS, "mcp-session-id": sid},
                timeout=5,
            )
            assert r.status_code == 404
        control_app = _build_app(monkeypatch, tmp_path / "c", "0")
        with _serving(control_app) as url:
            control_grown, control_left = _traced_growth(control_app, url, settle=0)
    finally:
        tracemalloc.stop()

    assert left == 0
    assert control_left == SESSIONS + 5
    assert control_grown > SESSIONS * 20_000
    assert grown < control_grown / 10
    print(f"reaped: {grown} B over {SESSIONS}; control: {control_grown} B")


def test_an_active_session_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Requests push the deadline back: a session used every 0.3 s outlives 1 s."""
    app = _build_app(monkeypatch, tmp_path, "1")
    with _serving(app) as url:
        sid = _abandon(url)
        session = {**HEADERS, "mcp-session-id": sid, "mcp-protocol-version": PROTOCOL}
        for i in range(10):
            time.sleep(0.3)
            r = httpx.post(
                url,
                json={"jsonrpc": "2.0", "id": i + 1, "method": "tools/list"},
                headers=session,
                timeout=5,
            )
            assert r.status_code == 200, r.text
        assert sid in _manager(app)._server_instances


def _close(url: str) -> str:
    """Open a session and close it as a well-behaved client does, with DELETE."""
    sid = _abandon(url)
    r = httpx.delete(
        url,
        headers={**HEADERS, "mcp-session-id": sid, "mcp-protocol-version": PROTOCOL},
        timeout=5,
    )
    assert r.status_code == 200
    return sid


@pytest.mark.parametrize("idle", [None, "0"])
def test_a_closed_session_leaves_the_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, idle: str | None
) -> None:
    """DELETE drops the session once answered, whatever the idle timeout is.

    The SDK's own clean-up skips a session that is already terminated, and its
    idle clean-up only runs for one that timed out, so each closed session
    stayed in the table for the life of the process (mcp 1.27 to 1.29; 1.30 drops it).
    """
    app = _build_app(monkeypatch, tmp_path, idle)
    with _serving(app) as url:
        kept = _abandon(url)
        closed = [_close(url) for _ in range(5)]
        manager = _manager(app)
        # Dropped just after the 200 has gone out, so the answer can come first.
        assert _wait_for(lambda: list(manager._server_instances) == [kept], 1)
        assert not set(closed) & set(manager._session_owners)
        for sid, status in ((closed[0], 404), (kept, 200)):
            r = httpx.post(
                url,
                json={"jsonrpc": "2.0", "id": 9, "method": "tools/list"},
                headers={**HEADERS, "mcp-session-id": sid},
                timeout=5,
            )
            assert r.status_code == status, r.text
