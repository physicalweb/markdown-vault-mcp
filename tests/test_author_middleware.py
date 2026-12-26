"""Tests for ``GitAuthorAttributionMiddleware``.

Covers the two attribution sources:
1. ``participant_id`` arg from the tool call (honor-system; primary)
2. Auth0 OIDC subject from the validated access token (fallback)

Plus mapping-file loading edge cases (entries with auth0_subject vs
participant_id, malformed entries, default fallback).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from markdown_vault_mcp import _author_context
from markdown_vault_mcp._author_middleware import (
    GitAuthorAttributionMiddleware,
    _Identity,
)

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# Mapping loader
# ---------------------------------------------------------------------------


def _write_mapping(tmp_path: Path, content: str) -> Path:
    """Helper: write a YAML mapping file under ``tmp_path``."""
    p = tmp_path / "mapping.yaml"
    p.write_text(content, encoding="utf-8")
    return p


def test_load_accepts_auth0_subject_entries(tmp_path: Path) -> None:
    mapping = _write_mapping(
        tmp_path,
        """
mappings:
  - auth0_subject: "google-oauth2|abc"
    git_name: "Arnon Zangvil"
    git_email: "zangvil@gmail.com"
""",
    )
    mw = GitAuthorAttributionMiddleware(mapping)
    assert mw._by_subject == {
        "google-oauth2|abc": _Identity("Arnon Zangvil", "zangvil@gmail.com")
    }
    assert mw._by_participant == {}


def test_load_accepts_participant_id_entries(tmp_path: Path) -> None:
    mapping = _write_mapping(
        tmp_path,
        """
mappings:
  - participant_id: "ki"
    git_name: "Ki"
    git_email: "ki@personas.agora.local"
  - participant_id: "lin"
    git_name: "Lín"
    git_email: "lin@personas.agora.local"
""",
    )
    mw = GitAuthorAttributionMiddleware(mapping)
    assert mw._by_participant == {
        "ki": _Identity("Ki", "ki@personas.agora.local"),
        "lin": _Identity("Lín", "lin@personas.agora.local"),
    }
    assert mw._by_subject == {}


def test_load_mixed_entries(tmp_path: Path) -> None:
    mapping = _write_mapping(
        tmp_path,
        """
mappings:
  - auth0_subject: "google-oauth2|abc"
    git_name: "Arnon Zangvil"
    git_email: "zangvil@gmail.com"
  - participant_id: "ki"
    git_name: "Ki"
    git_email: "ki@personas.agora.local"
default:
  git_name: "vault-bot"
  git_email: "bot@example.com"
""",
    )
    mw = GitAuthorAttributionMiddleware(mapping)
    assert "google-oauth2|abc" in mw._by_subject
    assert "ki" in mw._by_participant
    assert mw._default == _Identity("vault-bot", "bot@example.com")


def test_load_skips_malformed_entries(tmp_path: Path) -> None:
    mapping = _write_mapping(
        tmp_path,
        """
mappings:
  - git_name: "no-key"
    git_email: "no@example.com"
  - participant_id: "ki"
    git_name: "Ki"
    git_email: "ki@personas.agora.local"
""",
    )
    mw = GitAuthorAttributionMiddleware(mapping)
    assert mw._by_participant == {"ki": _Identity("Ki", "ki@personas.agora.local")}
    assert mw._by_subject == {}


def test_load_no_mapping_path_is_noop() -> None:
    mw = GitAuthorAttributionMiddleware(None)
    assert mw._by_subject == {}
    assert mw._by_participant == {}
    assert mw._default is None


# ---------------------------------------------------------------------------
# Resolution priority — participant_id beats Auth0 subject beats default
# ---------------------------------------------------------------------------


def _make_context(args: dict[str, Any] | None) -> Any:
    """Build a minimal middleware-context stub exposing ``.message.arguments``."""
    msg = MagicMock()
    msg.arguments = args
    ctx = MagicMock()
    ctx.message = msg
    return ctx


@pytest.fixture
def mw(tmp_path: Path) -> GitAuthorAttributionMiddleware:
    mapping = _write_mapping(
        tmp_path,
        """
mappings:
  - auth0_subject: "google-oauth2|arnon-sub"
    git_name: "Arnon Zangvil"
    git_email: "zangvil@gmail.com"
  - participant_id: "ki"
    git_name: "Ki"
    git_email: "ki@personas.agora.local"
default:
  git_name: "vault-bot"
  git_email: "bot@example.com"
""",
    )
    return GitAuthorAttributionMiddleware(mapping)


def test_participant_id_wins_over_auth0_subject(
    mw: GitAuthorAttributionMiddleware,
) -> None:
    """When both arg + token resolve, participant_id wins (honor system)."""
    ctx = _make_context({"participant_id": "ki", "path": "x.md"})
    token = MagicMock(claims={"sub": "google-oauth2|arnon-sub"})
    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=token,
    ):
        # Drive on_call_tool to observe which contextvar gets set
        observed: dict[str, tuple[str, str] | None] = {}

        async def call_next(_context: Any) -> str:
            observed["author"] = _author_context.get_author()
            return "ok"

        import asyncio

        asyncio.run(mw.on_call_tool(ctx, call_next))
        assert observed["author"] == ("Ki", "ki@personas.agora.local")


def test_seat_spelling_resolves_to_the_persona(
    mw: GitAuthorAttributionMiddleware,
) -> None:
    """``<persona>:<role>`` maps to the persona's entry (2026-09-25).

    Agora files a persona's acts under the seat id (``lin:partner``); a persona
    passing that id here minted commits authored to the default identity
    because the map is keyed by the bare id — 12 of Lín's 13 deposits.
    """
    ctx = _make_context({"participant_id": "ki:partner", "path": "x.md"})
    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=None,
    ):
        observed: dict[str, tuple[str, str] | None] = {}

        async def call_next(_context: Any) -> str:
            observed["author"] = _author_context.get_author()
            return "ok"

        import asyncio

        asyncio.run(mw.on_call_tool(ctx, call_next))
        assert observed["author"] == ("Ki", "ki@personas.agora.local")


def test_unknown_persona_with_role_suffix_does_not_resolve(
    mw: GitAuthorAttributionMiddleware,
) -> None:
    """A suffixed id whose bare persona is not mapped still falls through."""
    assert mw._resolve_by_participant("nobody:partner") is None
    assert mw._resolve_by_participant(":partner") is None


def test_auth0_subject_used_when_no_participant_id(
    mw: GitAuthorAttributionMiddleware,
) -> None:
    ctx = _make_context({"path": "x.md"})
    token = MagicMock(claims={"sub": "google-oauth2|arnon-sub"})
    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=token,
    ):
        observed: dict[str, tuple[str, str] | None] = {}

        async def call_next(_context: Any) -> str:
            observed["author"] = _author_context.get_author()
            return "ok"

        import asyncio

        asyncio.run(mw.on_call_tool(ctx, call_next))
        assert observed["author"] == ("Arnon Zangvil", "zangvil@gmail.com")


def test_default_used_when_neither_resolves(
    mw: GitAuthorAttributionMiddleware,
) -> None:
    ctx = _make_context({"path": "x.md"})  # no participant_id
    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=None,  # no token either
    ):
        observed: dict[str, tuple[str, str] | None] = {}

        async def call_next(_context: Any) -> str:
            observed["author"] = _author_context.get_author()
            return "ok"

        import asyncio

        asyncio.run(mw.on_call_tool(ctx, call_next))
        assert observed["author"] == ("vault-bot", "bot@example.com")


def test_unknown_participant_id_falls_back_to_auth0(
    mw: GitAuthorAttributionMiddleware,
) -> None:
    """Honor-system: an unknown participant_id falls through to Auth0 lookup."""
    ctx = _make_context({"participant_id": "unknown-persona", "path": "x.md"})
    token = MagicMock(claims={"sub": "google-oauth2|arnon-sub"})
    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=token,
    ):
        observed: dict[str, tuple[str, str] | None] = {}

        async def call_next(_context: Any) -> str:
            observed["author"] = _author_context.get_author()
            return "ok"

        import asyncio

        asyncio.run(mw.on_call_tool(ctx, call_next))
        assert observed["author"] == ("Arnon Zangvil", "zangvil@gmail.com")


def test_no_args_no_token_no_default_is_noop(tmp_path: Path) -> None:
    mapping = _write_mapping(
        tmp_path,
        """
mappings:
  - participant_id: "ki"
    git_name: "Ki"
    git_email: "ki@personas.agora.local"
""",
    )
    mw = GitAuthorAttributionMiddleware(mapping)
    ctx = _make_context(None)
    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=None,
    ):
        observed: dict[str, tuple[str, str] | None] = {"author": ("sentinel", "x")}

        async def call_next(_context: Any) -> str:
            observed["author"] = _author_context.get_author()
            return "ok"

        import asyncio

        asyncio.run(mw.on_call_tool(ctx, call_next))
        # No identity set; observed stays at the prior contextvar value (None)
        assert observed["author"] is None


# ---------------------------------------------------------------------------
# Re-reading the mapping from the secret on a miss (agora Plan 418)
# ---------------------------------------------------------------------------

_BASE_MAPPING = """
mappings:
  - auth0_subject: "google-oauth2|arnon-sub"
    git_name: "Arnon Zangvil"
    git_email: "zangvil@gmail.com"
  - participant_id: "ki"
    git_name: "Ki"
    git_email: "ki@personas.agora.local"
"""

_GROWN_MAPPING = (
    _BASE_MAPPING
    + """
  - auth0_subject: "email|new-colleague"
    git_name: "ChatGPT"
    git_email: "chatgpt@agents.agora.local"
  - participant_id: "mira"
    git_name: "Mira"
    git_email: "mira@personas.agora.local"
"""
)


class _FakeSecret:
    """A secret fetcher that counts calls and can be made to fail."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[str] = []
        self.error: Exception | None = None

    def __call__(self, secret_id: str) -> str:
        self.calls.append(secret_id)
        if self.error is not None:
            raise self.error
        return self.text


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _refreshing(
    tmp_path: Path, secret_text: str = _GROWN_MAPPING
) -> tuple[GitAuthorAttributionMiddleware, _FakeSecret, _Clock, Path]:
    path = _write_mapping(tmp_path, _BASE_MAPPING)
    fake = _FakeSecret(secret_text)
    clock = _Clock()
    mw = GitAuthorAttributionMiddleware(
        path, "vault-mcp/git-author-mapping", fetch_secret=fake, clock=clock
    )
    return mw, fake, clock, path


def _author_for(
    mw: GitAuthorAttributionMiddleware,
    args: dict[str, Any] | None,
    sub: str | None = None,
) -> tuple[str, str] | None:
    token = MagicMock(claims={"sub": sub}) if sub is not None else None
    observed: dict[str, tuple[str, str] | None] = {}

    async def call_next(_context: Any) -> str:
        observed["author"] = _author_context.get_author()
        return "ok"

    import asyncio

    with patch(
        "markdown_vault_mcp._author_middleware.get_access_token",
        return_value=token,
    ):
        asyncio.run(mw.on_call_tool(_make_context(args), call_next))
    return observed["author"]


def test_unknown_subject_rereads_the_secret_and_resolves(tmp_path: Path) -> None:
    mw, fake, _clock, _path = _refreshing(tmp_path)
    author = _author_for(mw, {"path": "x.md"}, sub="email|new-colleague")
    assert author == ("ChatGPT", "chatgpt@agents.agora.local")
    assert fake.calls == ["vault-mcp/git-author-mapping"]


def test_unknown_participant_id_rereads_even_when_the_subject_resolves(
    tmp_path: Path,
) -> None:
    mw, fake, _clock, _path = _refreshing(tmp_path)
    author = _author_for(mw, {"participant_id": "mira"}, sub="google-oauth2|arnon-sub")
    assert author == ("Mira", "mira@personas.agora.local")
    assert len(fake.calls) == 1


def test_a_hit_makes_no_fetch(tmp_path: Path) -> None:
    mw, fake, _clock, _path = _refreshing(tmp_path)
    assert _author_for(mw, {"participant_id": "ki"}, sub="email|unmapped") == (
        "Ki",
        "ki@personas.agora.local",
    )
    assert _author_for(mw, {"path": "x.md"}, sub="google-oauth2|arnon-sub") == (
        "Arnon Zangvil",
        "zangvil@gmail.com",
    )
    assert fake.calls == []


def test_no_claim_makes_no_fetch(tmp_path: Path) -> None:
    mw, fake, _clock, _path = _refreshing(tmp_path)
    assert _author_for(mw, {"path": "x.md", "participant_id": ""}) is None
    assert _author_for(mw, None) is None
    assert fake.calls == []


def test_misses_within_the_interval_make_one_fetch(tmp_path: Path) -> None:
    from markdown_vault_mcp._author_middleware import REFRESH_MIN_INTERVAL_S

    mw, fake, clock, _path = _refreshing(tmp_path, secret_text=_BASE_MAPPING)
    assert _author_for(mw, {}, sub="email|stranger") is None
    clock.now += REFRESH_MIN_INTERVAL_S - 1
    assert _author_for(mw, {}, sub="email|stranger") is None
    assert len(fake.calls) == 1
    clock.now += 1
    _author_for(mw, {}, sub="email|stranger")
    assert len(fake.calls) == 2


def test_failed_fetch_keeps_the_mapping_and_waits_out_the_interval(
    tmp_path: Path,
) -> None:
    from markdown_vault_mcp._author_middleware import REFRESH_MIN_INTERVAL_S

    mw, fake, clock, path = _refreshing(tmp_path)
    fake.error = RuntimeError("AccessDeniedException")
    assert _author_for(mw, {}, sub="email|new-colleague") is None
    assert _author_for(mw, {"participant_id": "ki"}) == (
        "Ki",
        "ki@personas.agora.local",
    )
    assert path.read_text(encoding="utf-8") == _BASE_MAPPING
    fake.error = None
    assert _author_for(mw, {}, sub="email|new-colleague") is None
    assert len(fake.calls) == 1
    clock.now += REFRESH_MIN_INTERVAL_S
    assert _author_for(mw, {}, sub="email|new-colleague") == (
        "ChatGPT",
        "chatgpt@agents.agora.local",
    )


@pytest.mark.parametrize(
    "bad",
    [
        "just a string",
        "mappings: 7",
        ":\n  - [",
        "{}",
        "mappings: []",
        '{"GIT_AUTHOR_MAPPING_YAML": "x"}',
        "mappings:\n  - git_name: only-a-name\n",
    ],
)
def test_unparseable_secret_keeps_the_mapping(tmp_path: Path, bad: str) -> None:
    mw, fake, _clock, path = _refreshing(tmp_path, secret_text=bad)
    assert _author_for(mw, {}, sub="email|new-colleague") is None
    assert _author_for(mw, {"participant_id": "ki"}) == (
        "Ki",
        "ki@personas.agora.local",
    )
    assert path.read_text(encoding="utf-8") == _BASE_MAPPING
    assert len(fake.calls) == 1


def test_refresh_rewrites_the_file_for_note_section(tmp_path: Path) -> None:
    from markdown_vault_mcp._author_middleware import participant_emails

    mw, _fake, _clock, path = _refreshing(tmp_path)
    assert "mira" not in participant_emails(path)
    _author_for(mw, {"participant_id": "mira"})
    assert path.read_text(encoding="utf-8") == _GROWN_MAPPING
    assert not path.with_name(path.name + ".tmp").exists()
    assert participant_emails(path)["mira"] == "mira@personas.agora.local"


def test_without_a_secret_a_miss_is_todays_behaviour(tmp_path: Path) -> None:
    path = _write_mapping(tmp_path, _BASE_MAPPING)
    fake = _FakeSecret(_GROWN_MAPPING)
    mw = GitAuthorAttributionMiddleware(path, fetch_secret=fake)
    assert _author_for(mw, {"participant_id": "mira"}) is None
    assert fake.calls == []


def test_load_config_reads_the_secret_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from markdown_vault_mcp.config import load_config

    monkeypatch.setenv("MARKDOWN_VAULT_MCP_SOURCE_DIR", "/tmp")
    monkeypatch.setenv(
        "MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING_SECRET", "vault-mcp/git-author-mapping"
    )
    assert load_config().git_author_mapping_secret == "vault-mcp/git-author-mapping"
    monkeypatch.delenv("MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING_SECRET")
    assert load_config().git_author_mapping_secret is None


def test_default_fetcher_reads_secret_string(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from markdown_vault_mcp._author_middleware import _fetch_secret_string

    client = MagicMock()
    client.get_secret_value.return_value = {"SecretString": _BASE_MAPPING}
    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = MagicMock(return_value=client)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    fake_config = types.ModuleType("botocore.config")
    fake_config.Config = MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "botocore.config", fake_config)
    assert _fetch_secret_string("s") == _BASE_MAPPING
    client.get_secret_value.assert_called_once_with(SecretId="s")
    client.get_secret_value.return_value = {"SecretString": None}
    with pytest.raises(TypeError):
        _fetch_secret_string("s")


def test_refresh_without_a_file_still_resolves() -> None:
    fake = _FakeSecret(_GROWN_MAPPING)
    mw = GitAuthorAttributionMiddleware(None, "s", fetch_secret=fake)
    assert _author_for(mw, {"participant_id": "mira"}) == (
        "Mira",
        "mira@personas.agora.local",
    )


def test_unwritable_file_keeps_the_refreshed_mapping(tmp_path: Path) -> None:
    mw, _fake, _clock, path = _refreshing(tmp_path)
    with patch(
        "pathlib.Path.replace",
        side_effect=OSError("read-only"),
    ):
        assert _author_for(mw, {"participant_id": "mira"}) == (
            "Mira",
            "mira@personas.agora.local",
        )
    assert path.read_text(encoding="utf-8") == _BASE_MAPPING


@pytest.mark.parametrize("variable", ["AWS_REGION", "AWS_DEFAULT_REGION"])
def test_the_fetch_takes_the_region_ecs_sets(
    monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    """With the real boto3: by itself it reads only ``AWS_DEFAULT_REGION``."""
    pytest.importorskip("boto3")
    from botocore.client import BaseClient

    from markdown_vault_mcp._author_middleware import _fetch_secret_string

    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv(variable, "us-east-1")
    regions: list[str] = []

    def answer(self: BaseClient, _operation: str, _params: Any) -> dict[str, str]:
        regions.append(self.meta.region_name)
        return {"SecretString": _BASE_MAPPING}

    monkeypatch.setattr(BaseClient, "_make_api_call", answer)
    assert _fetch_secret_string("s") == _BASE_MAPPING
    assert regions == ["us-east-1"]
