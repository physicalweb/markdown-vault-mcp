"""Only listed OIDC subjects reach the vault (AGO-1252)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastmcp.server.auth import JWTVerifier, StaticTokenVerifier
from fastmcp.server.auth.providers.jwt import RSAKeyPair
from starlette.testclient import TestClient

from markdown_vault_mcp._subject_allowlist import restrict_oidc_subjects
from markdown_vault_mcp.exceptions import ConfigurationError
from markdown_vault_mcp.server import make_server

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ISSUER = "https://tenant.example.com/"
AUDIENCE = "https://vault.example.com/mcp"
SERVICE_TOKEN = "static-service-token"
OWNER = "google-oauth2|111"
OWNER_SECOND_LOGIN = "google-oauth2|222"
AGENT = "auth0|abc"
GUEST = "google-oauth2|333"
KEYS = RSAKeyPair.generate()


def _token(sub: str, **overrides: Any) -> str:
    claims: dict[str, Any] = {"issuer": ISSUER, "audience": AUDIENCE, **overrides}
    return KEYS.create_token(subject=sub, **claims)


@pytest.fixture
def oidc_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The deployed shape: remote OIDC beside a static service token."""
    (tmp_path / "note.md").write_text("# Note\n\nSecret plans.\n")
    for name, value in {
        "SOURCE_DIR": str(tmp_path),
        "READ_ONLY": "false",
        "BASE_URL": "https://vault.example.com",
        "OIDC_CONFIG_URL": ISSUER + ".well-known/openid-configuration",
        "OIDC_AUDIENCE": AUDIENCE,
        "BEARER_TOKEN": SERVICE_TOKEN,
        "OIDC_ALLOWED_SUBJECTS": f"{OWNER}, {OWNER_SECOND_LOGIN},{AGENT},",
    }.items():
        monkeypatch.setenv(f"MARKDOWN_VAULT_MCP_{name}", value)
    for name in ("OIDC_CLIENT_ID", "OIDC_CLIENT_SECRET", "AUTH_MODE"):
        monkeypatch.delenv(f"MARKDOWN_VAULT_MCP_{name}", raising=False)

    discovery = {"jwks_uri": ISSUER + "jwks.json", "issuer": ISSUER}
    monkeypatch.setattr(
        "httpx.get",
        lambda *_a, **_k: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: discovery
        ),
    )

    async def key(_self: JWTVerifier, _token: str) -> str:
        return KEYS.public_key

    monkeypatch.setattr(JWTVerifier, "_get_verification_key", key)


@pytest.fixture
def client(request: pytest.FixtureRequest) -> Iterator[TestClient]:
    request.getfixturevalue("oidc_env")
    app = make_server(transport="http").http_app(stateless_http=True)
    with TestClient(app, base_url="https://vault.example.com") as c:
        yield c


def _rpc(client: TestClient, token: str, method: str, params: dict[str, Any]) -> Any:
    return client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
        },
    )


READ = ("tools/call", {"name": "read", "arguments": {"path": "note.md"}})
WRITE = (
    "tools/call",
    {"name": "write", "arguments": {"path": "new.md", "content": "# New\n\nBody.\n"}},
)
CALLS = [READ, WRITE, ("tools/list", {}), ("resources/list", {})]


@pytest.mark.parametrize("sub", [OWNER, OWNER_SECOND_LOGIN, AGENT])
def test_listed_subject_reads_and_writes(
    client: TestClient, tmp_path: Path, sub: str
) -> None:
    read = _rpc(client, _token(sub), *READ)
    assert read.status_code == 200
    assert "Secret plans." in read.text
    assert _rpc(client, _token(sub), *WRITE).status_code == 200
    assert (tmp_path / "new.md").exists()


def test_static_service_token_reads_and_writes(
    client: TestClient, tmp_path: Path
) -> None:
    assert "Secret plans." in _rpc(client, SERVICE_TOKEN, *READ).text
    assert _rpc(client, SERVICE_TOKEN, *WRITE).status_code == 200
    assert (tmp_path / "new.md").exists()


@pytest.mark.parametrize(("method", "params"), CALLS)
@pytest.mark.parametrize(
    "sub", [GUEST, "machine@clients", OWNER + "9", OWNER.upper(), OWNER[:-1], "*"]
)
def test_unlisted_subject_is_refused_everything(
    client: TestClient,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    sub: str,
    method: str,
    params: dict[str, Any],
) -> None:
    token = _token(sub)
    with caplog.at_level(logging.DEBUG):
        response = _rpc(client, token, method, params)
    assert response.status_code == 401
    assert "Secret plans." not in response.text
    assert not (tmp_path / "new.md").exists()
    refusals = [r for r in caplog.records if "oidc_subject_refused" in r.getMessage()]
    assert [r.levelname for r in refusals] == ["WARNING"]
    assert repr(sub) in refusals[0].getMessage()
    assert token not in caplog.text


def test_listed_subject_still_needs_a_valid_token(client: TestClient) -> None:
    wrong_audience = _token(OWNER, audience="https://api.example.com")
    expired = _token(OWNER, expires_in_seconds=-10)
    forged = RSAKeyPair.generate().create_token(
        subject=OWNER, issuer=ISSUER, audience=AUDIENCE
    )
    for token in (wrong_audience, expired, forged, "garbage"):
        assert _rpc(client, token, *READ).status_code == 401


@pytest.mark.parametrize("value", [None, "", " , "])
@pytest.mark.usefixtures("oidc_env")
def test_oidc_without_a_list_does_not_start(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    name = "MARKDOWN_VAULT_MCP_OIDC_ALLOWED_SUBJECTS"
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match="OIDC_ALLOWED_SUBJECTS"):
        make_server(transport="http")


def test_a_list_without_any_auth_does_not_start() -> None:
    restrict_oidc_subjects(None, ())
    with pytest.raises(ConfigurationError, match="no auth"):
        restrict_oidc_subjects(None, (OWNER,))


async def test_bearer_only_server_needs_no_list() -> None:
    auth = StaticTokenVerifier(tokens={"t": {"client_id": "svc", "scopes": []}})
    restrict_oidc_subjects(auth, ())
    assert await auth.verify_token("t") is not None


async def test_token_without_a_subject_is_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An OIDC token with no ``sub`` claim is an unknown caller."""
    oidc = StaticTokenVerifier(tokens={"t": {"client_id": OWNER, "scopes": []}})

    class _Oidc:
        verify_token = staticmethod(oidc.verify_token)

    provider: Any = _Oidc()
    restrict_oidc_subjects(provider, (OWNER,))
    assert await provider.verify_token("t") is None
    assert "sub=None" in caplog.text
