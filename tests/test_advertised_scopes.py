"""Clients are told about ``offline_access``; no token needs it (AGO-1324)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastmcp.server.auth import JWTVerifier, StaticTokenVerifier
from fastmcp.server.auth.providers.jwt import RSAKeyPair
from starlette.testclient import TestClient

from markdown_vault_mcp._advertised_scopes import advertise_scopes
from markdown_vault_mcp.server import make_server

if TYPE_CHECKING:
    from pathlib import Path

ISSUER = "https://tenant.example.com/"
AUDIENCE = "https://vault.example.com/mcp"
SERVICE_TOKEN = "static-service-token"
OWNER = "google-oauth2|111"
KEYS = RSAKeyPair.generate()
METADATA = "/.well-known/oauth-protected-resource/mcp"
ADVERTISED = ["openid", "email", "profile", "offline_access"]


@pytest.fixture(autouse=True)
def oidc_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The deployed shape: remote OIDC beside a static service token."""
    for name, value in {
        "SOURCE_DIR": str(tmp_path),
        "BASE_URL": "https://vault.example.com",
        "OIDC_CONFIG_URL": ISSUER + ".well-known/openid-configuration",
        "OIDC_AUDIENCE": AUDIENCE,
        "BEARER_TOKEN": SERVICE_TOKEN,
        "OIDC_ALLOWED_SUBJECTS": OWNER,
    }.items():
        monkeypatch.setenv(f"MARKDOWN_VAULT_MCP_{name}", value)
    for name in (
        "OIDC_CLIENT_ID",
        "OIDC_CLIENT_SECRET",
        "OIDC_REQUIRED_SCOPES",
        "AUTH_MODE",
    ):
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


def _client() -> TestClient:
    app = make_server(transport="http").http_app(stateless_http=True)
    return TestClient(app, base_url="https://vault.example.com")


def _list_tools(client: TestClient, token: str) -> Any:
    return client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
        },
    )


def _token(**claims: Any) -> str:
    return KEYS.create_token(
        **{"subject": OWNER, "issuer": ISSUER, "audience": AUDIENCE, **claims}
    )


@pytest.mark.parametrize("bearer", [True, False], ids=["multi", "remote-only"])
def test_metadata_advertises_offline_access(
    monkeypatch: pytest.MonkeyPatch, bearer: bool
) -> None:
    if not bearer:
        monkeypatch.delenv("MARKDOWN_VAULT_MCP_BEARER_TOKEN")
    with _client() as client:
        response = client.get(METADATA)
        challenge = client.post("/mcp", json={}).headers["www-authenticate"]
    assert response.status_code == 200
    assert response.json() == {
        "resource": "https://vault.example.com/mcp",
        "authorization_servers": [ISSUER],
        "scopes_supported": ADVERTISED,
        "bearer_methods_supported": ["header"],
    }
    # The 401 sends the client to that same document.
    assert f'resource_metadata="https://vault.example.com{METADATA}"' in challenge


def test_tokens_without_the_advertised_scopes_are_accepted() -> None:
    with _client() as client:
        for token in (
            SERVICE_TOKEN,
            _token(),
            _token(scopes=["read:docs"]),
            # Asking for openid makes Auth0 add its userinfo audience.
            _token(
                scopes=ADVERTISED,
                audience=[AUDIENCE, ISSUER + "userinfo"],
            ),
        ):
            assert _list_tools(client, token).status_code == 200


def test_subject_list_still_applies() -> None:
    with _client() as client:
        guest = _token(subject="google-oauth2|333", scopes=ADVERTISED)
        assert _list_tools(client, guest).status_code == 401


def test_configured_required_scope_is_advertised_and_still_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARKDOWN_VAULT_MCP_OIDC_REQUIRED_SCOPES", "openid,read:docs")
    with _client() as client:
        scopes = client.get(METADATA).json()["scopes_supported"]
        assert scopes == [*ADVERTISED, "read:docs"]
        assert _list_tools(client, _token(scopes=ADVERTISED)).status_code == 401
        scoped = _token(scopes=["openid", "read:docs"])
        assert _list_tools(client, scoped).status_code == 200
        assert _list_tools(client, SERVICE_TOKEN).status_code == 200


def test_other_modes_are_returned_as_they_are() -> None:
    bearer = StaticTokenVerifier(tokens={"t": {"client_id": "svc", "scopes": []}})
    assert advertise_scopes(bearer) is bearer
    assert advertise_scopes(None) is None
