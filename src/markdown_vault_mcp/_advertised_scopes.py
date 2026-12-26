"""Tell OAuth clients they may ask for a refresh token (fork-only, AGO-1324).

A client learns which scopes to request from ``scopes_supported`` in the
protected resource metadata (RFC 9728).  In ``remote`` mode that list defaults
to the *required* scopes, so a server that requires none advertises ``[]``: no
client learns of ``offline_access``, none gets a refresh token, and the user
signs in again each time the access token expires.

Advertising is not requiring.  The scopes a token must carry are unchanged, so
machine tokens and tokens issued before this list existed are still accepted.
"""

from __future__ import annotations

from typing import Any

from fastmcp.server.auth import MultiAuth, RemoteAuthProvider

ADVERTISED_SCOPES = ("openid", "email", "profile", "offline_access")


def advertise_scopes(auth: Any) -> Any:
    """Return *auth* with :data:`ADVERTISED_SCOPES` in its resource metadata.

    ``fastmcp_pvl_core.build_auth`` has no parameter for the advertised scopes,
    so the remote provider it built is constructed again around the same token
    verifier, this time with ``scopes_supported``.  Any required scope is
    advertised too.  Call this before anything that modifies the provider in
    place, such as ``restrict_oidc_subjects``.

    Args:
        auth: The provider from ``fastmcp_pvl_core.build_auth``, or ``None``.

    Returns:
        An equivalent provider for ``remote`` OIDC, alone or beside a bearer
        token; *auth* itself for every other mode.
    """
    if isinstance(auth, MultiAuth) and isinstance(auth.server, RemoteAuthProvider):
        return MultiAuth(
            server=advertise_scopes(auth.server),
            verifiers=auth.verifiers,
            required_scopes=auth.required_scopes,
        )
    if not isinstance(auth, RemoteAuthProvider):
        return auth
    return RemoteAuthProvider(
        token_verifier=auth.token_verifier,
        authorization_servers=auth.authorization_servers,
        base_url=auth.base_url,
        scopes_supported=list(
            dict.fromkeys((*ADVERTISED_SCOPES, *auth.required_scopes))
        ),
    )
