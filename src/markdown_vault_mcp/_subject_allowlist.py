"""Admit only listed OIDC subjects (fork-only, AGO-1252).

A valid token proves who the caller is, not that they may read this vault: an
identity provider shared with other applications issues valid tokens to people
who have no business here.  :func:`restrict_oidc_subjects` therefore refuses
every OIDC token whose ``sub`` is not in
``MARKDOWN_VAULT_MCP_OIDC_ALLOWED_SUBJECTS``.

The check sits in token verification, before any MCP message is handled, so a
refused caller gets HTTP 401 on every method: read, write, listing, resources.
The static bearer token (``BEARER_TOKEN``) is a separate credential, not an
OIDC subject, and is not affected.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastmcp.server.auth import MultiAuth, StaticTokenVerifier

from markdown_vault_mcp.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Collection

    from fastmcp.server.auth import AccessToken

logger = logging.getLogger(__name__)


def restrict_oidc_subjects(auth: Any, allowed: Collection[str]) -> None:
    """Make the OIDC part of *auth* refuse every subject not in *allowed*.

    Matching is exact.  Each refusal logs the subject, never the token.

    Args:
        auth: The provider from ``fastmcp_pvl_core.build_auth``, modified in
            place, or ``None`` (no auth configured).
        allowed: The admitted ``sub`` values.

    Raises:
        ConfigurationError: OIDC is configured with no allowed subjects, or
            subjects are listed on a server that has no auth at all.  Both
            would leave the vault open to callers nobody listed.
    """
    if auth is None:
        if allowed:
            raise ConfigurationError(
                "OIDC_ALLOWED_SUBJECTS is set but no auth is configured; "
                "refusing to start an open server"
            )
        return

    oidc: Any = auth.server if isinstance(auth, MultiAuth) else auth
    if isinstance(oidc, StaticTokenVerifier):
        return
    if not allowed:
        raise ConfigurationError(
            "OIDC is configured but OIDC_ALLOWED_SUBJECTS is empty; refusing to "
            "start, since any subject the identity provider issues would be "
            "admitted. List the admitted sub values, comma-separated."
        )

    admitted = frozenset(allowed)
    verify = oidc.verify_token

    async def verify_listed(token: str) -> AccessToken | None:
        access: AccessToken | None = await verify(token)
        if access is None:
            return None
        sub = access.claims.get("sub")
        if isinstance(sub, str) and sub in admitted:
            return access
        logger.warning("oidc_subject_refused sub=%r (not in the allowlist)", sub)
        return None

    oidc.verify_token = verify_listed
    logger.info("OIDC subjects admitted: %d", len(admitted))
