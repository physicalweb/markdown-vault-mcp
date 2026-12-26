"""FastMCP middleware that sets per-request git author identity.

Two attribution sources, in priority order:

1. **Per-call ``participant_id`` arg** (honor system). When a write-tool
   call carries a ``participant_id`` argument, the middleware uses it
   to look up the git author in the YAML mapping. No auth check —
   matches the Agora substrate convention where the LLM is trusted to
   fill in its own participant id (see ``docs/plans/076`` in the
   ``physicalweb/agora`` repo for the design context).
2. **Auth0 subject** (fallback). When ``participant_id`` is absent,
   reads the validated OIDC access token from the request context and
   looks up the authenticated subject. This is the original mechanism
   (Plan 022 in agora).

Either way, the resolved identity sets the
:mod:`markdown_vault_mcp._author_context` for the duration of the
request. :mod:`markdown_vault_mcp.git`'s ``_stage_and_commit`` reads
the context and uses the identity as the commit's ``author`` field
(committer stays as the server identity per the docstring).

YAML mapping format (file path configured via
``MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING``):

.. code-block:: yaml

    mappings:
      # Human entries — keyed by OIDC subject
      - auth0_subject: "google-oauth2|xyz789"
        git_name: "Arnon Zangvil"
        git_email: "zangvil@gmail.com"
      # Persona entries — keyed by participant_id, honor-system trust
      - participant_id: "ki"
        git_name: "Ki"
        git_email: "ki@personas.agora.local"
      - participant_id: "lin"
        git_name: "Lín"
        git_email: "lin@personas.agora.local"
    default:  # optional
      git_name: "vault-bot"
      git_email: "bot@example.com"

An entry must have *either* ``auth0_subject`` *or* ``participant_id``,
not both. Malformed entries are skipped with a warning.

Resolution order in :meth:`on_call_tool`:

1. Read ``participant_id`` from tool args (if a write-tool call carries it)
2. If present + maps to a known persona — use that identity
3. Else fall back to Auth0 subject lookup
4. Else fall back to the ``default`` entry (if configured)
5. Else no-op (writes use the configured server identity)

Environment integration:
- ``MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING`` — path to the YAML file.
  When unset, the middleware is a no-op (writes still use the
  configured server identity).
- ``MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING_SECRET`` — optional AWS Secrets
  Manager id holding the same YAML. When set, a *miss* (a presented
  ``participant_id`` or token subject that maps to nothing) re-fetches
  the secret, at most once per :data:`REFRESH_MIN_INTERVAL_S`, so a new
  colleague's entry takes effect without a restart (agora Plan 418).
  A failed fetch keeps the mapping already loaded.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from fastmcp.server.dependencies import get_access_token
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from . import _author_context

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Identity:
    name: str
    email: str


REFRESH_MIN_INTERVAL_S = 60.0
"""Floor between two secret fetches, so an unmapped caller costs at most one a minute."""


@dataclass
class _Mapping:
    by_subject: dict[str, _Identity] = field(default_factory=dict)
    by_participant: dict[str, _Identity] = field(default_factory=dict)
    default: _Identity | None = None


def _parse_mapping(raw: Any, source: str) -> _Mapping | None:
    """Parse the mapping YAML's loaded value; ``None`` when its root is unusable.

    Malformed entries are skipped with a warning; an unusable root (not a
    dict, or ``mappings`` not a list) is an error and yields ``None``.
    """
    if not isinstance(raw, dict):
        logger.error(
            "GitAuthorAttributionMiddleware: %s root must be a mapping",
            source,
        )
        return None

    mappings = raw.get("mappings", [])
    if not isinstance(mappings, list):
        logger.error(
            "GitAuthorAttributionMiddleware: %s 'mappings' must be a list",
            source,
        )
        return None

    parsed = _Mapping()
    for entry in mappings:
        if not isinstance(entry, dict):
            continue
        sub = entry.get("auth0_subject")
        pid = entry.get("participant_id")
        name = entry.get("git_name")
        email = entry.get("git_email")
        if not (isinstance(name, str) and isinstance(email, str)):
            logger.warning(
                "GitAuthorAttributionMiddleware: skipping malformed entry "
                "(missing/non-string git_name or git_email): %r",
                entry,
            )
            continue
        identity = _Identity(name=name, email=email)
        has_sub = isinstance(sub, str)
        has_pid = isinstance(pid, str)
        if has_sub and has_pid:
            logger.warning(
                "GitAuthorAttributionMiddleware: entry has both "
                "auth0_subject and participant_id; using both: %r",
                entry,
            )
        if isinstance(sub, str):
            parsed.by_subject[sub] = identity
        if isinstance(pid, str):
            parsed.by_participant[pid] = identity
        if not (has_sub or has_pid):
            logger.warning(
                "GitAuthorAttributionMiddleware: skipping entry without "
                "auth0_subject or participant_id: %r",
                entry,
            )

    default = raw.get("default")
    if isinstance(default, dict):
        name = default.get("git_name")
        email = default.get("git_email")
        if isinstance(name, str) and isinstance(email, str):
            parsed.default = _Identity(name=name, email=email)
    return parsed


def _fetch_secret_string(secret_id: str) -> str:
    """Return the secret's ``SecretString`` from AWS Secrets Manager (boto3)."""
    import boto3
    from botocore.config import Config

    # boto3 reads AWS_DEFAULT_REGION but not AWS_REGION, which ECS sets; None
    # leaves the choice to boto3.
    # Short timeouts: the fetch blocks the one call that missed.
    client = boto3.client(
        "secretsmanager",
        region_name=os.environ.get("AWS_REGION") or None,
        config=Config(
            connect_timeout=5, read_timeout=5, retries={"total_max_attempts": 2}
        ),
    )
    value = client.get_secret_value(SecretId=secret_id)["SecretString"]
    if not isinstance(value, str):
        raise TypeError(f"secret {secret_id!r} has no SecretString")
    return value


class GitAuthorAttributionMiddleware(Middleware):
    """Set the per-request git author from the authenticated OIDC subject.

    Hooks ``on_call_tool`` (the write-tool surface) and ``on_message``
    (fallback for any other write path). Reads the validated access
    token, maps ``claims['sub']`` to a ``(name, email)`` pair via the
    YAML mapping, and sets the contextvar that ``_stage_and_commit``
    reads.

    When no token is present, no mapping is configured, or the subject
    isn't in the mapping (and no default is set), the middleware is a
    no-op — writes use the configured server identity.

    The mapping file is loaded once at construction time. With a
    ``secret_id``, a miss re-fetches the mapping from Secrets Manager
    (throttled, see :meth:`_maybe_refresh`); otherwise a change needs a
    restart.
    """

    def __init__(
        self,
        mapping_path: str | Path | None,
        secret_id: str | None = None,
        *,
        fetch_secret: Callable[[str], str] = _fetch_secret_string,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self._by_subject: dict[str, _Identity] = {}
        self._by_participant: dict[str, _Identity] = {}
        self._default: _Identity | None = None
        self._mapping_path = Path(mapping_path) if mapping_path is not None else None
        self._secret_id = secret_id
        self._fetch_secret = fetch_secret
        self._clock = clock
        self._last_fetch_at: float | None = None
        if self._mapping_path is None:
            logger.info(
                "GitAuthorAttributionMiddleware: no mapping path configured; "
                "all commits will use the configured server identity."
            )
        else:
            self._load(self._mapping_path)
        if secret_id is not None:
            logger.info(
                "GitAuthorAttributionMiddleware: a miss re-reads secret %s "
                "(at most every %.0f s)",
                secret_id,
                REFRESH_MIN_INTERVAL_S,
            )

    def _apply(self, parsed: _Mapping) -> None:
        self._by_subject = parsed.by_subject
        self._by_participant = parsed.by_participant
        self._default = parsed.default

    def _load(self, path: Path) -> None:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.warning(
                "GitAuthorAttributionMiddleware: mapping file %s not found; "
                "all commits will use the configured server identity.",
                path,
            )
            return
        except Exception as e:
            logger.error(
                "GitAuthorAttributionMiddleware: failed to load %s: %s; "
                "all commits will use the configured server identity.",
                path,
                e,
            )
            return

        parsed = _parse_mapping(raw, str(path))
        if parsed is None:
            return
        self._apply(parsed)
        logger.info(
            "GitAuthorAttributionMiddleware: loaded %d subject + %d participant "
            "mapping(s)%s",
            len(self._by_subject),
            len(self._by_participant),
            " + default" if self._default is not None else "",
        )

    def _read_secret(self, secret_id: str) -> tuple[str, _Mapping] | None:
        """Fetch and parse the secret; ``None`` on any failure (logged).

        Runs in a worker thread and changes nothing; the caller applies.
        """
        try:
            text = self._fetch_secret(secret_id)
            raw = yaml.safe_load(text)
        except Exception as e:
            logger.warning(
                "GitAuthorAttributionMiddleware: re-reading secret %s failed: %s; "
                "keeping the loaded mapping",
                secret_id,
                e,
            )
            return None
        parsed = _parse_mapping(raw, f"secret {secret_id}")
        if parsed is None:
            return None
        if not (parsed.by_subject or parsed.by_participant):
            logger.warning(
                "GitAuthorAttributionMiddleware: secret %s holds no usable "
                "entry; keeping the loaded mapping",
                secret_id,
            )
            return None
        return text, parsed

    def _rewrite_file(self, text: str) -> None:
        """Write the refreshed mapping to the file other readers load, atomically.

        On a write failure ``participant_emails`` keeps its cached copy, so
        ``note_section`` may lag the middleware until the next roll.
        """
        path = self._mapping_path
        if path is None:
            return
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            logger.warning(
                "GitAuthorAttributionMiddleware: could not rewrite %s: %s",
                path,
                e,
            )
            return
        participant_emails.cache_clear()

    async def _maybe_refresh(self) -> bool:
        """Re-read the secret if one is configured and the last try is old enough.

        The timestamp is taken before the first ``await``, so concurrent
        misses within the interval make one fetch between them. Returns
        whether a refreshed mapping was applied.
        """
        secret_id = self._secret_id
        if secret_id is None:
            return False
        now = self._clock()
        if (
            self._last_fetch_at is not None
            and now - self._last_fetch_at < REFRESH_MIN_INTERVAL_S
        ):
            return False
        self._last_fetch_at = now
        result = await asyncio.to_thread(self._read_secret, secret_id)
        if result is None:
            return False
        text, parsed = result
        self._apply(parsed)
        logger.info(
            "GitAuthorAttributionMiddleware: re-read secret %s on a miss: "
            "%d subject + %d participant mapping(s)%s",
            secret_id,
            len(self._by_subject),
            len(self._by_participant),
            " + default" if self._default is not None else "",
        )
        await asyncio.to_thread(self._rewrite_file, text)
        return True

    def _resolve_by_participant(self, participant_id: str | None) -> _Identity | None:
        """Honor-system lookup by ``participant_id`` claim. No auth check.

        A seat spelling — ``<persona>:<role>``, e.g. ``lin:partner`` — resolves
        to the persona's entry (2026-09-25): Agora's daemon files a persona's
        acts under the seat id, and a persona who passes that id here was
        minting commits authored to the default identity because the map is
        keyed by the bare id (12 of Lín's 13 deposits). An exact key still
        wins when one exists, so a mapping may name a role explicitly.
        """
        if not isinstance(participant_id, str):
            return None
        exact = self._by_participant.get(participant_id)
        if exact is not None:
            return exact
        bare, sep, _role = participant_id.partition(":")
        if sep and bare:
            return self._by_participant.get(bare)
        return None

    def _resolve_by_subject(self) -> _Identity | None:
        """Auth0-backed lookup by OIDC ``sub`` claim."""
        sub = self._subject()
        return self._by_subject.get(sub) if sub is not None else None

    @staticmethod
    def _subject() -> str | None:
        """The validated token's ``sub`` claim, or ``None`` without one."""
        token = get_access_token()
        if token is None:
            return None
        sub = token.claims.get("sub") if isinstance(token.claims, dict) else None
        return sub if isinstance(sub, str) else None

    def _resolve(self, participant_id: str | None) -> tuple[_Identity | None, bool]:
        """Resolve the author; also say whether a presented claim missed.

        A miss is a non-empty ``participant_id`` that maps to nothing, or,
        when no ``participant_id`` resolved, a token subject that maps to
        nothing. A call that presents no claim is not a miss.
        """
        by_participant = self._resolve_by_participant(participant_id)
        missed = bool(participant_id) and by_participant is None
        if by_participant is not None:
            return by_participant, missed
        sub = self._subject()
        by_subject = self._by_subject.get(sub) if sub is not None else None
        missed = missed or (sub is not None and by_subject is None)
        return by_subject or self._default, missed

    def _extract_participant_id(self, context: MiddlewareContext[Any]) -> str | None:
        """Read ``participant_id`` from the tool-call args, if present.

        FastMCP's ``on_call_tool`` middleware context carries the
        ``CallToolRequestParams`` as ``context.message``. The tool args
        live on ``message.arguments`` as a dict. Missing-args or
        non-dict-args returns ``None`` (no claim made).
        """
        msg = getattr(context, "message", None)
        if msg is None:
            return None
        args = getattr(msg, "arguments", None)
        if not isinstance(args, dict):
            return None
        value = args.get("participant_id")
        return value if isinstance(value, str) else None

    async def on_call_tool(
        self,
        context: MiddlewareContext[Any],
        call_next: CallNext[Any, Any],
    ) -> Any:
        # Resolution order:
        # 1. participant_id from tool args (honor system)
        # 2. Auth0 subject from validated OIDC token
        # 3. default entry from mapping (if configured)
        # A presented claim that misses re-reads the secret, if one is
        # configured (throttled), and resolves again.
        participant_id = self._extract_participant_id(context)
        identity, missed = self._resolve(participant_id)
        if missed and await self._maybe_refresh():
            identity, _ = self._resolve(participant_id)
        if identity is None:
            return await call_next(context)
        ctx_token = _author_context.set_author(identity.name, identity.email)
        try:
            return await call_next(context)
        finally:
            _author_context.reset(ctx_token)


@functools.lru_cache(maxsize=4)
def participant_emails(mapping_path: str | Path | None) -> dict[str, str]:
    """Return ``{participant_id: git_email}`` from the attribution mapping (``note_section``).

    The same file, parsed the same way, as
    :class:`GitAuthorAttributionMiddleware`, so a persona id maps to the
    email her writes are committed under.  Loaded once per path, as the
    middleware loads once per process.

    Args:
        mapping_path: The mapping YAML's path, or ``None`` (no mapping).

    Returns:
        The participant entries' emails; empty without a mapping.
    """
    if mapping_path is None:
        return {}
    middleware = GitAuthorAttributionMiddleware(mapping_path)
    return {pid: ident.email for pid, ident in middleware._by_participant.items()}


def email_for_participant(emails: dict[str, str], participant_id: str) -> str | None:
    """Resolve *participant_id* as the middleware does: exact key, else ``<id>:<role>``'s bare id."""
    exact = emails.get(participant_id)
    if exact is not None:
        return exact
    bare, sep, _role = participant_id.partition(":")
    return emails.get(bare) if sep and bare else None


def participant_for_email(emails: dict[str, str], email: str) -> str | None:
    """Return the persona id whose mapped email is *email* (a bare id first), else ``None``."""
    ids = sorted(
        (pid for pid, e in emails.items() if e.lower() == email.lower()),
        key=lambda pid: (":" in pid, pid),
    )
    return ids[0] if ids else None
