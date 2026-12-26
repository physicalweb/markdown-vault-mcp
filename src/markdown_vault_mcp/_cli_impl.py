"""Command-line interface for markdown-vault-mcp.

Provides ``serve``, ``index``, ``search``, and ``reindex`` subcommands.
The entry point is :func:`main`, registered as ``markdown-vault-mcp`` in
``pyproject.toml``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastmcp_pvl_core import (
    configure_logging_from_env,
    maybe_start_debugpy,
    normalise_http_path,
)

from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.config import _ENV_PREFIX, load_config

if TYPE_CHECKING:
    import argparse
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

_PROG = "markdown-vault-mcp"


# A stateful MCP session the client never closes (no DELETE: the client was
# killed, or simply dropped the connection) is otherwise held for the life of
# the process, about 0.14 MB each (AGO-1141).  The SDK reaps idle sessions
# from mcp 1.27 on, but FastMCP 3.2 builds the session manager without the
# setting, so it is set here.  30 min is the SDK 2.x default.
_DEFAULT_SESSION_IDLE_TIMEOUT_S = 1800.0


def _session_idle_timeout_s() -> float | None:
    """``SESSION_IDLE_TIMEOUT_S`` from the environment; ``0`` turns reaping off."""
    raw = os.environ.get(f"{_ENV_PREFIX}_SESSION_IDLE_TIMEOUT_S", "").strip()
    if not raw:
        return _DEFAULT_SESSION_IDLE_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "invalid %s_SESSION_IDLE_TIMEOUT_S=%r, using %s",
            _ENV_PREFIX,
            raw,
            _DEFAULT_SESSION_IDLE_TIMEOUT_S,
        )
        return _DEFAULT_SESSION_IDLE_TIMEOUT_S
    return value if value > 0 else None


def apply_session_idle_timeout(app: Any, seconds: float | None) -> None:
    """Make the app's MCP session manager close sessions idle for ``seconds``.

    Closed sessions are dropped too (:func:`_drop_closed_sessions`), also when
    ``seconds`` is ``None``, which turns only the idle limit off.  FastMCP
    creates the session manager inside the app's lifespan, so the lifespan is
    wrapped and both applied once it exists, before the first request is
    served.  Raises at startup if the manager is not found, rather than
    serving without them.
    """
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(starlette_app: Any) -> AsyncIterator[Any]:
        async with inner(starlette_app) as state:
            managers = []
            for route in starlette_app.routes:
                endpoint = getattr(route, "endpoint", None)
                # With auth, FastMCP wraps the MCP endpoint in RequireAuthMiddleware.
                endpoint = getattr(endpoint, "app", endpoint)
                manager = getattr(endpoint, "session_manager", None)
                if manager is not None:
                    managers.append(manager)
            if not managers or not all(
                hasattr(m, "session_idle_timeout") for m in managers
            ):
                raise RuntimeError(
                    "session idle timeout: no MCP session manager that supports "
                    "it (needs mcp>=1.27)"
                )
            for manager in managers:
                manager.session_idle_timeout = seconds
                _drop_closed_sessions(manager)
            logger.info(
                "session idle timeout: %s", "off" if seconds is None else f"{seconds}s"
            )
            yield state

    app.router.lifespan_context = lifespan


def _drop_closed_sessions(manager: Any) -> None:
    """Make *manager* forget a session as soon as its client closes it.

    A DELETE terminates the transport but leaves it in the SDK's table: the
    clean-up in ``run_server`` skips a transport already terminated, and the
    idle one runs only for a session that timed out.  So each properly closed
    session was held for the life of the process (AGO-1141).  mcp 1.30.0
    drops it itself, so this can go once the lock file takes that release.  A
    call on a dropped session still answers 404, now from the table's miss.
    """
    handle = manager.handle_request

    async def handle_request(scope: Any, receive: Any, send: Any) -> None:
        try:
            await handle(scope, receive, send)
        finally:
            if scope.get("method") == "DELETE":
                sessions = manager._server_instances
                for sid in [s for s, t in sessions.items() if t.is_terminated]:
                    sessions.pop(sid, None)
                    manager._session_owners.pop(sid, None)

    manager.handle_request = handle_request


def _build_collection(args: argparse.Namespace) -> Collection:
    """Build a Collection from environment variables and CLI overrides.

    Delegates to :meth:`~markdown_vault_mcp.config.CollectionConfig.to_collection_kwargs`
    so the CLI path stays in sync with the server path in
    :func:`~markdown_vault_mcp._server_deps.make_collection_lifespan`. CLI
    arguments ``--source-dir`` and ``--index-path`` override the corresponding
    environment variables when provided.

    Args:
        args: Parsed CLI arguments (may contain ``source_dir`` and
            ``index_path`` attributes).

    Returns:
        A fully initialised :class:`Collection` (index not yet built).
    """
    # CLI --source-dir overrides env var.
    source_dir_override = getattr(args, "source_dir", None)
    if source_dir_override:
        os.environ[f"{_ENV_PREFIX}_SOURCE_DIR"] = source_dir_override

    config = load_config()
    kwargs = config.to_collection_kwargs()

    # CLI --index-path overrides env var / config default.
    index_path_override = getattr(args, "index_path", None)
    if index_path_override:
        kwargs["index_path"] = Path(index_path_override)

    return Collection(**kwargs)


def _cmd_serve(args: argparse.Namespace) -> None:
    """Run the MCP server."""
    try:
        from markdown_vault_mcp.server import build_event_store, make_server
    except ImportError:
        logger.error(
            "FastMCP is not installed. Install with: "
            "pip install markdown-vault-mcp[mcp]"
        )
        sys.exit(1)

    # Optional remote-debugger listener — placed in serve (not main) so
    # non-server commands (index/search/reindex/--help) are never blocked
    # by MARKDOWN_VAULT_MCP_DEBUG_WAIT=true.  No-op unless
    # MARKDOWN_VAULT_MCP_DEBUG_PORT is set; debugpy is only present when
    # the image was built with --build-arg DEBUG=true (a missing import
    # logs a WARNING and continues).
    maybe_start_debugpy(_ENV_PREFIX)

    transport = args.transport
    server = make_server(transport=transport)
    env_http_path = os.environ.get(f"{_ENV_PREFIX}_HTTP_PATH")
    http_path = normalise_http_path(args.http_path or env_http_path)
    if transport != "http" and (
        args.host != "127.0.0.1" or args.port != 8000 or args.http_path is not None
    ):
        logger.warning(
            "--host, --port and --http-path are only used with --transport http"
        )
    if transport == "http":
        import uvicorn

        config = load_config()
        # No event store unless EVENT_STORE_URL asks for one (AGO-1017): the
        # SDK keys event streams by JSON-RPC request id across sessions, so a
        # store shared by every session's ``initialize`` (id 0) races on its
        # trim and fails about half of new handshakes once it holds 100 events.
        if config.event_store_url:
            event_store = build_event_store(config.event_store_url)
        else:
            event_store = None
            logger.info("event_store: none (%s_EVENT_STORE_URL unset)", _ENV_PREFIX)
        # FastMCP's run() doesn't pass event_store through to http_app(),
        # so we build the ASGI app and run uvicorn directly.
        app = server.http_app(
            path=http_path,
            transport="http",
            event_store=event_store,
        )
        apply_session_idle_timeout(app, _session_idle_timeout_s())
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            timeout_graceful_shutdown=3,
            lifespan="on",
        )
    else:
        server.run(transport=transport)


def _cmd_index(args: argparse.Namespace) -> None:
    """Build the full-text search index."""
    collection = _build_collection(args)
    stats = collection.build_index(force=args.force)
    logger.info(
        "Indexed %d documents, %d chunks",
        stats.documents_indexed,
        stats.chunks_indexed,
    )
    print(f"Indexed {stats.documents_indexed} documents, {stats.chunks_indexed} chunks")
    try:
        n = collection.build_embeddings(force=args.force)
        logger.info("Embedded %d chunks", n)
        print(f"Embedded {n} chunks")
    except ValueError:
        pass  # embeddings not configured


def _cmd_search(args: argparse.Namespace) -> None:
    """Search the collection."""
    collection = _build_collection(args)

    results = collection.search(
        args.query,
        limit=args.limit,
        mode=args.mode,
        folder=args.folder,
    )
    logger.info(
        "Search complete: %d results for query=%r mode=%s",
        len(results),
        args.query,
        args.mode,
    )

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        for r in results:
            score = f" ({r.score:.4f})"
            print(f"  {r.path}{score}")
            if r.title:
                print(f"    {r.title}")


def _cmd_reindex(args: argparse.Namespace) -> None:
    """Incrementally reindex the collection."""
    collection = _build_collection(args)
    result = collection.reindex()
    logger.info(
        "Reindex complete: %d added, %d modified, %d deleted, %d unchanged",
        result.added,
        result.modified,
        result.deleted,
        result.unchanged,
    )
    print(
        f"Reindex: {result.added} added, {result.modified} modified, "
        f"{result.deleted} deleted, {result.unchanged} unchanged"
    )
    try:
        should_force = result.added > 0 or result.modified > 0 or result.deleted > 0
        n = collection.build_embeddings(force=should_force)
        logger.info("Embedded %d chunks", n)
        print(f"Embedded {n} chunks")
    except ValueError:
        pass  # embeddings not configured


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Generic markdown collection MCP server",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="enable debug logging",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # serve — flags mirror fastmcp_pvl_core.make_serve_parser so future
    # adoption (once core exposes add_serve_args) is a straight swap.
    serve_parser = sub.add_parser("serve", help="run the MCP server")
    serve_parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "http"],
        default="stdio",
        help="MCP transport: stdio (default), sse, or http (streamable-http)",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="host to bind to for http transport (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="port for http transport (default: 8000)",
    )
    serve_parser.add_argument(
        # --path is kept as an alias so existing Dockerfiles and service
        # units keep working; new invocations should prefer --http-path.
        "--http-path",
        "--path",
        default=None,
        help=(
            "mount path for http transport (default: "
            "$MARKDOWN_VAULT_MCP_HTTP_PATH or /mcp)"
        ),
    )

    # index
    index_parser = sub.add_parser("index", help="build the full-text search index")
    index_parser.add_argument(
        "--source-dir",
        help=f"path to markdown collection (overrides {_ENV_PREFIX}_SOURCE_DIR)",
    )
    index_parser.add_argument(
        "--index-path",
        help=f"path to SQLite index file (overrides {_ENV_PREFIX}_INDEX_PATH)",
    )
    index_parser.add_argument(
        "--force",
        action="store_true",
        help="drop and rebuild the index from scratch",
    )

    # search
    search_parser = sub.add_parser("search", help="search the collection")
    search_parser.add_argument("query", help="search query")
    search_parser.add_argument(
        "--source-dir",
        help=f"path to markdown collection (overrides {_ENV_PREFIX}_SOURCE_DIR)",
    )
    search_parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=10,
        help="max results (default: 10)",
    )
    search_parser.add_argument(
        "-m",
        "--mode",
        choices=["keyword", "semantic", "hybrid"],
        default="keyword",
        help="search mode (default: keyword)",
    )
    search_parser.add_argument(
        "--folder",
        help="restrict to folder",
    )
    search_parser.add_argument(
        "--json",
        action="store_true",
        help="output results as JSON",
    )

    # reindex
    reindex_parser = sub.add_parser(
        "reindex", help="incrementally reindex the collection"
    )
    reindex_parser.add_argument(
        "--source-dir",
        help=f"path to markdown collection (overrides {_ENV_PREFIX}_SOURCE_DIR)",
    )
    reindex_parser.add_argument(
        "--index-path",
        help=f"path to SQLite index file (overrides {_ENV_PREFIX}_INDEX_PATH)",
    )

    return parser


_COMMANDS = {
    "serve": _cmd_serve,
    "index": _cmd_index,
    "search": _cmd_search,
    "reindex": _cmd_reindex,
}


def main() -> None:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    configure_logging_from_env(verbose=args.verbose)

    # Root handler for markdown_vault_mcp.* — FastMCP's configure_logging only covers its own logger tree.
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)

    # Silence httpx/httpcore at DEBUG — kept inline, core doesn't own these deps.
    if args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    cmd = _COMMANDS[args.command]
    try:
        cmd(args)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
