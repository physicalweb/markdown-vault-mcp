"""Filesystem traversal helpers."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

# pathlib's Path.glob / Path.rglob do not recurse into symlinked
# subdirectories by default — the behavior was unspecified pre-3.13 and an
# explicit recurse_symlinks=False default in 3.13+. Pass recurse_symlinks=True
# on 3.13+ to enable symlink-farm vault layouts (issue #508). The kwarg does
# not exist on 3.11/3.12 where pathlib's symlink behavior is buggy and
# inconsistent; users with symlink farms on those versions need to upgrade.
#
# A link is followed only to a target inside the vault: every walk drops what
# is_inside_vault() refuses (AGO-1098).
#
# Warning: vault symlinks must not form cycles. A self-referential link
# (e.g. ``vault/loop -> vault/``) hangs the scan with no cycle detection.
GLOB_SYMLINK_KWARGS: dict[str, Any] = (
    {"recurse_symlinks": True} if sys.version_info >= (3, 13) else {}
)


def is_inside_vault(path: Path, source_dir: Path) -> bool:
    """Return ``True`` if the real path of *path*, links resolved, is under *source_dir*'s (AGO-1098).

    Fails closed: a path that cannot be resolved (a link cycle) is not inside.
    """
    try:
        return path.resolve().is_relative_to(source_dir.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def is_vault_file(path: Path, source_dir: Path) -> bool:
    """Return ``True`` if *path* is a file that exists inside the vault (AGO-1098).

    For what an index holds: the link a row was read through may be gone, and
    a missing path resolves inside.
    """
    return is_inside_vault(path, source_dir) and path.is_file()
