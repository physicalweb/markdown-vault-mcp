"""Hand memory freed by index work back to the operating system (AGO-1141).

Embedding a document builds its vectors as Python lists of floats, megabytes
at a time, between small allocations that stay.  glibc keeps the freed space
inside its heaps, so each large document left the process a step bigger for
the rest of its life, with nothing leaked: after a start, about 350 of 940 MB
was free space it still held.  ``malloc_trim`` returns such pages, from the
middle of every heap too.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import time
from typing import TYPE_CHECKING, ParamSpec, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")


@functools.lru_cache(maxsize=1)
def _malloc_trim() -> Callable[[int], int] | None:
    """glibc's ``malloc_trim``, or ``None`` where the C library has none (musl, macOS)."""
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError, TypeError):
        logger.info("malloc_trim: not in this C library; freed memory is not returned")
        return None
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    return trim


def release_free_memory() -> bool:
    """Return freed heap pages to the operating system.

    Never raises: it is called after work that has already succeeded.  The
    call runs without the interpreter lock.

    Returns:
        ``True`` if any memory was returned.
    """
    trim = _malloc_trim()
    if trim is None:
        return False
    t0 = time.monotonic()
    released = bool(trim(0))
    logger.debug(
        "malloc_trim: released=%s in %.0f ms", released, (time.monotonic() - t0) * 1000
    )
    return released


def releases_free_memory(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorate *fn* so freed memory is returned once it ends, however it ends.

    A decorator, not a last line in the function: the function's own lists are
    freed only when it returns.
    """

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return fn(*args, **kwargs)
        finally:
            release_free_memory()

    return wrapper
