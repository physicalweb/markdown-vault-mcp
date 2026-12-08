"""Exception types for markdown-vault-mcp."""


class MarkdownMCPError(Exception):
    """Base exception for all markdown-vault-mcp errors."""


class DocumentNotFoundError(MarkdownMCPError):
    """Raised when the requested document path does not exist on disk."""


class ReadOnlyError(MarkdownMCPError):
    """Raised when a write operation is attempted on a read-only collection."""


class EditConflictError(MarkdownMCPError):
    """Raised when ``old_text`` is not found or appears more than once in a document.

    Attributes:
        closest_match_line: 1-based file line where ``old_text`` first diverges.
        first_diff_char: Character offset of the divergence within that line.
        expected_snippet: The divergent ``old_text`` line (truncated).
        found_snippet: The corresponding file line (truncated, empty past EOF).
        file_text: The file's own text there, unchanged, at most 1,500 characters.
        file_text_cut: True when ``file_text`` is not the whole passage.
        near_lines: The lines of several places about equally near (the rest is None).
    """

    def __init__(
        self,
        message: str,
        *,
        closest_match_line: int | None = None,
        first_diff_char: int | None = None,
        expected_snippet: str | None = None,
        found_snippet: str | None = None,
        file_text: str | None = None,
        file_text_cut: bool = False,
        near_lines: list[int] | None = None,
    ) -> None:
        super().__init__(message)
        self.closest_match_line = closest_match_line
        self.first_diff_char = first_diff_char
        self.expected_snippet = expected_snippet
        self.found_snippet = found_snippet
        self.file_text = file_text
        self.file_text_cut = file_text_cut
        self.near_lines = near_lines


class DocumentExistsError(MarkdownMCPError):
    """Raised when the target path already exists (e.g. rename destination)."""


class ConcurrentModificationError(MarkdownMCPError):
    """Raised when an ``if_match`` etag does not match the current file state.

    Attributes:
        path: Relative path of the document that was modified concurrently.
        expected: The etag value the caller provided.
        actual: The etag value found on disk.
    """

    def __init__(self, path: str, expected: str, actual: str) -> None:
        self.path = path
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Concurrent modification on {path}: "
            f"expected etag {expected!r}, actual {actual!r}"
        )


class ConfigurationError(MarkdownMCPError):
    """Raised for invalid or unsupported configuration at startup."""


class SemanticSearchUnavailableError(MarkdownMCPError, ValueError):
    """Raised by semantic or hybrid search, or ``get_similar``, while no vector index is ready.

    The server builds the vector index in the background at startup; the
    build may still be running, or may have failed and be waiting to retry
    (AGO-932).  Keyword search works meanwhile.  A ``ValueError``, so
    callers that already treat a missing index as "no similar notes"
    (``get_context``) keep doing so.
    """
