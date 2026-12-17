"""read of a PDF or other non-text attachment answers with a pointer, not base64.

Agora AGO-1009, Plan 363 B'.  A model cannot read a PDF's or an image's bytes
as base64, so ``read`` says what the file is and where its text version is:
``note`` (plain sentences) and ``text_version`` (a path or ``None``), and no
``content`` and no ``content_base64``.  ``content`` stays absent on purpose: a
client that takes a string ``content`` as the file's text (Agora's daemon
does) must keep finding none here.  Text-typed attachments (txt, yaml, json,
...) keep today's answer.
"""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.server import make_server

if TYPE_CHECKING:
    from pathlib import Path

_ENV_CLEAR = (
    "MARKDOWN_VAULT_MCP_READ_ONLY",
    "MARKDOWN_VAULT_MCP_INDEX_PATH",
    "MARKDOWN_VAULT_MCP_EMBEDDINGS_PATH",
    "MARKDOWN_VAULT_MCP_STATE_PATH",
    "MARKDOWN_VAULT_MCP_EXCLUDE",
    "MARKDOWN_VAULT_MCP_WRITE_PREFIX",
    "MARKDOWN_VAULT_MCP_BEARER_TOKEN",
    "MARKDOWN_VAULT_MCP_AUTH_MODE",
    "MARKDOWN_VAULT_MCP_ATTACHMENT_EXTENSIONS",
    "MARKDOWN_VAULT_MCP_MAX_ATTACHMENT_SIZE_MB",
    "MARKDOWN_VAULT_MCP_GIT_REPO_URL",
    "MARKDOWN_VAULT_MCP_GIT_TOKEN",
)

PDF = b"%PDF-1.4 fake content"


@pytest.fixture
def vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    v = tmp_path / "vault"
    # Rule 1: a same-stem .md beside it.
    (v / "papers").mkdir(parents=True)
    (v / "papers" / "west-1991.pdf").write_bytes(PDF)
    (v / "papers" / "west-1991.md").write_text("# West 1991\n\nText.\n")
    # Rule 1 through originals/: the text in the parent, the stem in another case.
    (v / "shelf" / "originals").mkdir(parents=True)
    (v / "shelf" / "originals" / "Otis-1915.pdf").write_bytes(PDF)
    (v / "shelf" / "otis-1915.md").write_text("# Otis\n")
    # Rule 2: no same-stem file; a README.
    (v / "reading").mkdir()
    (v / "reading" / "strippel.pdf").write_bytes(PDF)
    (v / "reading" / "README.md").write_text("# Reading\n")
    # Rule 2 by a book index.
    (v / "book").mkdir()
    (v / "book" / "scan.pdf").write_bytes(PDF)
    (v / "book" / "00-index.md").write_text("# Book\n")
    # Rule 3: neither.
    (v / "loose").mkdir()
    (v / "loose" / "alone.pdf").write_bytes(PDF)
    # Over the 1 MB default cap.
    (v / "papers" / "big.pdf").write_bytes(b"%PDF-1.4 " + b"x" * (2 * 1024 * 1024))
    (v / "papers" / "big.md").write_text("# Big\n")
    # An image, and text-typed attachments.
    (v / "papers" / "figure.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    (v / "papers" / "notes.txt").write_text("plain words\n")
    (v / "papers" / "data.yaml").write_text("a: 1\n")
    (v / "papers" / "tool.exe").write_bytes(b"MZ")
    monkeypatch.setenv("MARKDOWN_VAULT_MCP_SOURCE_DIR", str(v))
    for var in _ENV_CLEAR:
        monkeypatch.delenv(var, raising=False)
    return v


async def _read(path: str) -> dict[str, Any]:
    server = make_server()
    async with Client(server) as client:
        result = await client.call_tool("read", {"path": path})
    # The daemon joins the text blocks and parses one JSON object.
    body: dict[str, Any] = json.loads(
        "".join(b.text for b in result.content if hasattr(b, "text"))
    )
    return body


POINTER_KEYS = {
    "path",
    "mime_type",
    "size_bytes",
    "note",
    "text_version",
    "modified_at",
    "etag",
}


@pytest.mark.usefixtures("vault")
class TestPointer:
    async def test_a_pdf_with_its_text_beside_it_names_the_text(self) -> None:
        r = await _read("papers/west-1991.pdf")
        assert set(r) == POINTER_KEYS
        assert "content" not in r
        assert "content_base64" not in r
        assert r["path"] == "papers/west-1991.pdf"
        assert r["mime_type"] == "application/pdf"
        assert r["size_bytes"] == len(PDF)
        assert r["text_version"] == "papers/west-1991.md"
        assert "PDF" in r["note"]
        assert "papers/west-1991.md" in r["note"]

    async def test_originals_look_in_the_parent_without_regard_to_case(self) -> None:
        r = await _read("shelf/originals/Otis-1915.pdf")
        assert r["text_version"] == "shelf/otis-1915.md"

    async def test_no_same_stem_text_names_the_folders_readme(self) -> None:
        r = await _read("reading/strippel.pdf")
        assert r["text_version"] is None
        assert "reading/README.md" in r["note"]

    async def test_a_book_index_serves_as_the_folders_list(self) -> None:
        r = await _read("book/scan.pdf")
        assert r["text_version"] is None
        assert "book/00-index.md" in r["note"]

    async def test_neither_says_so_and_names_a_next_act(self) -> None:
        r = await _read("loose/alone.pdf")
        assert r["text_version"] is None
        assert "No text version" in r["note"]
        assert "Next:" in r["note"]

    async def test_a_pdf_over_the_size_cap_answers_and_does_not_raise(self) -> None:
        r = await _read("papers/big.pdf")
        assert r["text_version"] == "papers/big.md"
        assert r["size_bytes"] > 2 * 1024 * 1024
        assert "content_base64" not in r

    async def test_an_image_gets_the_pointer_too(self) -> None:
        r = await _read("papers/figure.png")
        assert set(r) == POINTER_KEYS
        assert "image" in r["note"]

    async def test_the_whole_answer_is_small(self) -> None:
        for p in ("papers/west-1991.pdf", "reading/strippel.pdf", "papers/big.pdf"):
            r = await _read(p)
            assert len(json.dumps(r).encode()) < 1024


@pytest.mark.usefixtures("vault")
class TestUnchanged:
    async def test_a_text_typed_attachment_still_returns_base64(self) -> None:
        r = await _read("papers/notes.txt")
        assert base64.b64decode(r["content_base64"]) == b"plain words\n"
        assert "note" not in r
        r = await _read("papers/data.yaml")
        assert base64.b64decode(r["content_base64"]) == b"a: 1\n"

    async def test_a_missing_pdf_still_raises(self) -> None:
        server = make_server()
        async with Client(server) as client:
            with pytest.raises(ToolError, match="not found"):
                await client.call_tool("read", {"path": "papers/missing.pdf"})

    async def test_a_disallowed_extension_still_raises(self) -> None:
        server = make_server()
        async with Client(server) as client:
            with pytest.raises(ToolError, match="allowlist"):
                await client.call_tool("read", {"path": "papers/tool.exe"})

    async def test_the_etag_is_the_byte_reads_and_guards_a_rename(
        self, vault: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MARKDOWN_VAULT_MCP_READ_ONLY", "false")
        r = await _read("papers/west-1991.pdf")
        col = Collection(source_dir=vault)
        assert r["etag"] == col.read_attachment("papers/west-1991.pdf").etag
        server = make_server()
        async with Client(server) as client:
            await client.call_tool(
                "rename",
                {
                    "old_path": "papers/west-1991.pdf",
                    "new_path": "papers/west-1991-moved.pdf",
                    "if_match": r["etag"],
                },
            )
        assert (vault / "papers" / "west-1991-moved.pdf").read_bytes() == PDF

    async def test_the_description_no_longer_promises_base64_for_a_pdf(self) -> None:
        server = make_server()
        async with Client(server) as client:
            tools = {t.name: t for t in await client.list_tools()}
        desc = tools["read"].description or ""
        assert "text_version" in desc
        assert "For attachments (pdf, png, etc.): returns base64" not in desc


def test_svg_is_not_a_pointer_kind() -> None:
    """SVG is XML text a reader can use; it keeps the byte read (AGO-1009 review nit)."""
    from markdown_vault_mcp.types import NOT_TEXT_ATTACHMENT_KINDS

    assert "svg" not in NOT_TEXT_ATTACHMENT_KINDS
    assert "png" in NOT_TEXT_ATTACHMENT_KINDS
