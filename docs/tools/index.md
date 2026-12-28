# MCP Tools

markdown-vault-mcp exposes MCP tools across several categories. Write tools are only available when `MARKDOWN_VAULT_MCP_READ_ONLY=false`.

<!-- DOMAIN-TOOLS-LIST-START -->

## Quick Reference

| Tool | Category | Description |
|------|----------|-------------|
| [`search`](#search) | Read | Hybrid full-text + semantic search with optional frontmatter filters |
| [`read`](#read) | Read | Read a document or attachment by relative path |
| [`list_documents`](#list_documents) | Read | List indexed documents and optionally attachments |
| [`list_folders`](#list_folders) | Read | List all folder paths in the vault |
| [`list_tags`](#list_tags) | Read | List all unique frontmatter tag values |
| [`stats`](#stats) | Read | Get collection statistics and capabilities |
| [`embeddings_status`](#embeddings_status) | Read | Check embedding provider and vector index status |
| [`get_backlinks`](#get_backlinks) | Read | Find all documents that link to a given document |
| [`get_outlinks`](#get_outlinks) | Read | Find all links from a document, with existence check |
| [`get_broken_links`](#get_broken_links) | Read | Find all links pointing to non-existent documents |
| [`get_similar`](#get_similar) | Read | Find semantically similar notes by document path |
| [`get_recent`](#get_recent) | Read | Get the most recently modified notes |
| [`get_context`](#get_context) | Read | Get a consolidated context dossier for a note |
| [`get_orphan_notes`](#get_orphan_notes) | Read | Find notes with no inbound or outbound links |
| [`get_most_linked`](#get_most_linked) | Read | Find the most-linked-to notes ranked by backlink count |
| [`get_connection_path`](#get_connection_path) | Read | Find the shortest path between two notes via link graph |
| [`get_history`](#get_history) | Read (git) | List commits that touched a note or the whole vault |
| [`get_diff`](#get_diff) | Read (git) | Return a unified diff of a note between two points in history |
| [`note_section`](#note_section) | Read (git) | A daemon read: quote a section's opening, dated by git blame (for the Agora arrival line) |
| [`notes_naming`](#notes_naming) | Read (git) | A daemon read: which of one author's notes name a source, since when, and in what words (for the Agora source line) |
| [`reindex`](#reindex) | Admin | Force a full reindex of the vault |
| [`build_embeddings`](#build_embeddings) | Admin | Build or rebuild vector embeddings |
| [`write`](#write) | Write | Create or overwrite a document or attachment |
| [`edit`](#edit) | Write | Replace a unique text span in a document |
| [`delete`](#delete) | Write | Delete a document or attachment |
| [`rename`](#rename) | Write | Rename/move a document, attachment or folder |
| [`fetch`](#fetch) | Write | Download from URL and save to vault |
| [`create_download_link`](#create_download_link) | Write | Generate a one-time download URL for a vault file |
| [`create_upload_link`](#create_upload_link) | Write | Mint a one-time HTTPS POST URL for pushing bytes into the vault |
| [`git_sync`](#git_sync) | Write (git) | Force an immediate git pull / push / both, bypassing the periodic loops |
| [`browse_vault`](#browse_vault) | Apps | Open the vault explorer SPA |
| [`show_context`](#show_context) | Apps | Open the Context Card for a note |

---

## Search & Discovery

### `search`

Find documents matching a query using full-text or semantic search.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `query` | string | required | Natural language or keyword query string |
| `limit` | int | `10` | Maximum results to return |
| `mode` | string | `"keyword"` | `"keyword"` (FTS5/BM25), `"semantic"` (vector similarity), or `"hybrid"` (reciprocal rank fusion) |
| `folder` | string | `null` | Restrict to documents under this folder path |
| `filters` | object | `null` | Filter by indexed frontmatter field values (e.g. `{"tags": "pacing"}`) |
| `chunks_per_file` | int | server default (`2`) | Maximum number of matching sections returned per file. Overrides `MARKDOWN_VAULT_MCP_CHUNKS_PER_FILE` for this call. `0` is rejected. |
| `snippet_words` | int | server default (`200`) | Approximate word budget for each section's `content` field. `0` returns the full chunk. Overrides `MARKDOWN_VAULT_MCP_SNIPPET_WORDS` for this call. |

**Returns:** List of grouped result dicts ranked by relevance, one entry per file with up to `chunks_per_file` best-matching sections. Each entry contains: `path`, `title`, `folder`, `score` (max section score), `search_type`, `frontmatter`, and `sections` — a list of `{heading, content, score}` dicts sorted by score then document order.

**On no match** the result is one object instead of an empty list: `{"results": [], "coverage": {...}, "note": "..."}`. `coverage` holds `folder`, `mode`, `filters`, `documents_indexed` (under the folder), `newest_indexed_at` (ISO UTC, or `null` when not recorded), `files_on_disk`, `on_disk_not_indexed` with up to five `on_disk_not_indexed_paths`, `changed_on_disk_since_indexed`, and `embeddings` (semantic/hybrid only: `available`, `chunk_count`). `note` is one sentence from those numbers; when a file under the folder is missing from the index or changed since it was indexed, it says a miss there is not absence.

!!! note "Grouped result shape"
    Each file appears at most once in results, with up to `chunks_per_file` sections nested under `sections`. The top-level `score` is the maximum of the section scores (MaxP aggregation). Iterate `sections` to drill into individual matches.

!!! note "Snippet content and full-chunk recovery"
    By default, each section's `content` is a snippet of approximately 200 words centered on the query terms — not the full chunk. Pass `snippet_words=0` to receive the complete chunk. To read the full section after receiving a search result, call `read(path=result["path"], section=result["sections"][0]["heading"])` — this returns the entire chunk from the index without re-reading the whole document.

!!! tip "Choosing a search mode"
    - Use `mode="hybrid"` when semantic search is available — it combines keyword precision with semantic understanding
    - Use `mode="keyword"` for exact term matches
    - Use `mode="semantic"` for meaning-based similarity
    - Check `stats` to see if `semantic_search_available` is true

**Example usage:**

```json
{
  "query": "character development techniques",
  "mode": "hybrid",
  "limit": 5,
  "filters": {"tags": "craft"}
}
```

### `read`

Read the full content of a document or attachment by path. When combined with search, the optional `section` parameter lets you retrieve the full content of a specific chunk without loading the entire document.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | required | Relative path to the document or attachment (e.g. `"Journal/note.md"` or `"assets/diagram.pdf"`) |
| `section` | string | `null` | Optional heading to select a single section chunk. Pass the `heading` field from a `search` result to retrieve the full chunk content. Matching collapses internal whitespace on both sides — `"1.3.  Reducing..."` (two spaces) matches a stored `"1.3. Reducing..."` (one space) and vice versa. On miss, the error lists the document's actual stored headings so callers can recover. Raises an error if the heading is not found or is empty. |

!!! tip "Recovering full chunks after search"
    When `search` returns a snippet result, pass `result["heading"]` as the `section` parameter to recover the complete chunk: `read(path=result["path"], section=result["heading"])`. If the document has no sub-headings (preamble content), omit `section` to read the whole document.

!!! note "Heading matching tolerates whitespace differences"
    The `section` lookup compares heading strings after collapsing all whitespace runs to single spaces (and stripping leading/trailing whitespace). This handles the common case where an LLM caller infers a heading from a rendered TOC that normalises whitespace differently from the source markdown. Markdown emphasis (`**bold**`, `_italic_`) and case are still significant — pass the heading as it would appear in the document source.

**Context cost:** every byte returned counts against the LLM's context
budget. Reads above `MARKDOWN_VAULT_MCP_MAX_NOTE_READ_BYTES` (default
256 KB for `.md`) or `MARKDOWN_VAULT_MCP_MAX_ATTACHMENT_SIZE_MB` (default
1 MB for binaries) raise an error with the right alternative —
`section=result["heading"]` for partial markdown reads (see the tip
above), `create_download_link()` for binary transfer.

**Returns:**

=== "Markdown document"

    ```json
    {
      "path": "Journal/note.md",
      "title": "My Note",
      "folder": "Journal",
      "content": "The markdown body...",
      "frontmatter": {"title": "My Note", "tags": ["journal"]},
      "modified_at": 1741564800.0
    }
    ```

=== "Attachment"

    ```json
    {
      "path": "assets/diagram.pdf",
      "mime_type": "application/pdf",
      "size_bytes": 12345,
      "content_base64": "<base64 string>",
      "modified_at": 1741564800.0
    }
    ```

### `list_documents`

List documents (and optionally attachments) in the collection.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `folder` | string | `null` | Return only documents in this folder |
| `pattern` | string | `null` | Unix glob matched against relative paths (e.g. `"Journal/*.md"`) |
| `include_attachments` | bool | `false` | When true, also returns non-`.md` files that match the configured allowlist |

**Returns:** List of info dicts. Every entry has a `kind` field (`"note"` or `"attachment"`). Body content is not included — call `read` for full text.

### `list_folders`

List all folder paths that contain documents. Use this to discover valid folder names for filtering `search` or `list_documents`. The root folder (top-level documents) is represented as an empty string `""`.

**Returns:** Sorted list of folder paths, e.g. `["", "Journal", "Projects"]`.

### `list_tags`

List all distinct values for a frontmatter field across the collection.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `field` | string | `"tags"` | Frontmatter field name to enumerate. Must match a field in `indexed_frontmatter_fields` (check `stats`) |

**Returns:** Sorted list of distinct string values, e.g. `["craft", "pacing", "worldbuilding"]`.

### `stats`

Get an overview of the collection's size, capabilities, and configuration. Call this at the start of a session to understand what the collection contains and what search modes are available.

**Returns:**

```json
{
  "document_count": 42,
  "chunk_count": 156,
  "folder_count": 5,
  "semantic_search_available": true,
  "indexed_frontmatter_fields": ["tags", "cluster"],
  "attachment_extensions": ["pdf", "png", "jpg"]
}
```

### `embeddings_status`

Check the embedding provider configuration and vector index status. Use this to diagnose why semantic search is unavailable.

**Returns:**

```json
{
  "available": true,
  "provider": "OllamaProvider",
  "chunk_count": 156,
  "path": "/data/state/embeddings/embeddings"
}
```

---

## Index Management

### `reindex`

Incrementally update the full-text search index to reflect file changes made outside this server. Only processes changed files — unchanged documents are skipped.

If semantic search is already active (vector index loaded), this also re-embeds changed documents automatically.

**Returns:** `{"added": 3, "modified": 1, "deleted": 0, "unchanged": 38}`

### `build_embeddings`

Build vector embeddings to enable semantic and hybrid search. This can be slow for large collections.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `force` | bool | `false` | When true, discards existing embeddings and rebuilds from scratch. Use only if the embedding model has changed |

**Returns:** `{"chunks_embedded": 156}`

!!! note "When to use"
    Call `build_embeddings` once to enable semantic search for the first time. After that, `reindex` handles incremental re-embedding automatically.

---

## Write Operations

!!! warning "Write tools require `MARKDOWN_VAULT_MCP_READ_ONLY=false`"
    These tools are hidden when the server is in read-only mode (the default).

### `write`

Create or overwrite a document or attachment.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `path` | string | Relative path. Extension determines handling (`.md` = note, else attachment) |
| `content` | string | Full markdown body for `.md` files (excluding frontmatter). Ignored for attachments |
| `frontmatter` | object | Optional YAML frontmatter dict for `.md` files. Ignored for attachments |
| `content_base64` | string | Base64-encoded binary content for attachment files. Required when path is not `.md` |

**Context cost:** the `content` parameter (text) is bounded only by the
LLM's own output budget.  The `content_base64` parameter (binary) inflates
by ~33%; for files >100 KB use [`create_upload_link`](#create_upload_link)
instead — bytes flow over plain HTTP, not through MCP context.

**Returns:** `{"path": "Journal/note.md", "created": true, "etag": "3f2a…", "lines": {"first": 1, "last": 12}}`

`etag` is the file's etag as written — the same value `read` would return — so it can be passed as `if_match` to the next `write` or `edit` without re-reading.

A `.md` write is read back as [`edit`](#edit) is: over an existing note it
returns `diff` and `lines`; a new note returns `lines`, its whole range.
`commit` is added when the server pushes on write, and `diff_truncated` when
the diff is cut. An attachment's result carries none of these.

!!! warning
    `write` replaces the entire file — use `edit` for targeted changes to existing documents.

### `edit`

Make a targeted text replacement in an existing document. Supports three modes:

- **Exact match** (`old_text` only) — must appear exactly once in the document.
- **Line-range** (`line_start` + `line_end`, no `old_text`) — replaces the specified lines. Pass `if_match` for safety.
- **Scoped match** (`old_text` + `line_start`/`line_end`) — searches for `old_text` within the specified line range only.

**Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `path` | string | Yes | Relative path to the document |
| `old_text` | string | Conditional | Text to replace. Required unless using line-range mode |
| `new_text` | string | Yes | Replacement text |
| `if_match` | string | No | Etag from `read` for optimistic concurrency |
| `line_start` | integer | Conditional | First line to replace (1-based, inclusive). Required with `line_end` |
| `line_end` | integer | Conditional | Last line to replace (1-based, inclusive). Required with `line_start` |

**Returns:** `{"path": "Journal/note.md", "replacements": 1, "match_type": "exact", "etag": "3f2a…"}`

`match_type` is `"exact"` when the text matched byte-for-byte, or `"normalized"` when it matched after Unicode/whitespace normalization.

`etag` is the file's etag after the edit — the same value `read` would return — so several edits can be chained under `if_match` without re-reading between them.

The result also reads the edit back, so the caller need not `read` the note again:

| Field | Description |
|-------|-------------|
| `diff` | Unified diff (git's format, 3 lines of context, `a/`/`b/` path headers) of the note before and after the edit, computed from the text on disk, so it shows what a normalized match really replaced |
| `lines` | `{"first": n, "last": n}`: the range of the new text that covers every change, so it may span unchanged lines between two changes (for a change that only removes lines, the line after the cut, or the line before it at the end of the note) |
| `commit` | The id of the edit's commit, as on the remote; only when the server pushes on write (`MARKDOWN_VAULT_MCP_GIT_PUSH_ON_WRITE`) |
| `diff_truncated` | `{"shown": n, "total": n, "reason": "lines"}` (counts in diff lines), only when the diff ran past 120 lines or 16 KB and was cut at a whole line; `reason` is `"lines"` or `"bytes"`, the bound that cut it. Read the note for the rest |

!!! tip "Usage pattern"
    Always call `read` first to get the exact current text. For small edits, use `old_text` (exact match). For large block replacements, use `line_start`/`line_end` (1-based, counted over the whole file, frontmatter included; `read` does not number the lines). Frontmatter can be edited — `old_text` may span the YAML block.

!!! info "Normalized matching"
    When exact match fails, the tool automatically tries a normalized comparison: Unicode NFC, dash normalization (en-dash/em-dash → hyphen), smart quote normalization, whitespace collapsing. If a unique match is found, it proceeds and returns `match_type: "normalized"`.

!!! warning "Diagnostic errors"
    When no match is found, the error message includes diagnostic info: the closest matching line number, the character position of the first difference, and short snippets showing what was expected vs. what was found. This helps identify the exact mismatch.

### `delete`

Permanently delete a document or attachment. For `.md` documents, also removes from all search indices.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `path` | string | Relative path to the document or attachment to delete |

**Returns:** `{"path": "Journal/old-note.md"}`

!!! danger
    This is irreversible unless git history exists. Confirm the path with the user before calling.

### `rename`

Rename a document or attachment, or move it to a different folder. Parent directories for the new path are created automatically.

When `old_path` is a folder, the whole folder moves with its tree kept, in one commit under git. With `update_links=true`, links in other documents to every moved note are rewritten. A move onto an existing path, or into the folder's own subtree, is refused; `if_match` is not accepted for a folder.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `old_path` | string | Current relative path of a document, attachment or folder |
| `new_path` | string | Target relative path. Fails if `new_path` already exists |
| `if_match` | string | Optional etag from a previous `read` (files only) |
| `update_links` | bool | Rewrite links in other documents to the moved note(s). Default `false` |

**Returns:** `{"old_path": "drafts/idea.md", "new_path": "projects/idea.md", "updated_links": 0}`

### `fetch`

Download a file from a URL and save it to the vault as a note or attachment. Designed for MCP-to-MCP file transfer when content is too large for the LLM context window.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `url` | string | required | Source URL to download. Only `http`/`https` schemes allowed; private/loopback IPs are blocked; redirects are not followed (SSRF protection) |
| `path` | string | required | Destination path in vault. Extension determines handling: `.md` for notes, anything else for attachments |
| `frontmatter` | object | `null` | Optional YAML frontmatter dict for `.md` files. Ignored for attachments |
| `if_match` | string | `null` | Optional etag from a previous `read` call for optimistic concurrency |
| `timeout_s` | float | `30.0` | Download timeout in seconds |

**Context cost:** zero — the file is downloaded server-side.  Reference
the saved file by `path` for downstream tools rather than `read()`-ing it
back into context.

**Returns:** `{"path": "notes/report.md", "created": true, "content_length": 4096, "content_type": "text/markdown"}`

!!! note "Dependency"
    Requires `httpx`. Install with `pip install 'markdown-vault-mcp[all]'`.

### `create_download_link`

Generate a one-time download URL for a vault file. The link expires after a single use. Useful for MCP-to-MCP file transfer where the receiving server can fetch the file directly.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | required | Relative path to the vault file to share |
| `ttl_seconds` | int | `300` | Link lifetime in seconds |

**Returns:** `{"download_url": "https://mcp.example.com/artifacts/abc123", "expires_in_seconds": 300, "path": "notes/report.md", "content_type": "text/markdown"}`

!!! note "Requirements"
    Only available with HTTP or SSE transport. Requires `MARKDOWN_VAULT_MCP_BASE_URL` to be set.

### `create_upload_link`

Mint a one-time HTTPS POST URL for pushing bytes into the vault. The
agent receives the URL and an expiry hint; the actual file content
flows over plain HTTP, not through MCP context, avoiding the ~33% base64
inflation that `write(content_base64=...)` incurs.

!!! info "Effective size cap"
    Uploads are bounded only by the network-tier cap
    (`MARKDOWN_VAULT_MCP_UPLOAD_MAX_BYTES`, default 10 MiB).  The
    in-Collection `MARKDOWN_VAULT_MCP_MAX_ATTACHMENT_SIZE_MB` cap that
    applies to `write(content_base64=...)` is bypassed on the upload
    path — those bytes flow over HTTP and never touch LLM context, so
    the context-budget cap is the wrong gate here.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_id` | string | required | Single safe filename to store the upload as in the vault. Must be one path segment per pvl-core's `ExchangeURI.validate_segment` rules — **no slashes, no `..`, no leading/trailing whitespace, no control bytes**. Use `target_id="screenshot.png"`, not `target_id="assets/screenshot.png"`. Extension determines handling: `.md` → note (UTF-8 decoded), anything else → attachment (raw bytes). |
| `ttl_seconds` | int | server default (`300`) | Requested link lifetime. Clamped to `[1, MARKDOWN_VAULT_MCP_UPLOAD_TTL_MAX]` (default ceiling `3600`). |
| `max_bytes` | int \| null | server default (`MARKDOWN_VAULT_MCP_UPLOAD_MAX_BYTES`, default 10 MiB) | Per-link body cap. Pass a smaller value to constrain a specific upload below the operator default; non-positive values fall back to the default. The HTTP route returns `413` when the actual POST body exceeds the cap. |
| `extra` | dict \| null | `null` | Opaque caller-supplied dict passed verbatim to the receiver. MV's receiver ignores it; useful to record provenance (e.g. `{"source": "claude-desktop"}`) alongside the upload for future receivers. |

**Returns:** `{"upload_url": "https://mcp.example.com/markdown-vault-mcp/uploads/<token>", "expires_in_seconds": 300, "target_id": "screenshot.png"}`

**Usage:**

1. Agent calls `create_upload_link(target_id="screenshot.png")` and receives an `upload_url`.
2. The agent (or a local helper) POSTs the bytes to the URL:

    ```bash
    curl -X POST --data-binary @screenshot.png "https://mcp.example.com/markdown-vault-mcp/uploads/<token>"
    ```

3. The server responds `200 OK` with `{"path": "screenshot.png", "size_bytes": 12345}` once the bytes are committed to the vault.
4. Subsequent calls (`read`, `search`, `get_context`, etc.) can reference the stored file by `path`.

**Validation:** the pre-link validator enforces (a) `target_id` is a
single safe filename per pvl-core's segment rules — slashes, `..`,
leading/trailing whitespace, and control bytes are rejected at link
creation time; (b) for `.md` filenames, the resolved path stays under
`source_dir`; (c) for non-`.md` filenames, the extension is in the
configured attachment allowlist
(`MARKDOWN_VAULT_MCP_ATTACHMENT_EXTENSIONS`). All three checks raise
`ValueError` from the tool call so the agent learns about the
mis-target before wasting a POST.  Note: rule (a) is enforced upstream
by pvl-core's `ExchangeURI.validate_segment` *before* MV's pre-link
validator runs, so the error message for slash/`..`/whitespace cases
comes from pvl-core, not MV.

**Errors:**

- `ValueError` at link-creation time — invalid `target_id` (slash, `..`,
  forbidden segment, disallowed extension, would escape `source_dir`).
- HTTP `400` on POST — body cannot be read or decoded (e.g. `.md` upload
  with non-UTF-8 bytes).
- HTTP `404` on POST — token unknown (already consumed, expired, or
  wrong server).
- HTTP `410` on POST — token expired between mint and POST.
- HTTP `413` on POST — body exceeds `MARKDOWN_VAULT_MCP_UPLOAD_MAX_BYTES`
  (default 10 MiB).
- HTTP `415` on POST — unsupported content/encoding combination per the
  spec.
- HTTP `500` on POST — receiver raised an unhandled exception.

**Tag:** `write` — hidden when `MARKDOWN_VAULT_MCP_READ_ONLY=true`.

!!! note "Requirements"
    Only available with HTTP or SSE transport. Requires
    `MARKDOWN_VAULT_MCP_BASE_URL` to be set so the URL the tool returns
    is reachable from the caller. The route is auto-mounted by
    `register_file_exchange_upload(...)` when both conditions are met.

---

### `git_sync`

Force an immediate `git pull` / `git push` / both, bypassing the periodic
pull interval and write-idle push delay. Returns a structured payload
with the local HEAD SHA, branch, and per-leg results so an LLM agent can
confirm "your changes are now on the remote" or recover from a divergent
history before continuing the conversation.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `direction` | `"pull"` \| `"push"` \| `"both"` | `"both"` | Which leg(s) to run. `"both"` runs pull first, then push; if pull fails (`pull.applied=false`) the push leg is skipped and `push` stays `null` so a callable can inspect `pull.reason` before retrying. |
| `dry_run` | bool | `false` | When `true`, the pull leg runs `git fetch` and reports what *would* happen (`would_apply: bool`, projected `to_sha`) without moving HEAD. The push leg has no safe local probe for "would the remote accept this", so a dry-run push is a no-op that returns `applied=false` with `reason="dry_run_unsupported"`. |

**Returns:** Dict with the following fields:

- `direction` (str) — the requested direction, echoed back.
- `head_sha` (str) — local HEAD SHA after the operation. Differs from
  the pre-call HEAD when the pull leg advanced the branch.
- `branch` (str) — current branch name (or `"HEAD"` on detached HEAD).
- `pull` (dict | null) — payload from the pull leg, or `null` when
  `direction="push"`. Fields: `applied`, `fast_forward`,
  `commits_pulled`, `from_sha`, `to_sha`; optional `reason`,
  `conflict_files`; `would_apply` (only in `dry_run` mode).
  `commits_pulled` is reliable on the fast-forward path. On
  `reason="rebased"` and `reason="conflicts_resolved_with_siblings"` it
  is `0` even when HEAD advanced — the rebase replays local commits *on
  top of* the upstream rather than fast-forwarding, so inspect
  `from_sha != to_sha` to detect the actual change.
- `push` (dict | null) — payload from the push leg, or `null` when
  `direction="pull"` or when the pull leg failed in
  `direction="both"`. Fields: `applied`, `commits_pushed`,
  `remote_sha_before`, `remote_sha_after`; optional `reason`, `hint`.
- `dry_run` (bool) — present only when `dry_run=true` was passed.

**Examples:**

Successful both-direction sync (clean fast-forward + clean push):

```json
{
  "direction": "both",
  "head_sha": "abc1234",
  "branch": "main",
  "pull": {
    "applied": true,
    "fast_forward": true,
    "commits_pulled": 3,
    "from_sha": "9999999",
    "to_sha": "abc1234"
  },
  "push": {
    "applied": true,
    "commits_pushed": 5,
    "remote_sha_before": "8888888",
    "remote_sha_after": "abc1234"
  }
}
```

Pull with conflict (Syncthing-style sibling resolution per
[#232](https://github.com/pvliesdonk/markdown-vault-mcp/issues/232)):

```json
{
  "direction": "pull",
  "head_sha": "abc1234",
  "branch": "main",
  "pull": {
    "applied": true,
    "fast_forward": false,
    "commits_pulled": 0,
    "from_sha": "9999999",
    "to_sha": "abc1234",
    "reason": "conflicts_resolved_with_siblings",
    "conflict_files": ["Notes/2026-05-09.conflict-mcp-20260511-114203.md"]
  },
  "push": null
}
```

The pull *succeeded* (`applied=true`): HEAD now points at the remote tip
and the local edits that conflicted with the remote were preserved as
`.conflict-mcp-<timestamp>.md` siblings on the same path. The remote
version wins on the canonical path; the LLM should read the listed
sibling(s) and propose how to merge the local content back in.
`commits_pulled` is `0` on this path because the rebase replays local
commits *on top of* the remote — the remote commits are reconciled, not
"pulled forward" in the linear-history sense.

Push rejected as non-fast-forward:

```json
{
  "direction": "push",
  "head_sha": "abc1234",
  "branch": "main",
  "push": {
    "applied": false,
    "commits_pushed": 0,
    "remote_sha_before": "9999999",
    "remote_sha_after": "9999999",
    "reason": "non_fast_forward",
    "hint": "Remote has commits the local clone has not seen.  Run git_sync(direction='pull') to reconcile (fast-forward when possible, Syncthing-style siblings on real conflict), then retry git_sync(direction='push')."
  }
}
```

**`pull.reason` values** (set on every non-fast-forward outcome and on
failures; `null` for clean fast-forwards and dry-runs):

| Reason | Meaning | `applied` |
|--------|---------|-----------|
| `"fetch_failed"` | `git fetch origin` exited non-zero (network / auth / proxy). HEAD did not move. | `false` |
| `"no_remote"` | Neither `@{upstream}` nor `origin/HEAD` could be resolved on the local clone. | `false` |
| `"rebased"` | Local and remote diverged but `git rebase @{upstream}` replayed local commits cleanly. `conflict_files` empty. | `true` |
| `"conflicts_resolved_with_siblings"` | Rebase hit real conflicts; resolved by accepting upstream and writing local versions as `.conflict-mcp-*` siblings (#232). `conflict_files` populated. | `true` |
| `"conflict_resolution_failed"` | The conflict-resolution loop could not produce a recoverable working tree; rebase was aborted. HEAD did not move. | `false` |
| `"non_fast_forward_with_conflicts"` | Rare catastrophic fallback when even the conflict-resolution path could not stabilise the working tree. HEAD did not move. | `false` |

**`push.reason` values** (`null` on success including the
already-up-to-date no-op):

| Reason | Meaning | `applied` |
|--------|---------|-----------|
| `"dry_run_unsupported"` | Caller passed `dry_run=true`. Git has no safe local probe for "would the remote accept this", so the push leg is a deliberate no-op. | `false` |
| `"no_remote"` | Upstream tracking branch could not be resolved (no `@{upstream}` and no `origin/HEAD`). Push not attempted. | `false` |
| `"non_fast_forward"` | Remote rejected the push because the local branch is not a strict descendant of the remote tip. `hint` points at `git_sync(direction='pull')` to reconcile first. | `false` |
| `"push_failed"` | `git push origin` exited non-zero for any other reason (network, auth, server-side hook). `hint` carries the truncated stderr. | `false` |

**Context cost:** small — structured dict only, no file bytes.

**Tag:** `{write, git-managed}`. Hidden when
`MARKDOWN_VAULT_MCP_READ_ONLY=true` or when the deployment is not in
managed git mode (`MARKDOWN_VAULT_MCP_GIT_REPO_URL` not set).

**Errors:**

- `ValueError` — raised at call time when the underlying strategy is
  not a managed `GitWriteStrategy` (i.e. `MARKDOWN_VAULT_MCP_GIT_REPO_URL`
  is unset). The visibility tag normally hides the tool in that case;
  this error guards the path where a client invokes the tool by name
  despite it not being advertised.

!!! note "Requirements"
    Only available in managed git mode. Set
    `MARKDOWN_VAULT_MCP_GIT_REPO_URL` and a working
    `MARKDOWN_VAULT_MCP_GIT_TOKEN` (with the
    `MARKDOWN_VAULT_MCP_GIT_USERNAME` appropriate for your provider —
    see the [Git Integration guide](../guides/git-integration.md#provider-username-reference)).

---

## Link Graph

### `get_backlinks`

Find all documents that link to a given document.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `path` | string | Relative path to the target document |

**Returns:** List of documents containing links to the given path.

### `get_outlinks`

Find all links from a document, with existence check.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `path` | string | Relative path to the source document |

**Returns:** List of link targets with an `exists` field indicating whether the target document is in the vault.

### `get_broken_links`

Find all links across the vault pointing to non-existent documents.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `folder` | string | `null` | Optional folder filter; only checks links from documents in this folder |

**Returns:** List of entries with `source_path`, `source_title`, `target_path`, `link_text`, `link_type`, `fragment`, and `raw_target` fields.

### `get_similar`

Find semantically similar notes by document path. Requires embeddings to be built.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | required | Relative path to the document |
| `limit` | int | `10` | Maximum files to return |
| `chunks_per_file` | int | server default (`2`) | Maximum number of matching sections returned per file. Overrides `MARKDOWN_VAULT_MCP_CHUNKS_PER_FILE` for this call. `0` is rejected. |

**Returns:** List of grouped similar-document dicts ranked by cosine similarity, one entry per file with up to `chunks_per_file` best-matching sections. Each entry contains: `path`, `title`, `folder`, `score` (max section score), `search_type` (`"semantic"`), `frontmatter`, and `sections` — a list of `{heading, content, score}` dicts sorted by score then document order.

!!! note "Grouped result shape"
    Returns one entry per file with up to `chunks_per_file` best-matching sections. Default is 2 sections per file; pass `chunks_per_file=1` for compact dossiers.

### `get_recent`

Get the most recently modified notes.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | int | `20` | Maximum results to return |
| `folder` | string | `null` | Optional folder filter; only returns notes from this folder (e.g. `"Journal"`) |

**Returns:** List of notes with Unix timestamps (`modified_at` as float), sorted by modification time (newest first).

### `get_context`

Get a consolidated context dossier for a note. Combines backlinks, outlinks, similar notes, folder peers, tags, and modification time into a single response.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | required | Relative path to the document |
| `similar_limit` | int | `5` | Max similar files to include. Pass `0` to skip the similarity lookup (e.g. when `stats` shows `semantic_search_available=false`) |
| `link_limit` | int | `10` | Max backlinks and outlinks to include each |

**Returns:** Object with `path`, `title`, `folder`, `frontmatter`, `modified_at`, `backlinks`, `outlinks`, `similar`, `folder_notes`, and `tags` fields. The `similar` list contains grouped result dicts — one entry per file with up to `chunks_per_file` best-matching sections (default 1 for `get_context` to keep dossiers compact).

!!! note "Grouped similar shape"
    Each `similar` entry contains `path`, `title`, `folder`, `score`, `search_type`, `frontmatter`, and `sections` — a list of `{heading, content, score}` dicts. `get_context` defaults to one section per file for compact dossiers; `search` and `get_similar` default to 2.

### `get_orphan_notes`

Find all notes with no inbound or outbound links — isolated documents that may need cross-referencing.

**Returns:** List of `NoteInfo` objects (`path`, `title`, `folder`, `frontmatter`, `modified_at`, `kind`), ordered by path. Returns ALL orphans with no limit — check `stats.orphan_count` before calling on large vaults.

### `get_most_linked`

Find the most-linked-to notes in the vault, ranked by backlink count.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | int | `10` | Maximum results to return |

**Returns:** List of `{"path": "...", "backlink_count": N}` entries.

### `get_connection_path`

Find the shortest path between two notes via BFS on the undirected link graph (max 10 hops).

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `source` | string | required | Relative path to the starting document |
| `target` | string | required | Relative path to the target document |
| `max_depth` | int | `10` | Maximum hops to search (clamped to [1, 10]) |

**Returns:** Object with `found` (bool), `path` (ordered list of note paths from source to target), and `hops` (number of edges, or `-1` if not found).

### `get_history`

List commits that touched a note (or the whole vault) within an optional time window, up to a maximum count. Only available for git-backed vaults.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | `null` | Relative vault path (e.g. `"notes/alpha.md"`). Omit for vault-wide history. Must end with `.md`. |
| `since` | string | `null` | ISO 8601 datetime string (`"2026-04-01T00:00:00"`) or git date expression (`"1 week ago"`). Passed as `--since` to `git log`. Inclusive at the boundary. |
| `until` | string | `null` | ISO 8601 datetime string or git date expression, passed as `--until` to `git log`. Combined with `since` to bound a window. Inclusive at the boundary. |
| `limit` | int | `20` | Maximum number of commits to return. Capped at 100. |

**Returns:** Object with `commits` (list of commit entries, newest-first) and `total` (count — always equals `len(commits)`; does NOT indicate how many commits exist beyond the `limit` cap). The envelope keeps the structured payload self-describing on the wire instead of relying on FastMCP's auto-wrapping `result` key. Each entry in `commits` contains:

| Field | Type | Description |
|-------|------|-------------|
| `sha` | string | Full 40-character commit SHA |
| `short_sha` | string | 7-character abbreviated SHA |
| `timestamp` | string | ISO 8601 author timestamp |
| `author` | string | Committer name and email |
| `message` | string | First line of the commit message |
| `paths_changed` | list[string] | Files touched by the commit. Populated for vault-wide queries (`path=null`); always empty for single-note queries, since the path is already determined by the query arguments — callers know which file the commit touched without needing it echoed back. |

**Raises:** `ToolError` if `path` is invalid.

### `get_diff`

Return the diff of a specific note between a reference point and `HEAD`. Only available for git-backed vaults.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | required | Relative vault path. Must end with `.md`. |
| `since_sha` | string | `null` | A commit SHA (full or abbreviated, at least 4 hex digits) to diff from. Mutually exclusive with `since_timestamp`. |
| `since_timestamp` | string | `null` | ISO 8601 datetime string, resolved via `git rev-list --before=<ts> -1 HEAD` to the most recent commit at or before that instant. Boundary is **inclusive**: a commit whose committer date equals `since_timestamp` IS the resolved ref. Mutually exclusive with `since_sha`. |
| `per_commit` | bool | `false` | When `false`, return a single unified diff. When `true`, return one diff per intervening commit, newest-first. |
| `limit` | int | `null` | Only meaningful when `per_commit=true`. Caps the number of commits returned to the `limit` most recent ones. Clamped to `[1, 100]`. `null` = unbounded (still bounded by the `since..HEAD` range). Silently ignored when `per_commit=false`. |

Exactly one of `since_sha` / `since_timestamp` must be supplied.

**Returns:**

- `per_commit=false`: object with `diff` (string) — unified diff from reference to HEAD. May include `[diff truncated: N bytes omitted]` if output exceeds 50 KB.
- `per_commit=true`: object with `commits` (list of per-commit entries, newest-first — each containing `sha`, `short_sha`, `timestamp`, `message`, and `diff`) and `total` (count — always equals `len(commits)`; does NOT indicate how many commits exist beyond the `limit` cap). The envelope keeps the structured payload self-describing on the wire instead of relying on FastMCP's auto-wrapping `result` key.

**Raises:** `ToolError` if parameters are invalid or the reference commit is not found.

### `note_section`

A daemon read, not meant for a conversation: the Agora daemon calls it at a resident's pulse to quote the opening of her own note, dated by git (Agora Plan 235 step 1). Every client lists it; the Agora daemon's persona allowlist does not, so no persona is served it. Use `read(path, section=...)` to read a section yourself.

It reads the file **on disk**, not the index (the index's section boundaries are the chunker's, and it can lag the file). The section is the ATX heading named exactly, else the one heading that opens with the words (AGO-849's rule, shared with `read`), running to the next heading of the same or a higher level; headings inside fenced code are not headings. The quote is whole paragraphs of the section's body within `quote_bytes` UTF-8 bytes; a first paragraph longer than that is cut at its last sentence end inside the bound, else its last word, and ends with `…` (inside the bound). No read cap applies.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | required | Relative vault path of the note. Must end with `.md`. |
| `heading` | string | required | The section's heading, or its opening words. |
| `quote_bytes` | int | required | The most UTF-8 bytes the quote may take (16 to 65536). The server holds no number of its own. |
| `author` | string | required | A persona id (`ki`, or a seat spelling `ki:partner`), mapped to its git email through `MARKDOWN_VAULT_MCP_GIT_AUTHOR_MAPPING`, as the write attribution maps it. |
| `program_path` | string | required | Relative vault folder that `writes_since` counts under (`""` for the whole vault). Echoed back as `writes_since.path`. |

**Returns:** found: `heading` (as found), `quote`, `more_bytes` (the section's bytes after the quote, trimmed), `written` (`{at, author, sha}`: the newest commit by author time among the quoted lines, from `git blame --porcelain -L`; `at` is ISO 8601 UTC; `author` is the persona id the commit's email maps to, or `null`, never a git name or email), `writes_since` (`{count, path}`: `git rev-list --count <written.sha>..HEAD --author=<email> -- <program_path>`; `null` when the author has no mapped email), and `git` (`"ok"`, or `"no_git"` with `written` and `writes_since` null and the quote still returned, when the history cannot be read: no repository, a **shallow clone** (it would date old lines to the graft commit), a quoted line not yet committed, an empty section, or a git read past its 1 s bound). Missed: `{"error": "no_section"}`, `{"error": "ambiguous", "headings": [...]}` (several headings open with the words; never a guess), or `{"error": "unreadable"}` (no such file, a path outside the vault, not UTF-8).

**Raises:** `ToolError` if `quote_bytes` is outside 16 to 65536.

### `notes_naming`

A daemon read, not meant for a conversation: the Agora daemon calls it while a resident opens a source, to show her which of her own notes already name it (Agora Plan 502 step 2). Every client lists it; the Agora daemon's persona allowlist does not, so no persona is served it. Use `search` to look for notes yourself.

It reads the committed Markdown files under `docs/`, but not the shelf (`docs/reference/`), as they stand or as they stood at `as_of`, and their git history; never the index. A note names the source by a number (arXiv without its version, DOI, Gutenberg), an address, a title of four words or more, or for a shelf file its path, its own name or its folder's. A passage is a paragraph, a table row, or a list item with the items nested in it; the note's header (its frontmatter and the headings before the first paragraph) and a later heading count too.

**Whose a passage is, and since when,** is decided for each passage and not for the file: the commits are halved to where its present text first stood, then followed back through its former versions (at least half of the same words, the source's own names left out; or a shorter stub by the same author). That first commit's author wrote it. Only the asked author's passages are counted, dated or quoted, and always as they stand, whoever changed them since. A renamed file is followed, unless it came from outside `docs/`. A history that a merge of two sides cut short is not dated further back: the note then counts as one that could not be dated.

**A book in chapters:** a folder on the shelf with several texts, all of them numbered (`chapter-06-…`, `05-harey.md`, `appendix-a-…`) but for a preface, introduction, summary, conclusion or epilogue. When none of the author's notes names the opened chapter, the answer is about those that name the book, by its folder or its title, and `of` says so. The folder's path names it at any length; its bare name and the title, from four words up.

**Load:** one lookup runs at a time and a second waits within its own 2.5 s; when that is up, its git processes are ended.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `author` | string | required | A persona id (`ki`, or a seat spelling `ki:partner`), mapped to its git email as the write attribution maps it. |
| `quote_chars` | int | required | The most characters a quoted passage may take (100 to 4000). |
| `open_path` | string | `null` | The shelf file being opened. Its names are worked out here, whether or not the file exists, and the next three are ignored. |
| `numbers` | list | `null` | A web page's numbers: `{kind: "arxiv" \| "doi" \| "gutenberg", value}`. |
| `addresses` | list | `null` | Its addresses, without the scheme, `www.` and a last slash. |
| `titles` | list | `null` | Its titles, as they may stand in a note. |
| `as_of` | string | `null` | An instant, as `2026-12-28T10:00:00Z`: the notes are read, dated and counted as they stood then. The daemon gives the moment the turn began. |

**Returns:** `of` (`"source"`, or `"book"`), `count` (notes with a passage of the author's), `partial` (some could not be dated: the 2.5 s were up, or their history is cut short), `matched` (what they were found by), `oldest` and `latest` (by the day of first naming; `latest` is `null` when there is one note), and `git` (`"ok"`, or `"no_git"` with nothing found: no repository, or a shallow clone). Each note: `path`, `place` (`"passage"`, `"header"`, `"heading"`), `text` (cut to `quote_chars` with the name inside the cut; the note's title for a header), `chars` (the whole length), `places` (how many of the author's passages in the note name it; the one the author changed last is quoted), `named_on` (when the note first named it), `changed_on` (when the passage's section last changed, by anyone, if on a later day), `others` (who else has words in the passage, each once a way, by day: `author`, a persona id or `null`; `claude`, whether the commit names Claude as an author; `what`, `"changed"` for a change to the passage or `"wrote"` for words the author took into it; `at`, the newest day of that). Times are ISO 8601 UTC.

**Raises:** `ToolError` if `quote_chars` is out of range, a number is not one of its kind, `as_of` is no such instant, there are more than 20 names of a kind, one is over 2,000 characters or has a control character, or no email is mapped to the author.

---

## MCP Apps

These tools power the browser-based vault explorer views. See the [MCP Apps guide](../guides/mcp-apps.md) for details.

### `browse_vault`

Open the vault explorer SPA. Optionally focus on a specific note and view.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | string | `null` | Note path to focus on |
| `view` | string | `null` | View to open: `context`, `graph`, `browse`, or `note` |

**Returns:** For Apps-capable clients, opens the interactive SPA. For other clients, returns a text summary.

### `show_context`

Open the Context Card view for a specific note, showing backlinks, outlinks, similar notes, tags, and folder peers.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `path` | string | Relative path to the document |

**Returns:** For Apps-capable clients, opens the Context Card. For other clients, returns the context dossier as text.
<!-- DOMAIN-TOOLS-LIST-END -->
