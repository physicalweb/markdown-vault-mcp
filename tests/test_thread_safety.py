"""Reads sent together all get their own, whole answer (AGO-1313).

Every tool call runs in its own worker thread.  When all of them shared one
SQLite connection, two reads at once could fail with "bad parameter or other
API misuse", be told a note that exists was not found, or come back short with
no error at all.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

from markdown_vault_mcp.collection import Collection
from markdown_vault_mcp.fts_index import (
    FTSIndex,
    _OneAtATime,
    _PerThreadConnections,
)
from markdown_vault_mcp.types import Chunk, ParsedNote

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

NOTES = 40
WAIT_S = 20


def _note(path: str, text: str = "kestrel", chunks: int = 1) -> ParsedNote:
    return ParsedNote(
        path=path,
        frontmatter={},
        title=path,
        chunks=[
            Chunk(heading=f"H{i}", heading_level=1, content=text, start_line=i)
            for i in range(chunks)
        ],
        content_hash="x",
        modified_at=0.0,
    )


def _in_thread(fn: Callable[[], object]) -> object:
    """Run *fn* in a thread of its own, which has ended when this returns."""
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(fn).result(timeout=WAIT_S)


@pytest.fixture(params=["file", "memory"])
def index_path(request: pytest.FixtureRequest, tmp_path: Path) -> Path | None:
    return tmp_path / "index.db" if request.param == "file" else None


@pytest.fixture
def index(index_path: Path | None) -> Iterator[FTSIndex]:
    idx = FTSIndex(index_path or ":memory:")
    yield idx
    idx.close()


@pytest.fixture
def vault(tmp_path: Path, index_path: Path | None) -> Iterator[Collection]:
    """Forty notes in a ring: each links to the next, so each has one backlink."""
    source = tmp_path / "vault"
    source.mkdir()
    for i in range(NOTES):
        (source / f"n{i}.md").write_text(
            f"# N{i}\n\nkestrel [next](n{(i + 1) % NOTES}.md)\n"
        )
    col = Collection(source_dir=source, index_path=index_path, read_only=False)
    col.build_index()
    yield col
    col.close()


@pytest.mark.parametrize("writing", [False, True], ids=["reads", "reads-and-writes"])
def test_reads_sent_together_all_answer_rightly(
    vault: Collection, writing: bool
) -> None:
    wrong: Counter[str] = Counter()
    done = threading.Event()

    def read(start: int) -> None:
        for n in range(start, start + 100):
            i = n * 7 % NOTES
            path, before = f"n{i}.md", f"n{(i - 1) % NOTES}.md"
            asks: dict[str, Callable[[], bool]] = {
                "backlinks": lambda p=path, b=before: (
                    [x.source_path for x in vault.get_backlinks(p)] == [b]
                ),
                "outlinks": lambda p=path: len(vault.get_outlinks(p)) == 1,
                "context": lambda p=path: vault.get_context(p).path == p,
                "search": lambda: len(vault.search("kestrel", limit=5)) == 5,
            }
            for name, ask in asks.items():
                try:
                    if not ask():
                        wrong[f"{name}: a wrong answer"] += 1
                except Exception as exc:
                    wrong[f"{name}: {type(exc).__name__}: {str(exc)[:60]}"] += 1

    def write() -> None:
        # A new note each time, outside the ring the reads ask about.
        n = 0
        while not done.wait(0.002):
            n += 1
            vault.write(f"new{n}.md", f"# New {n}\n\nmerlin\n")

    with ThreadPoolExecutor(5) as pool:
        writer = pool.submit(write) if writing else None
        try:
            for reader in [pool.submit(read, k * 11) for k in range(4)]:
                reader.result()
        finally:
            done.set()
        if writer is not None:
            writer.result()

    assert wrong == {}


def test_a_read_never_sees_a_half_made_write(index: FTSIndex) -> None:
    """A write in one thread is all there for a read in another, or not at all.

    On a file the read answers from the last commit without waiting; in memory
    it waits for the write to end.
    """
    index.upsert_note(_note("old.md"))
    half_way, go_on = threading.Event(), threading.Event()

    def notes() -> Iterator[ParsedNote]:
        yield _note("a.md")
        half_way.set()
        assert go_on.wait(WAIT_S)
        yield _note("b.md")

    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(index.build_from_notes, notes())
        assert half_way.wait(WAIT_S)
        reader = pool.submit(index.list_notes)
        if index._db_path != ":memory:":
            assert [r["path"] for r in reader.result(timeout=WAIT_S)] == ["old.md"]
        else:
            with pytest.raises(TimeoutError):
                reader.result(timeout=0.2)
        go_on.set()
        writer.result(timeout=WAIT_S)
        if index._db_path == ":memory:":
            assert len(reader.result(timeout=WAIT_S)) == 3

    assert len(index.list_notes()) == 3


def test_a_write_is_seen_at_once_by_every_thread(index: FTSIndex) -> None:
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(index.list_notes).result(timeout=WAIT_S) == []
        index.upsert_note(_note("a.md"))
        assert len(pool.submit(index.list_notes).result(timeout=WAIT_S)) == 1
        pool.submit(index.delete_by_path, "a.md").result(timeout=WAIT_S)
    assert index.list_notes() == []


def test_a_failed_write_leaves_nothing_behind(index: FTSIndex) -> None:
    def notes() -> Iterator[ParsedNote]:
        yield _note("a.md")
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        index.build_from_notes(notes())
    assert _in_thread(index.list_notes) == []
    _in_thread(lambda: index.upsert_note(_note("b.md")))
    assert len(index.list_notes()) == 1


def test_replacing_a_note_from_another_thread_drops_its_old_sections(
    index: FTSIndex,
) -> None:
    """Cascading deletes are a per-connection setting: every thread needs it."""
    index.upsert_note(_note("a.md", chunks=5))
    _in_thread(lambda: index.upsert_note(_note("a.md", chunks=2)))
    assert index.count_chunks() == 2


def test_connections_of_ended_threads_are_closed(tmp_path: Path) -> None:
    index = FTSIndex(tmp_path / "index.db")
    index.upsert_note(_note("a.md"))
    seen = [_in_thread(lambda: index._conn) for _ in range(30)]
    still_open = 0
    for conn in seen:
        assert isinstance(conn, _OneAtATime)
        try:
            conn.execute("SELECT 1")
            still_open += 1
        except sqlite3.ProgrammingError:
            pass
    # The last thread's is closed when the next thread opens one.
    assert still_open <= 1
    assert len(index.list_notes()) == 1
    index.close()


def test_a_thread_ending_during_the_clean_up_keeps_its_place(tmp_path: Path) -> None:
    """Its connection is closed later, never lost while still open."""

    class Ending(threading.Thread):
        asked = 0

        def is_alive(self) -> bool:
            self.asked += 1
            return self.asked == 1

    index = FTSIndex(tmp_path / "index.db")
    connections = index._connections
    assert isinstance(connections, _PerThreadConnections)
    conn = sqlite3.connect(tmp_path / "index.db", check_same_thread=False)
    connections._open.append((Ending(), _OneAtATime(conn)))
    _in_thread(index.list_notes)
    index.close()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_the_index_outlives_the_thread_that_made_it(index_path: Path | None) -> None:
    index = _in_thread(lambda: FTSIndex(index_path or ":memory:"))
    assert isinstance(index, FTSIndex)
    index.upsert_note(_note("a.md"))
    assert len(_in_thread(index.list_notes)) == 1  # type: ignore[arg-type]
    index.close()


def test_a_closed_index_refuses_every_thread(index: FTSIndex) -> None:
    index.upsert_note(_note("a.md"))
    with ThreadPoolExecutor(1) as pool:
        pool.submit(index.list_notes).result(timeout=WAIT_S)
        _in_thread(index.close)
        with pytest.raises(sqlite3.ProgrammingError):
            pool.submit(index.list_notes).result(timeout=WAIT_S)
    with pytest.raises(sqlite3.ProgrammingError):
        index.list_notes()
    with pytest.raises(sqlite3.ProgrammingError):
        _in_thread(index.list_notes)
    index.close()  # a second close does nothing


def test_searches_take_turns_and_other_reads_do_not_wait(tmp_path: Path) -> None:
    index = FTSIndex(tmp_path / "index.db")
    index.upsert_note(_note("a.md"))
    running, most, lock = 0, 0, threading.Lock()
    searching, go_on = threading.Event(), threading.Event()

    def slow_open(conn: sqlite3.Connection) -> None:
        def wait() -> int:
            nonlocal running, most
            with lock:
                running += 1
                most = max(most, running)
            searching.set()
            go_on.wait(WAIT_S)
            with lock:
                running -= 1
            return 1

        conn.create_function("wait", 0, wait)

    def search() -> int:
        slow_open(index._conn._conn)
        return len(index._search_rows("SELECT wait()", []))

    with ThreadPoolExecutor(5) as pool:
        searches = [pool.submit(search) for _ in range(4)]
        assert searching.wait(WAIT_S)
        assert len(pool.submit(index.list_notes).result(timeout=WAIT_S)) == 1
        go_on.set()
        assert [s.result(timeout=WAIT_S) for s in searches] == [1] * 4
    assert most == 1
    index.close()


def test_a_search_that_fails_gives_up_its_turn(index: FTSIndex) -> None:
    index.upsert_note(_note("a.md"))
    with pytest.raises(sqlite3.OperationalError):
        index._search_rows("SELECT nothing FROM nowhere", [])
    assert len(_in_thread(lambda: index.search("kestrel"))) == 1  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("held", "call"),
    [
        ("execute", lambda index: index.search("kestrel")),
        ("execute", lambda index: index.list_notes()),
        ("cursor", lambda index: index.upsert_note(_note("b.md"))),
        ("cursor", lambda index: index.delete_by_path("a.md")),
        ("executemany", lambda index: index.resolve_vault_wikilinks() == 0),
    ],
    ids=["search", "read", "write", "delete", "links"],
)
def test_close_waits_for_the_call_that_is_running(
    index_path: Path | None,
    monkeypatch: pytest.MonkeyPatch,
    held: str,
    call: Callable[[FTSIndex], object],
) -> None:
    """Closing a connection under a running call can crash the process (AGO-1318).

    The call is held just before it enters SQLite, so a close that does not
    wait fails it with "closed database" here, and not with a crash.
    """
    armed, running, closing = (threading.Event() for _ in range(3))

    def hold(method: str) -> None:
        if method == held and armed.is_set():
            armed.clear()
            running.set()
            closing.wait(WAIT_S)
            time.sleep(0.2)  # time for a close that does not wait to get in

    class Held(sqlite3.Connection):
        def execute(self, *args: Any) -> sqlite3.Cursor:
            hold("execute")
            return super().execute(*args)

        def executemany(self, *args: Any) -> sqlite3.Cursor:
            hold("executemany")
            return super().executemany(*args)

        def cursor(self, *args: Any) -> Any:
            hold("cursor")
            return super().cursor(*args)

    connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **kw: connect(*a, factory=Held, **kw)
    )
    index = FTSIndex(index_path or ":memory:")
    index.upsert_note(_note("a.md"))

    def close() -> None:
        closing.set()
        index.close()

    with ThreadPoolExecutor(2) as pool:
        # The thread has its connection before the call that is held.
        pool.submit(index.list_notes).result(timeout=WAIT_S)
        armed.set()
        running_call = pool.submit(call, index)
        assert running.wait(WAIT_S)
        pool.submit(close).result(timeout=WAIT_S)
        assert running_call.result(timeout=WAIT_S)
    with pytest.raises(sqlite3.ProgrammingError):
        index.list_notes()


def test_close_is_not_held_up_by_threads_that_keep_calling(index: FTSIndex) -> None:
    """Close waits for the running call only: a later one is refused at once."""
    index.upsert_note(_note("a.md"))
    conn = _in_thread(lambda: index._conn)
    assert isinstance(conn, _OneAtATime)
    with ThreadPoolExecutor(2) as pool:
        with conn:  # a call is running
            closing = pool.submit(index.close)
            while not index._closing:
                time.sleep(0.001)
            with pytest.raises(sqlite3.ProgrammingError, match="closed index"):
                index.list_notes()
            assert not closing.done()
        closing.result(timeout=WAIT_S)
