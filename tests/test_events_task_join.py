"""Events belong to the task their payload names, not to every overlapping task.

One member can run several sessions at once (harness tasks ``agent-…``, Claude
Code tasks ``cc-…``). Their events overlap in time, so a time-window join alone
would give each task the other sessions' events as features (kenaz-ml #50).
Rows without ``payload["task"]`` (the legacy daemon shape) keep the time-window rule.
Both stores apply the same rule.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from kenaz_ml.datastore.postgres import PostgresStore
from kenaz_ml.datastore.protocol import event_belongs_to_task
from kenaz_ml.datastore.sqlite import SqliteStore

T0 = 1_800_000_000_000
WINDOW = (T0, T0 + 600_000)

# Two concurrent sessions and one legacy (task-less) event, all inside both windows.
EVENTS: list[tuple[str, str, dict[str, Any] | str, int]] = [
    ("file", "claude-code", {"task": "cc-aaa", "path": "h1", "file": "h2"}, T0 + 1_000),
    ("terminal", "claude-code", {"task": "cc-bbb", "cmd": "h3", "exit_code": 1}, T0 + 2_000),
    ("agent.tool", "harness", {"task": "agent-ccc", "tool": "mcp", "outcome": "ok", "dur_ms": 5}, T0 + 3_000),
    ("edit", "editor", {"file": "main.py"}, T0 + 4_000),
    ("edit", "editor", "not json", T0 + 5_000),
    ("commit", "claude-code", {"task": "cc-aaa"}, T0 + 6_000),
]


@pytest.mark.parametrize(
    ("payload", "task_id", "expected"),
    [
        ({"task": "cc-aaa"}, "cc-aaa", True),
        ({"task": "cc-bbb"}, "cc-aaa", False),
        ({"file": "main.py"}, "cc-aaa", True),
        ({"task": ""}, "cc-aaa", True),
        ({"task": None}, "cc-aaa", True),
        ({"task": 7}, "cc-aaa", True),
        ("not json", "cc-aaa", True),
        (None, "cc-aaa", True),
    ],
)
def test_event_belongs_to_task(payload: Any, task_id: str, expected: bool) -> None:
    assert event_belongs_to_task({"payload": payload}, task_id) is expected


@pytest.fixture
def sqlite_store(tmp_path: Path) -> SqliteStore:
    db = tmp_path / "data.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE tasks (id TEXT PRIMARY KEY, repo_root TEXT, branch TEXT, phase TEXT,
            files TEXT, started_at INTEGER, last_active INTEGER, completed_at INTEGER,
            commit_count INTEGER, test_runs INTEGER, test_fails INTEGER);
        CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, source TEXT,
            payload TEXT, ts INTEGER);
        """
    )
    for tid in ("cc-aaa", "cc-bbb"):
        conn.execute(
            "INSERT INTO tasks VALUES (?, 'r', 'b', 'coding', '{}', ?, ?, ?, 0, 0, 0)",
            (tid, WINDOW[0], WINDOW[1], WINDOW[1]),
        )
    for kind, source, payload, ts in EVENTS:
        body = payload if isinstance(payload, str) else json.dumps(payload)
        conn.execute("INSERT INTO events (kind, source, payload, ts) VALUES (?, ?, ?, ?)", (kind, source, body, ts))
    conn.commit()
    conn.close()
    store = SqliteStore(db)
    yield store
    store.close()


def _kinds(rows: list[dict[str, Any]]) -> list[str]:
    return [r["kind"] for r in rows]


def test_sqlite_concurrent_sessions_do_not_share_events(sqlite_store: SqliteStore) -> None:
    assert _kinds(sqlite_store.get_events_for_task("cc-aaa")) == ["file", "edit", "edit", "commit"]
    assert _kinds(sqlite_store.get_events_for_task("cc-bbb")) == ["terminal", "edit", "edit"]


def test_sqlite_since_still_bounds_the_window(sqlite_store: SqliteStore) -> None:
    assert _kinds(sqlite_store.get_events_for_task("cc-aaa", since=T0 + 1_500)) == ["edit", "edit", "commit"]


class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows
        self.description = [("id",), ("kind",), ("source",), ("payload",), ("ts",)]

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        lo, hi = params[0], params[1]
        self._out = [r for r in self._rows if lo <= r[4] <= hi]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._out


class _Conn:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def cursor(self) -> _Cursor:
        return _Cursor(self._rows)


def test_postgres_applies_the_same_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # Postgres hands jsonb back as dicts; a text payload arrives as a string.
    rows = [
        (i, kind, source, payload if isinstance(payload, str) else dict(payload), ts)
        for i, (kind, source, payload, ts) in enumerate(EVENTS, start=1)
    ]
    store = PostgresStore.__new__(PostgresStore)
    store._sc, store._sp = "", ()
    monkeypatch.setattr(store, "_get_conn", lambda: _Conn(rows), raising=False)
    monkeypatch.setattr(
        store,
        "get_task_by_id",
        lambda tid: {"id": tid, "started_at": WINDOW[0], "completed_at": WINDOW[1]},
        raising=False,
    )
    assert _kinds(store.get_events_for_task("cc-aaa")) == ["file", "edit", "edit", "commit"]
    assert _kinds(store.get_events_for_task("cc-bbb")) == ["terminal", "edit", "edit"]
