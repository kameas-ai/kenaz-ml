"""The real local lifespan: the poller and the scheduler share one SqliteStore.

Regression: ``SqliteStore`` cached one connection, opened on the event-loop
thread by ``ensure_tables``, and the poller and the training scheduler then
used it from executor threads. sqlite3 refuses that, so in local mode the
poller never advanced ``ml_cursor`` (no predictions were ever written) and
first-run training failed at every check. Unit tests call the store and the
scheduler on one thread and could not see it; this one starts the app.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kenaz_ml import config
from kenaz_ml import poller as poller_mod
from kenaz_ml.datastore.sqlite import SqliteStore

SIGILD_DDL = """
CREATE TABLE tasks (
    id TEXT PRIMARY KEY, repo_root TEXT, branch TEXT, phase TEXT, files TEXT,
    started_at INTEGER, last_active INTEGER, completed_at INTEGER,
    commit_count INTEGER, test_runs INTEGER, test_fails INTEGER
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, source TEXT, payload TEXT, ts INTEGER
);
CREATE TABLE ml_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, result TEXT NOT NULL,
    confidence REAL NOT NULL, created_at INTEGER NOT NULL, expires_at INTEGER
);
CREATE TABLE ml_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, endpoint TEXT NOT NULL,
    routing TEXT NOT NULL, latency_ms INTEGER NOT NULL, ts INTEGER NOT NULL
);
"""

EVENTS = 30


@pytest.fixture
def sigild_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv(config.ACTIVITY_DB_ENV, raising=False)
    base = tmp_path / "base-models"
    base.mkdir()
    monkeypatch.setattr(config, "base_models_dir", lambda: base)
    monkeypatch.setattr(poller_mod, "PREDICT_MIN_INTERVAL_SEC", 0)
    from kenaz_ml import app as app_mod

    monkeypatch.setattr(app_mod, "FIRST_TRAINING_CHECK_DELAY_SEC", 0)
    path = config.db_path()
    path.parent.mkdir(parents=True)
    now = int(time.time() * 1000)
    conn = sqlite3.connect(path)
    conn.executescript(SIGILD_DDL)
    conn.executemany(
        "INSERT INTO events(kind, source, payload, ts) VALUES ('file', 'x', '{}', ?)",
        [(now - 1000 + i,) for i in range(EVENTS)],
    )
    conn.execute(
        "INSERT INTO tasks VALUES ('t1', '/r', 'main', 'editing', '{}', ?, ?, NULL, 0, 0, 0)", (now - 60000, now)
    )
    conn.commit()
    conn.close()
    return path


def _wait_for(check, timeout: float = 20.0) -> bool:  # noqa: ANN001
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.2)
    return False


def test_the_poller_writes_predictions_and_first_run_training_succeeds(sigild_db: Path) -> None:
    from kenaz_ml.app import create_app

    def cursor() -> int:
        conn = sqlite3.connect(sigild_db)
        try:
            row = conn.execute("SELECT last_event_id FROM ml_cursor").fetchone()
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()
        return int(row[0]) if row else 0

    with TestClient(create_app()) as client:
        assert _wait_for(lambda: cursor() == EVENTS), "the poller never advanced ml_cursor"

        def trained() -> bool:
            return client.get("/introspect").json()["training"]["last_result"] not in (None, "failed")

        assert _wait_for(trained), client.get("/introspect").json()["training"]
        assert client.get("/introspect").json()["training"]["last_result"] == "ok"

    conn = sqlite3.connect(sigild_db)
    try:
        models = {m for (m,) in conn.execute("SELECT DISTINCT model FROM ml_predictions")}
    finally:
        conn.close()
    assert {"stuck", "duration", "quality"} <= models


def test_each_thread_gets_its_own_connection_and_close_never_touches_another_threads(tmp_path: Path) -> None:
    """Regression: close() on the event-loop thread closed the poller's connection mid-query (a segfault)."""
    import threading

    path = tmp_path / "s.db"
    sqlite3.connect(path).executescript(SIGILD_DDL)
    store = SqliteStore(path)
    store.ensure_tables()
    errors: list[BaseException] = []
    opened = threading.Event()
    closed = threading.Event()

    def worker() -> None:
        try:
            store.update_cursor(7)
            store.commit()
            opened.set()
            assert closed.wait(5)
            # The store was closed from another thread: this thread's old
            # connection is retired here, on its own thread, and a fresh one opens.
            assert store.get_cursor() == 7
            store.close()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=worker)
    t.start()
    assert opened.wait(5)
    store.close()  # must not touch the worker's connection
    closed.set()
    t.join(5)
    assert not errors, errors
    assert store.get_cursor() == 7, "a closed store reopens lazily"
    store.close()


def test_first_run_training_succeeds_before_the_daemon_creates_tasks(tmp_path: Path) -> None:
    """A fresh machine: no ``tasks`` table yet. Training falls back to synthetic data."""
    from kenaz_ml.modelstore import LocalModelStore
    from kenaz_ml.training.trainer import Trainer

    path = tmp_path / "s.db"
    sqlite3.connect(path).executescript(
        SIGILD_DDL.split("CREATE TABLE events")[0].replace("CREATE TABLE tasks", "CREATE TABLE unused")
    )
    store = SqliteStore(path)
    try:
        assert store.get_completed_task_ids() == []
        assert store.get_completed_tasks_with_timestamps() == []
        result = Trainer(store, model_store=LocalModelStore(base_dir=tmp_path / "m")).train_all()
    finally:
        store.close()
    assert {"stuck", "duration"} <= set(result["synthetic"])


def test_a_failed_write_on_another_thread_never_leaves_the_write_lock_held(tmp_path: Path) -> None:
    """Regression: a one-shot writer's failed INSERT left BEGIN IMMEDIATE open on its thread."""
    import threading

    path = tmp_path / "s.db"
    setup = sqlite3.connect(path)
    setup.executescript(SIGILD_DDL)
    setup.execute("CREATE TRIGGER refuse BEFORE INSERT ON ml_events BEGIN SELECT RAISE(ABORT, 'refused'); END")
    setup.commit()
    setup.close()
    store = SqliteStore(path)
    store.ensure_tables()
    raised: list[BaseException] = []

    def audit() -> None:
        try:
            store.insert_ml_event("k", "e", "local", 1)
            store.commit()
        except BaseException as e:  # noqa: BLE001
            raised.append(e)

    t = threading.Thread(target=audit)
    t.start()
    t.join(5)
    assert raised, "the trigger refused the insert"

    other = sqlite3.connect(path, timeout=0.5)
    try:
        other.execute("BEGIN IMMEDIATE")  # the daemon writing from another process
        other.rollback()
    finally:
        other.close()
    store.close()
