"""DataStore protocol — the central abstraction for all data access in kenaz-ml.

All modules (poller, routes, trainer, scheduler) depend on this protocol
instead of importing sqlite3 or psycopg2 directly.

Implementations:
    SqliteStore  (local mode)  — src/kenaz_ml/datastore/sqlite.py
    PostgresStore (cloud mode) — src/kenaz_ml/datastore/postgres.py
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DataStore(Protocol):
    """Protocol for all data access operations in kenaz-ml.

    Implementations: SqliteStore (local), PostgresStore (cloud).
    Python only writes to ml_predictions, ml_events, ml_cursor, ml_signals.
    Python only reads from events, tasks, patterns, suggestions.
    """

    def ensure_tables(self) -> None:
        """Create Python-owned tables if they don't exist (ml_cursor)."""
        ...

    def get_cursor(self) -> int:
        """Return the last processed event ID from ml_cursor. Returns 0 if no cursor."""
        ...

    def update_cursor(self, event_id: int) -> None:
        """Update ml_cursor.last_event_id to the given event_id."""
        ...

    def get_events_since(
        self, since_id: int, limit: int = 100, *, exclude_kinds: Collection[str] = ()
    ) -> list[dict[str, Any]]:
        """Return events with id > since_id, ordered by id ASC, up to limit.

        Each dict has keys: id, kind, source, payload (raw string), ts.
        Rows whose kind is in ``exclude_kinds`` are filtered in the query and
        never leave the database.
        """
        ...

    def get_active_task(self) -> str | None:
        """Return the active task's ID, or None.

        Active: ``completed_at IS NULL`` and ``last_active`` within the
        configured window (``KENAZ_ACTIVE_TASK_WINDOW_MIN``, default 30
        minutes) of now; the most recent ``last_active`` wins. ``phase`` is a
        feature only and does not gate this.
        """
        ...

    def get_task_by_id(self, task_id: str) -> dict[str, Any] | None:
        """Return a full task row as a dict, or None if not found."""
        ...

    def get_events_for_task(self, task_id: str, since: int | None = None) -> list[dict[str, Any]]:
        """Return the task's events within its time window [started_at..completed_at/last_active].

        If since is provided, use it as the lower bound instead of started_at.
        JSON payloads are parsed into dicts. An event whose payload names a
        task (``payload["task"]``) belongs only to that task; an event without
        one (the legacy daemon shape) belongs to every task whose window contains it.
        See :func:`kenaz_ml.datastore.protocol.event_belongs_to_task`.
        """
        ...

    # --- Hosted-advice readers (stream-scoped in the cloud) ---

    def get_feature_snapshots(
        self,
        *,
        kind: str | None = None,
        task: str | None = None,
        since_ms: int | None = None,
        latest_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Return ``advice.features`` snapshots ordered by ``(ts, event_id)``.

        Each is ``{event_id, ts, task, kind, feature_contract_version,
        features, features_hash}``. ``kind``/``task`` filter, ``since_ms`` is
        an inclusive lower bound on the event ``ts``, and ``latest_only`` keeps
        the newest snapshot per ``(task, kind)``. ``[]`` when there are none.
        """
        ...

    def get_label_events(self, *, kind: str | None = None, since_ms: int | None = None) -> list[dict[str, Any]]:
        """Return ``advice.label`` rows as LabelRow dicts (minus ``model``, plus ``task``).

        One row per ``(kind, features_hash, ts)`` where ``ts`` is the label's
        creation time; the highest ``revision`` wins.
        """
        ...

    def get_sizing_events(self, *, task: str | None = None, since_ms: int | None = None) -> list[dict[str, Any]]:
        """Return ``agent.turn_profile`` and ``model.switch`` events, ``{event_id, kind, ts, task, payload}``."""
        ...

    def get_session_info(self, task_id: str) -> dict[str, Any] | None:
        """Return started_at, phase, test_fails for a task. None if not found."""
        ...

    def get_quality_task_stats(self) -> dict[str, Any] | None:
        """Return test_runs, test_fails, commit_count from the most recently completed task.

        Returns None if no completed tasks.
        """
        ...

    def get_completed_task_ids(self) -> list[str]:
        """Return IDs of all completed tasks (for training)."""
        ...

    def get_completed_tasks_with_timestamps(self) -> list[dict[str, Any]]:
        """Return id, started_at, completed_at for completed tasks with both timestamps set."""
        ...

    def count_completed_tasks(self) -> int:
        """Return the count of completed tasks."""
        ...

    def count_completed_tasks_before(self, ts_ms: int) -> int:
        """Return the count of tasks completed at or before ``ts_ms`` (unix ms).

        Counts the same rows as :meth:`count_completed_tasks`, so the training
        scheduler can rebuild its new-task baseline from a past retrain's time.
        """
        ...

    def last_ml_event_ts(self, kind: str, endpoint: str) -> int | None:
        """Return the newest ``ml_events.ts`` (unix ms) with this kind and endpoint, or None."""
        ...

    def count_predictions_since(self, since_ms: int) -> dict[str, int]:
        """Return ``ml_predictions`` row counts per model with ``created_at >= since_ms``.

        Counts every row in the window, expired or not: this is activity, not
        the set of predictions still being served.
        """
        ...

    def get_status_data(self) -> dict[str, Any]:
        """Return cursor info and latest non-expired predictions for the /status endpoint."""
        ...

    def insert_prediction(self, model: str, result: dict, confidence: float, ttl_sec: int | None) -> None:
        """Insert a row into ml_predictions."""
        ...

    def insert_ml_event(self, kind: str, endpoint: str, routing: str, latency_ms: int) -> None:
        """Insert a row into ml_events."""
        ...

    def insert_signal(
        self,
        signal_type: str,
        confidence: float,
        evidence: dict,
        suggested_action: str | None = None,
        ttl_sec: int | None = None,
    ) -> int:
        """Insert a signal into ml_signals. Returns the signal ID.

        Args:
            signal_type: Model-generated type (e.g., "velocity_deviation").
            confidence: Model's confidence score (0.0 to 1.0).
            evidence: Structured JSON evidence for LLM rendering.
            suggested_action: Optional generic action hint (e.g., "test", "commit").
            ttl_sec: Optional time-to-live in seconds. None = no expiry.

        Returns:
            The auto-generated integer ID of the inserted signal.
        """
        ...

    def get_signal_feedback(self, since_ms: int) -> list[dict]:
        """Read feedback linkages from suggestions table for training.

        Returns rows where a suggestion was linked to an ml_signal
        (via signal_id column) and has a status of accepted/dismissed/ignored.

        Args:
            since_ms: Only return feedback newer than this Unix ms timestamp.

        Returns:
            List of dicts with keys: signal_id, signal_type, status, created_at.
        """
        ...

    def commit(self) -> None:
        """Commit the current transaction (for backends that batch writes)."""
        ...

    def close(self) -> None:
        """Close the underlying database connection."""
        ...

    # --- Cloud training methods ---

    def get_last_training_ts(self, tenant_id: str) -> float | None:
        """Return the last training timestamp (epoch ms) for a tenant, or None if never trained."""
        ...

    def get_completed_tasks_for_tenant(self, tenant_id: str) -> list[dict]:
        """Return completed tasks for a specific tenant (cloud multi-tenant queries)."""
        ...

    def get_events_for_task_id(self, task_id: str) -> list[dict]:
        """Return events associated with a specific task ID."""
        ...

    def get_all_tenant_ids(self) -> list[str]:
        """Return all known tenant IDs."""
        ...

    def get_opted_in_tenant_ids(self) -> list[str]:
        """Return tenant IDs opted in to aggregate data pooling."""
        ...

    def record_training_run(self, tenant_id: str, status: str, duration_ms: int) -> None:
        """Record a training run audit entry for a tenant."""
        ...


def create_store(mode: str | None = None) -> DataStore:
    """Create the appropriate DataStore based on operating mode.

    Args:
        mode: "local" or "cloud". Defaults to reading from config/environment.

    Returns:
        A DataStore implementation (SqliteStore or PostgresStore).
    """
    from kenaz_ml import config
    from kenaz_ml.datastore.sqlite import SqliteStore

    resolved_mode = mode or config.operating_mode()
    if resolved_mode == "cloud":
        # An activity DB is the local deployment's alone (raises LocalityError).
        config.check_activity_db_locality(serving_mode="cloud")

    if resolved_mode == "cloud":
        from kenaz_ml.datastore.postgres import PostgresStore

        url = config.postgres_url()
        if not url:
            raise ValueError("KENAZ_POSTGRES_URL environment variable is required in cloud mode")
        tenant = config.tenant_id()
        return PostgresStore(connection_url=url, tenant=tenant)

    # The harness's activity store when one is configured, else sigild's data.db.
    return SqliteStore(config.local_db_path())


def event_belongs_to_task(row: dict[str, Any], task_id: str) -> bool:
    """Whether an event row inside a task's time window belongs to that task.

    Producers that know the task (the harness, the plugin) stamp
    ``payload["task"]`` with the task's row id; those events belong only to
    that task, so concurrent sessions of one member never share features.
    Rows without it (the legacy daemon shape, unparseable payloads) fall back to the
    time window. Both stores apply this after parsing the payload, so the two
    deployments stay identical.
    """
    payload = row.get("payload")
    if not isinstance(payload, dict):
        return True
    owner = payload.get("task")
    if not isinstance(owner, str) or not owner:
        return True
    return owner == task_id
