"""FastAPI application factory and model lifecycle."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kenaz_ml.signals.engine import SignalEngine

from fastapi import FastAPI

from kenaz_ml import __version__, config
from kenaz_ml.advice.dispatch import DispatchTable, build_table, evaluation_hook, retrain_hook
from kenaz_ml.advice.training import TICK_SEC as ADVICE_TICK_SEC
from kenaz_ml.advice.training import AdviceTrainingScheduler
from kenaz_ml.config import ServingMode, resolve_mode
from kenaz_ml.datastore import DataStore, create_store
from kenaz_ml.datastore.sqlite import SqliteStore
from kenaz_ml.lifecycle.leases import LeaseTable, is_managed
from kenaz_ml.models.activity import ActivityClassifier
from kenaz_ml.models.duration import DurationEstimator
from kenaz_ml.models.fleet_routes import register_fleet_routes
from kenaz_ml.models.quality import QualityEstimator
from kenaz_ml.models.stuck import StuckPredictor
from kenaz_ml.models.workflow import WorkflowStatePredictor
from kenaz_ml.modelstore import ModelStore, model_store_factory
from kenaz_ml.poller import EventPoller
from kenaz_ml.routes import register_routes
from kenaz_ml.tenant import TenantResolver
from kenaz_ml.training.scheduler import TrainingScheduler

logger = logging.getLogger("kenaz_ml")

#: The local models whose artifacts are registry-format (joblib + manifest) and
#: so are governed by ``refresh_all()``. ``quality`` persists JSON weights and
#: stays on its legacy path pending an owner ruling (tasks/README item 7).
REGISTRY_ROSTER: tuple[str, ...] = ("stuck", "activity", "workflow", "duration")


def refresh_registry_roster(model_store: ModelStore | None, sink: dict[str, dict[str, Any]] | None = None) -> None:
    """Call ``refresh_all()`` for :data:`REGISTRY_ROSTER` and log every outcome.

    Only for a filesystem-backed store (manifests are a filesystem concept,
    D-004); anything else is logged and skipped. Never raises.
    """
    import time

    from kenaz_ml.modelstore.loader import filesystem_slot_dir

    local_dir = filesystem_slot_dir(model_store) if model_store is not None else None
    if local_dir is None:
        logger.info("refresh_all: skipped -- model store %s is not filesystem-backed", type(model_store).__name__)
        return
    started = time.monotonic()
    try:
        from kenaz_ml.modelstore.registry import describe, refresh_all

        results = refresh_all(REGISTRY_ROSTER, local_dir=local_dir)
    except Exception:
        logger.warning("refresh_all: failed; serving continues on the current slots", exc_info=True)
        return
    elapsed_ms = (time.monotonic() - started) * 1000
    for result in results:
        try:
            info = describe(result)
        except Exception:  # pragma: no cover - describe is plain data
            info = {"name": getattr(result, "name", "?"), "action": getattr(result, "action", "?")}
        if sink is not None:
            sink[str(info.get("name"))] = info
        logger.info(
            "refresh_all: model=%s action=%s ok=%s reason=%s",
            info.get("name"),
            info.get("action"),
            info.get("ok"),
            info.get("reason"),
        )
    logger.info("refresh_all: %d model(s) refreshed in %.1f ms", len(results), elapsed_ms)


class AppState:
    """Holds model instances and runtime state, passed to routes."""

    def __init__(self, mode: ServingMode = ServingMode.LOCAL) -> None:
        self.mode = mode
        self.store: DataStore | None = None
        self.model_store: ModelStore | None = None
        self.stuck: StuckPredictor | None = None
        self.activity: ActivityClassifier | None = None
        self.workflow: WorkflowStatePredictor | None = None
        self.duration: DurationEstimator | None = None
        self.quality: QualityEstimator | None = None
        self.poller: EventPoller | None = None
        self.signal_engine: SignalEngine | None = None
        self.training_in_progress: bool = False
        # Cloud-mode fields (initialized by cloud startup path)
        self.model_cache: Any = None
        self.model_loader: Any = None
        # Per-tenant request counters (cloud mode, reset on restart)
        self.request_counters: dict[str, int] = {}
        # two-client-engine-01MSK2EN WP01 (T004, ruling R5): the registry's
        # resolution outcome per local model -- slot, manifest, refusals. The
        # shared seam /introspect (provenance) and /health (refusal text) read.
        # A model absent from this map was not resolved through the registry
        # (legacy store, or quality -- see models/quality.py).
        self.resolutions: dict[str, Any] = {}
        # The last refresh_all() outcome per model, as registry.describe() data.
        self.refresh_results: dict[str, dict[str, Any]] = {}
        # /v1/recommend dispatch table (WP03). Empty until local-mode startup
        # populates it; stays empty in cloud mode.
        self.dispatch_table: DispatchTable = DispatchTable()
        # Lifecycle (WP05): client leases + the self-termination timer. The
        # clock starts now (process start). ``exit_fn`` is how the engine
        # leaves -- SIGTERM to itself by default; tests inject their own.
        self.leases: LeaseTable = LeaseTable()
        self.exit_fn: Any = None
        self.exiting: bool = False
        # /v1/features push store (WP09); created per app by register_routes.
        self.features_push: Any = None
        # sha256 of the engine executable, computed once by register_routes.
        self.engine_sha256: str | None = None
        # Per-kind advice retrain trigger (harness-recommendation-models WP01).
        self.advice_scheduler: AdviceTrainingScheduler | None = None
        # The local workbench-model scheduler: /introspect reports its
        # progress and POST /train runs through it (local mode only).
        self.training_scheduler: TrainingScheduler | None = None

    def load_models(self, model_store: ModelStore | None = None) -> None:
        """Load or reload all model instances."""
        ms = model_store or self.model_store
        self.stuck = StuckPredictor(model_store=ms, registry=True)
        self.activity = ActivityClassifier(model_store=ms, registry=True)
        self.workflow = WorkflowStatePredictor(model_store=ms, registry=True)
        self.duration = DurationEstimator(model_store=ms, registry=True)
        self.quality = QualityEstimator(model_store=ms)

        resolutions: dict[str, Any] = {}
        for name, predictor in (
            ("stuck", self.stuck),
            ("activity", self.activity),
            ("workflow", self.workflow),
            ("duration", self.duration),
        ):
            resolution = getattr(predictor, "resolution", None)
            if resolution is not None:
                resolutions[name] = resolution
        self.resolutions = resolutions

    def refresh_registry(self, model_store: ModelStore | None = None) -> None:
        """Run the registry's base-refresh policy over the local roster (FR-002).

        The first production caller of ``refresh_all()`` (WP01 T003). Runs
        before models are (re)loaded so a rebuilt or adopted artifact is what
        gets served. Logs one INFO line per model -- including the ordinary
        ``no_base`` case -- which is SC-002's evidence that it ran. Never
        raises: a refresh failure is logged and serving continues on whatever
        the slots already hold.
        """
        ms = model_store or self.model_store
        refresh_registry_roster(ms, self.refresh_results)

    def reload_models_into_poller(self) -> None:
        """Reload model instances after retraining."""
        self.refresh_registry()
        self.load_models()
        if self.poller:
            self.poller.stuck = self.stuck
            self.poller.activity = self.activity
            self.poller.workflow = self.workflow
            self.poller.duration = self.duration
            self.poller.quality = self.quality
        if self.signal_engine and self.model_store:
            self.signal_engine.pattern_detector.load(self.model_store)
            self.signal_engine.next_action.load(self.model_store)
            self.signal_engine.file_recommender.load(self.model_store)
        logger.info("models reloaded into poller")

    def resolve_model(self, tenant_id: str, model_name: str) -> Any | None:
        """Resolve a model for the given tenant, using cache then loader.

        Returns the model object or None if no model is available.
        Only used in cloud mode.
        """
        if self.model_cache is None or self.model_loader is None:
            return None

        # Check cache first
        model = self.model_cache.get(tenant_id, model_name)
        if model is not None:
            logger.debug(
                "model-resolve: cache_hit tenant=%s model=%s",
                tenant_id,
                model_name,
            )
            return model

        # Cache miss: load from backend
        model = self.model_loader.load(tenant_id, model_name)
        if model is not None:
            self.model_cache.put(tenant_id, model_name, model)
            logger.info(
                "model-resolve: cache_miss+loaded tenant=%s model=%s",
                tenant_id,
                model_name,
            )
            return model

        logger.info(
            "model-resolve: cache_miss+fallback tenant=%s model=%s",
            tenant_id,
            model_name,
        )
        return None

    def count_request(self, tenant_id: str) -> None:
        """Increment the request counter for a tenant."""
        self.request_counters[tenant_id] = self.request_counters.get(tenant_id, 0) + 1


async def lifecycle_loop(state: AppState) -> None:
    """Sweep leases and run the self-termination timer, off the request path (NFR-003).

    Self-termination applies only to a managed install -- one whose ``lease/``
    directory exists (FR-014, ruled 2026-09-30). Without it (a developer's
    ``kenaz-ml serve``) the engine never exits on its own (D-A2).
    """
    from kenaz_ml.lifecycle.shutdown import drain_and_exit

    leases = state.leases
    # Startup (refresh_all, model load) ran before any client could connect;
    # the window counts from the moment the engine is reachable.
    leases.restart_countdown()
    while not state.exiting:
        await asyncio.sleep(leases.sweep_interval_sec)
        try:
            leases.sweep()
            if leases.should_exit(is_managed()):
                state.exiting = True
                logger.info(
                    "lifecycle: no live lease for %.0fs (window %.0fs); self-terminating",
                    leases.idle_for(),
                    leases.idle_exit_sec,
                )
                await drain_and_exit(state, reason="idle")
                return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("lifecycle: sweep failed; will retry", exc_info=True)


#: Seconds between local retention runs (the first runs at startup).
RETENTION_INTERVAL_SEC = 86_400
#: The local training scheduler's first check waits this long after startup
#: (``KENAZ_ML_FIRST_TRAINING_DELAY_SEC`` overrides it; the frozen smoke sets 0
#: to prove /health stays responsive while a first-run training runs).
FIRST_TRAINING_CHECK_DELAY_SEC = 120.0
FIRST_TRAINING_DELAY_ENV = "KENAZ_ML_FIRST_TRAINING_DELAY_SEC"


def _first_training_delay_sec() -> float:
    raw = os.environ.get(FIRST_TRAINING_DELAY_ENV)
    if raw is None or raw.strip() == "":
        return FIRST_TRAINING_CHECK_DELAY_SEC
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using %gs", FIRST_TRAINING_DELAY_ENV, raw, FIRST_TRAINING_CHECK_DELAY_SEC
        )
        return FIRST_TRAINING_CHECK_DELAY_SEC


def prune_once(store: SqliteStore, retention_days: int) -> dict[str, int]:
    """One retention run; failures are logged, never raised (the next run retries)."""
    try:
        deleted = store.prune_ml_rows(retention_days)
    except Exception:
        logger.warning("retention: pruning ml_predictions / ml_events failed; retrying next run", exc_info=True)
        return {}
    logger.info(
        "retention: pruned rows older than %d days (%s)",
        retention_days,
        ", ".join(f"{t}={n}" for t, n in deleted.items()) or "no tables yet",
    )
    return deleted


async def activity_retention_loop(store: SqliteStore, retention_days: int) -> None:
    """Prune at startup, then daily, each run in its own BEGIN IMMEDIATE transaction."""
    loop = asyncio.get_running_loop()
    while True:
        await loop.run_in_executor(None, prune_once, store, retention_days)
        await asyncio.sleep(RETENTION_INTERVAL_SEC)


async def advice_schedule_loop(scheduler: AdviceTrainingScheduler) -> None:
    """Drive the advice scheduler off the event loop, every ``TICK_SEC`` (FR-005)."""
    while True:
        try:
            await asyncio.get_running_loop().run_in_executor(None, scheduler.check_and_retrain)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("advice scheduler: tick failed; will retry", exc_info=True)
        await asyncio.sleep(ADVICE_TICK_SEC)


def build_signal_engine(store: DataStore, model_store: ModelStore) -> SignalEngine:
    """The signal pipeline the poller feeds, with its persisted models loaded.

    Shared by the local app and the cloud worker (:mod:`kenaz_ml.worker`), so
    a stream in the cloud gets exactly the pipeline a laptop gets.
    """
    from kenaz_ml.signals.engine import SignalEngine
    from kenaz_ml.signals.file_recommender import FileRecommender
    from kenaz_ml.signals.next_action import NextActionPredictor
    from kenaz_ml.signals.pattern_detector import PatternDetector
    from kenaz_ml.signals.profile import BehaviorProfile

    profile = BehaviorProfile()
    pattern_detector = PatternDetector()
    next_action_predictor = NextActionPredictor()
    file_recommender = FileRecommender()
    # Load persisted signal models
    next_action_predictor.load(model_store)
    file_recommender.load(model_store)
    pattern_detector.load(model_store)
    return SignalEngine(
        store=store,
        profile=profile,
        pattern_detector=pattern_detector,
        next_action=next_action_predictor,
        file_recommender=file_recommender,
    )


def init_cloud_state(state: AppState) -> None:
    """Cloud-mode runtime setup: the per-tenant model cache and loader.

    Shared by :func:`create_app` and hosting shells that build their own
    FastAPI app around :func:`mount_engine`. Stateless by design: no data
    store, no poller, no scheduler; those belong to :mod:`kenaz_ml.worker`.
    """
    from kenaz_ml.modelstore import FilesystemModelLoader, create_model_cache

    state.model_cache = create_model_cache()
    state.model_loader = FilesystemModelLoader()
    logger.info("kenaz-ml: cloud mode -- stateless serving, cache and loader initialized")


def mount_engine(
    application: FastAPI,
    state: AppState,
    *,
    tenant_resolver: TenantResolver | None = None,
) -> None:
    """Mount the engine's routes on an app the caller owns.

    The seam a hosting shell uses: it builds its own FastAPI app with its own
    middleware (token verification, entitlement, quotas, metering), creates
    ``AppState(ServingMode.CLOUD)``, calls :func:`init_cloud_state`, and
    mounts the engine here with a ``tenant_resolver`` that reads the tenant
    from the identity it verified. The engine's wire contract is unchanged;
    only who vouches for the tenant moves.
    """
    register_routes(application, state, tenant_resolver)
    register_fleet_routes(application, state)


def create_app(
    mode: ServingMode | None = None,
    *,
    tenant_resolver: TenantResolver | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    ``tenant_resolver`` applies in cloud mode only (see :mod:`kenaz_ml.tenant`).
    """
    if mode is None:
        mode = resolve_mode()  # reads KENAZ_ML_MODE env var, defaults to LOCAL

    state = AppState(mode=mode)
    state_tasks: list[asyncio.Task] = []

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Manage startup and shutdown lifecycle for the application."""
        # --- Startup ---
        # Before anything opens: an activity DB is local-only (raises LocalityError).
        config.check_activity_db_locality(serving_mode=state.mode.value)
        if state.mode == ServingMode.LOCAL:
            store = create_store()
            state.store = store

            ms = model_store_factory()
            state.model_store = ms
            config.check_activity_db_locality(serving_mode=state.mode.value, model_store=ms)

            logger.info("kenaz-ml: using %s data backend, %s model backend", type(store).__name__, type(ms).__name__)

            try:
                store.ensure_tables()
            except Exception:
                logger.warning("schema bootstrap failed (sigild may not have started yet)", exc_info=True)

            # FR-002: the registry's refresh policy runs before the first load,
            # off the event loop. It blocks startup (not the loop) for as long
            # as a due rebuild takes -- serving begins on the refreshed slots.
            await asyncio.get_running_loop().run_in_executor(None, state.refresh_registry, ms)

            state.load_models(ms)

            # /v1/recommend dispatch table (WP03, D-A3): seed kinds + registry.
            populated = await asyncio.get_running_loop().run_in_executor(None, build_table)
            state.dispatch_table.replace_all(populated.snapshot())

            signal_engine = build_signal_engine(store, ms)
            state.signal_engine = signal_engine

            state.poller = EventPoller(
                store=store,
                models={
                    "stuck": state.stuck,
                    "activity": state.activity,
                    "workflow": state.workflow,
                    "duration": state.duration,
                    "quality": state.quality,
                },
                signal_engine=signal_engine,
            )
            asyncio.create_task(state.poller.run())

            scheduler = TrainingScheduler(store, model_store=ms, reload_callback=state.reload_models_into_poller)
            state.training_scheduler = scheduler

            async def _schedule_loop():
                # Startup (and /health) first: a first-run training imports and
                # fits the models, which on a cold frozen bundle is slow.
                await asyncio.sleep(_first_training_delay_sec())
                while True:
                    await asyncio.get_event_loop().run_in_executor(None, scheduler.check_and_retrain)
                    await asyncio.sleep(scheduler.check_interval_sec)

            state_tasks.append(asyncio.create_task(_schedule_loop()))

            # harness-recommendation-models-01MSK2RM WP01 (FR-005, R5): the
            # per-kind advice retrain trigger, a sibling of the workbench
            # scheduler above. Stopped on shutdown with the other state tasks.
            # WP04 binds the post-retrain sequence: audit row, hot reload, verdict, flip.
            # WP05 binds the per-tick flip-back evaluation of every flipped kind.
            state.advice_scheduler = AdviceTrainingScheduler(
                on_trained=retrain_hook(state.dispatch_table, store),
                on_tick=evaluation_hook(state.dispatch_table, store),
            )
            state_tasks.append(asyncio.create_task(advice_schedule_loop(state.advice_scheduler)))

            lifecycle_task = asyncio.create_task(lifecycle_loop(state))
            state_tasks.append(lifecycle_task)

            # Local retention of the engine's own rows, read once at startup. Only
            # the harness activity DB is pruned: sigild's data.db ml_* tables are
            # Go-owned and Python only inserts there, so with no activity DB
            # retention is off whatever the variable says.
            retention = config.activity_retention()
            if retention.days is not None and isinstance(store, SqliteStore) and config.activity_db_path() is not None:
                state_tasks.append(asyncio.create_task(activity_retention_loop(store, retention.days)))

            logger.info("kenaz-ml: local mode -- models loaded, poller started, scheduler active")
        else:
            # Cloud mode: no SQLite, no poller, no scheduler.
            # Models loaded lazily per-tenant via cache + loader.
            init_cloud_state(state)

        yield

        # --- Shutdown ---
        for task in state_tasks:
            task.cancel()
        if state.poller:
            state.poller.stop()
            logger.info("poller stopped")
        if state.store:
            state.store.close()
            logger.info("store connection closed")
        systemone = getattr(application.state, "systemone", None)
        if systemone is not None:
            systemone.close()

    application = FastAPI(
        title="kenaz-ml",
        version=__version__,
        description=f"kenaz-ml — the ML sidecar for Sigil ({mode.value} mode)",
        lifespan=lifespan,
    )

    mount_engine(application, state, tenant_resolver=tenant_resolver)

    # laya-serving-and-packs-01MSK2SP WP01 (D-C1): laya's raw wire API, in
    # process, local mode only. Never called by /v1/recommend (C-002).
    if mode == ServingMode.LOCAL:
        from kenaz_ml.laya.agent import get_runtime
        from kenaz_ml.laya.systemone_mount import mount_systemone

        # The loaded agent, or None (-> laya-shaped "model not loaded" 503): no
        # shipped build has a checkpoint (C-001).
        mount_systemone(application, lambda: get_runtime().systemone_backend())

    return application


# Module-level app instance for uvicorn import (kenaz_ml.app:app).
app = create_app()
