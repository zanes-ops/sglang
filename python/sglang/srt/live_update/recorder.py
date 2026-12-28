"""Lightweight CPython 3.12+ stage recorder for Live Update.

Uses sys.monitoring PY_START + DISABLE so each code object fires at most once
per stage transition during boot/warmup, and frees the tool_id completely once
warmup ends (zero serving overhead).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import enum
import inspect
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from functools import wraps
from pathlib import Path

import msgspec

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"
WEIGHT_DAEMON = "srt/weight_cache/daemon.py"


def _launch_setting(name: str):
    if registry := sys.modules.get("sglang.srt.environ"):
        return getattr(registry.envs, name).get()
    return os.environ.get(name)


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"
    DETOKENIZER = "detokenizer"
    RANK = "rank"
    WEIGHT_DAEMON = "weight_daemon"


class Stage(str, enum.Enum):
    """Lifecycle stages in startup order, followed by serving stages."""

    BOOT = "boot"
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    WORKER_STATE = "worker_state"
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"
    SERVE = "serve"
    FWD = "fwd"


# Core lifecycle boundaries wrapped via bindings.py at import time.
STAGE_MARKERS: dict[tuple[str, str], Stage] = {
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
    (LOADER, "*.load_model"): Stage.WEIGHTS,
    (EXPERT_PACK_LOADER, "ExpertPackModelLoader.load_model"): Stage.WEIGHTS,
    (IPC_LOADER, "WeightCacheModelLoader.load_model"): Stage.WEIGHTS,
    (WEIGHT_DAEMON, "WeightCacheDaemon.load"): Stage.WEIGHTS,
    (LOADER, "*.load_weights_and_postprocess"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.start_startup_weight_load"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.finalize_startup_weight_load"): Stage.WEIGHTS,
    (SCHED, "Scheduler.init_memory_pools"): Stage.POOLS,
    (SCHED, "Scheduler.init_all_attention_backends"): Stage.BACKENDS,
    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
    (SCHED, "Scheduler.init_model_worker"): Stage.POST_CAPTURE,
    (SCHED, "Scheduler.__init__"): Stage.SCHED_INIT,
    (RUNNER, "ModelRunner.init_decode_cuda_graph"): Stage.GRAPHS,
    (RUNNER, "ModelRunner.init_prefill_cuda_graph"): Stage.GRAPHS,
    (RUNNER, "ModelRunner.forward"): Stage.FWD,
    ("kernels/jit/cute_aot_cache.py", "get_jit_cache"): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/base_runner.py",
        "BaseRunner._warmup",
    ): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/eager_runner.py",
        "EagerRunner._autotune_buffers",
    ): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/decode_cuda_graph_runner.py",
        "DecodeCudaGraphRunner._autotune_buffers",
    ): Stage.WORKER_STATE,
    ("srt/model_executor/runner/base_runner.py", "BaseRunner._dummy_run"): Stage.GRAPHS,
    **{
        (
            "srt/distributed/device_communicators/triton_symm_mem_ag.py",
            "MultimemAllGatherer." + name,
        ): Stage.WORKER_STATE
        for name in ("_build", "_create_state", "prebuild")
    },
    ("srt/layers/cp/base.py", "init_cp_strategy"): Stage.CONSTRUCT,
    (
        "srt/layers/moe/token_dispatcher/standard.py",
        "StandardDispatcher._build_local_expert_mapping",
    ): Stage.CONSTRUCT,
    (
        "srt/layers/moe/flashinfer_megamoe.py",
        "_ensure_flashinfer_megamoe_layer",
    ): Stage.CONSTRUCT,
    ("srt/layers/moe/topk.py", "TopKConfig.correction_bias_for_dtype"): Stage.WEIGHTS,
    ("srt/weight_cache/snapshot_loader.py", "SnapshotLoader.load_model"): Stage.WEIGHTS,
    (
        "srt/model_executor/model_runner_components/attention_backend_setup.py",
        "build_attention_backends",
    ): Stage.BACKENDS,
    **{
        (
            "srt/model_executor/model_runner_components/weight_updater.py",
            "WeightUpdater." + method,
        ): Stage.WEIGHTS
        for method in (
            "update_weights_from_disk",
            "begin_weight_update",
            "end_weight_update",
            "load_weights_from_distributed",
            "update_weights_from_tensor",
            "update_weights_from_ipc",
        )
    },
    **{
        ("srt/model_executor/runner/" + module + ".py", name): Stage.GRAPHS
        for module, name in (
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture"),
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture_one_shape"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture_one_shape"),
            ("row_bucket_graph_runner", "RowBucketGraphRunner._capture"),
            ("metadata_glue_graph", "MetadataGlueGraph._capture"),
        )
    },
}
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")


class StageRecord(msgspec.Struct, frozen=True, kw_only=True):
    """Observed functions, stages, and loaded files for one process."""

    pid: int
    role: ProcessRole
    rank: int = 0
    generation: int = 0
    coverage_complete: bool = False
    monitoring_gap: bool = False
    coverage_gap: bool = False
    # "<file>::<qualname>" -> {stage: ()}
    functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
    pinned: tuple[str, ...] = ()
    loaded_files: tuple[str, ...] = ()
    loaded_kernels: tuple[str, ...] = ()
    weight_manifest_version: str = ""
    missing: tuple[Stage, ...] = ()
    resource_epoch: int = 0

    @property
    def is_rank(self) -> bool:
        return self.role == ProcessRole.RANK


def has_complete_coverage(record: StageRecord) -> bool:
    return record.coverage_complete and not (
        record.missing or record.monitoring_gap or record.coverage_gap
    )


_SCOPES: contextvars.ContextVar[tuple[Stage, ...]] = contextvars.ContextVar(
    "live_update_scopes", default=()
)
_REQUIRED_BY_ROLE = {
    ProcessRole.RANK: (
        Stage.SCHED_INIT,
        Stage.POST_CAPTURE,
        Stage.LOAD_OTHER,
        Stage.POOLS,
        Stage.WEIGHTS,
        Stage.BACKENDS,
        Stage.GRAPHS,
    ),
    ProcessRole.WEIGHT_DAEMON: (Stage.WEIGHTS,),
}
_STATE: _RecorderState | None = None


def record_stage(stage: Stage):
    def decorate(fn):
        if (
            inspect.isgeneratorfunction(fn)
            or inspect.iscoroutinefunction(fn)
            or inspect.isasyncgenfunction(fn)
        ):
            raise TypeError("Expected synchronous stage marker target")

        @wraps(fn)
        def wrapped(*args, **kwargs):
            state = _STATE
            if state is None or not state.armed:
                return fn(*args, **kwargs)
            if stage is Stage.FWD:
                if not state.startup:
                    return fn(*args, **kwargs)
                stack = _SCOPES.get()
                if stack and stack[-1] is Stage.GRAPHS:
                    return fn(*args, **kwargs)
            with capture_scope(stage):
                return fn(*args, **kwargs)

        return wrapped

    return decorate


class _RecorderState:
    def __init__(self, out_dir: str, pkg_root: str | Path):
        self.root = str(Path(pkg_root).resolve()) + os.sep
        self.root_len = len(self.root)
        self.out_dir = out_dir
        self.lock = threading.RLock()
        self.armed = True
        self.sealed = False
        self.gap = False
        self.startup = False
        self.serving = False
        self.generation = int(_launch_setting("SGLANG_LIVE_UPDATE_GEN") or 0)
        self.weight_manifest_version = (
            _launch_setting("SGLANG_LIVE_UPDATE_WEIGHT_GEN") or ""
        )
        self.rank = 0
        self.epoch = 0
        self.role: ProcessRole | None = None
        self.tool_id: int | None = None
        self.active: list[Stage] = []
        self.completed: set[Stage] = set()
        self.functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
        self.kernels: set[str] = set()

    def _stages(self) -> tuple[Stage, ...]:
        stack = _SCOPES.get()
        if stack:
            # Nested helpers can also construct their parent's resources.
            owners = (Stage.WEIGHTS, Stage.POOLS, Stage.BACKENDS, Stage.GRAPHS)
            outer = (stage for stage in stack[:-1] if stage in owners)
            return tuple(dict.fromkeys((stack[-1], *outer)))
        if self.active:
            return tuple(dict.fromkeys(self.active))
        if self.serving or (
            self.role == ProcessRole.RANK and Stage.SCHED_INIT in self.completed
        ):
            return (Stage.SERVE,)
        return (Stage.BOOT,)

    def _key(self, code):
        if code and code.co_filename.startswith(self.root):
            path = code.co_filename[self.root_len :]
            if not path.startswith("srt/live_update/"):
                return f"{path}::{code.co_qualname}".partition(".<locals>.")[0]

    def on_start(self, code, offset):
        if key := self._key(code):
            with self.lock:
                hits = self.functions.setdefault(key, {})
                for stage in self._stages():
                    hits.setdefault(stage, ())
        return sys.monitoring.DISABLE

    def monitor(self, enable: bool) -> None:
        mon = sys.monitoring
        events = mon.events
        if self.tool_id is None:
            if not enable:
                return
            for tid in (3, 4, 2):
                try:
                    mon.use_tool_id(tid, "sglang.live_update")
                    break
                except ValueError:
                    continue
            else:
                self.gap = True
                raise RuntimeError("No sys.monitoring tool id available")
            self.tool_id = tid
            mon.register_callback(tid, events.PY_START, self.on_start)
        tid = self.tool_id
        if enable:
            mon.set_events(tid, events.PY_START)
            mon.restart_events()
        else:
            mon.set_events(tid, 0)
            mon.register_callback(tid, events.PY_START, None)
            mon.free_tool_id(tid)
            self.tool_id = None

    def snapshot(self) -> StageRecord:
        with self.lock:
            missing = tuple(
                s
                for s in _REQUIRED_BY_ROLE.get(self.role, ())
                if s not in self.completed
            )
            loaded = {k.partition("::")[0] for k in self.functions}
            for module in sys.modules.copy().values():
                if isinstance(module, type(sys)):
                    path = vars(module).get("__file__")
                    if isinstance(path, str) and path.startswith(self.root):
                        loaded.add(path[self.root_len :])
            # Triton invalidates its live registry on swap. Only CUDA JIT
            # consumes an inventory of specializations for precompilation.
            return StageRecord(
                role=self.role or ProcessRole.HTTP,
                pid=os.getpid(),
                rank=self.rank,
                generation=self.generation,
                missing=missing,
                coverage_complete=self.sealed
                and self.role is not None
                and not (missing or self.active or self.gap),
                monitoring_gap=self.gap,
                coverage_gap=self.gap,
                resource_epoch=self.epoch,
                functions={k: dict(v) for k, v in self.functions.items()},
                loaded_files=tuple(sorted(loaded)),
                loaded_kernels=tuple(sorted(self.kernels)),
                weight_manifest_version=self.weight_manifest_version,
            )

    def flush(self) -> StageRecord:
        record = self.snapshot()
        if self.out_dir:
            path = Path(self.out_dir, f"record-{os.getpid()}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(msgspec.json.encode(record))
            tmp.replace(path)
        return record


def arm(out_dir: str) -> None:
    global _STATE
    if not hasattr(sys, "monitoring"):
        raise RuntimeError("Live update requires Python 3.12+")
    if _STATE is not None:
        _STATE.armed = True
        return
    module = sys.modules.setdefault(
        "sglang.srt.live_update.recorder", sys.modules[__name__]
    )
    if module is not sys.modules[__name__]:
        raise RuntimeError("A different recorder is already imported")
    root = (
        _launch_setting("SGLANG_LIVE_UPDATE_PKG_ROOT")
        or Path(__file__).resolve().parents[2]
    )
    state = _RecorderState(out_dir, root)
    state.gap = any(
        isinstance(
            getattr(
                m := sys.modules.get("sglang." + p[:-3].replace("/", ".")),
                "__file__",
                None,
            ),
            str,
        )
        and os.path.abspath(m.__file__).startswith(state.root)
        for p, _ in STAGE_MARKERS
    )
    _STATE = state
    state.startup = True
    state.monitor(True)


def _current() -> _RecorderState:
    if _STATE is None:
        raise RuntimeError("Recorder not armed")
    return _STATE


def bind_process(role: ProcessRole, rank: int = 0) -> None:
    state = _current()
    state.role, state.rank = role, rank


def enter_serving() -> None:
    """Transition HTTP or Detokenizer from BOOT to SERVE before warmup requests."""
    state = _STATE
    if state is None:
        return
    with state.lock:
        if not state.serving:
            state.serving = True
            if state.tool_id is not None:
                sys.monitoring.restart_events()


def generation() -> int:
    return _current().generation


def finish_warmup() -> bool:
    if _STATE is None:
        return False
    state = _STATE
    with state.lock:
        state.startup = False
        state.serving = True
        state.sealed = True
        if not state.active:
            state.monitor(False)
        return state.flush().coverage_complete


def disarm() -> None:
    if _STATE is not None:
        state = _STATE
        with state.lock:
            state.armed = state.startup = False
            state.gap = True
            state.monitor(False)
            state.flush()


@contextlib.contextmanager
def capture_scope(stage: Stage = Stage.GRAPHS) -> Iterator[None]:
    state = _STATE
    if state is None:
        yield
        return
    with state.lock:
        prev_stages = state._stages()
        was_empty = not state.active
        if was_empty and not state.startup:
            state.monitor(True)
        stack = _SCOPES.get()
        if not stack and state.active:
            # Executor threads do not inherit ContextVars. Preserve the outer
            # resource scopes, but keep unrelated event-loop tasks separate.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                stack = tuple(state.active)
        state.active.append(stage)
        token = _SCOPES.set((*stack, stage))
        new_stages = state._stages()
        if state.tool_id is not None and new_stages != prev_stages:
            sys.monitoring.restart_events()
    complete = False
    try:
        yield
        complete = True
    finally:
        with state.lock:
            before_exit = state._stages()
            _SCOPES.reset(token)
            try:
                state.active.remove(stage)
            except ValueError:
                pass
            if not complete:
                # Caught exceptions inside serving/forward warmup fallbacks
                # (e.g. FlashAttn CuTe fallback) do not invalidate startup stage coverage.
                if stage not in (Stage.SERVE, Stage.FWD):
                    state.gap = True
            else:
                state.completed.add(stage)
                if stage is Stage.SCHED_INIT:
                    state.serving = True
            state.epoch += 1
            if not state.active and not state.startup:
                state.monitor(False)
                if state.sealed:
                    state.flush()
            elif state.tool_id is not None and state._stages() != before_exit:
                sys.monitoring.restart_events()


def record_weight_peer(pid: int) -> None:
    if _STATE and (version := _launch_setting("SGLANG_LIVE_UPDATE_WEIGHT_GEN")):
        if not pid:
            _STATE.gap = True
        _STATE.weight_manifest_version = f"{version}:{pid}"


def get_out_dir() -> str | None:
    return _STATE.out_dir if _STATE else None


def replace_cuda_jit_spec(sid: str, token: str) -> None:
    state = _STATE
    if state is not None:
        prefix = f"cuda_jit:v1:{sid}:"
        with state.lock:
            state.kernels = {k for k in state.kernels if not k.startswith(prefix)}
            state.kernels.add("cuda_jit:inventory:complete")
            state.kernels.add(token)
            if state.sealed:
                state.flush()


def coverage_lost() -> bool:
    state = _STATE
    return bool(state and (state.gap or state.active))


def snapshot() -> StageRecord | None:
    return _STATE.snapshot() if _STATE else None


def serving_snapshot() -> StageRecord:
    state = _current()
    if not state.sealed:
        finish_warmup()
    record = state.snapshot()
    if record.role not in (ProcessRole.HTTP, ProcessRole.DETOKENIZER):
        return record

    # Replacing __code__ does not change a suspended frame. Sample after
    # draining requests, on the owner thread, without pinning it permanently.
    held = set()
    for frame in sys._current_frames().values():
        while frame:
            if key := state._key(frame.f_code):
                held.add(key)
            frame = frame.f_back
    if record.role == ProcessRole.HTTP:
        try:
            tasks = asyncio.all_tasks()
        except RuntimeError:
            tasks = ()
        for task in tasks:
            coro = task.get_coro()
            while inspect.iscoroutine(coro):
                if key := state._key(coro.cr_code):
                    held.add(key)
                coro = coro.cr_await
    return msgspec.structs.replace(record, pinned=tuple(sorted(held)))


def load_records(paths: Sequence[str | Path]) -> list[StageRecord]:
    files = set()
    for path in map(Path, paths):
        files.update(path.glob("record-*.json") if path.is_dir() else [path])
    return [
        msgspec.json.decode(p.read_bytes(), type=StageRecord) for p in sorted(files)
    ]
