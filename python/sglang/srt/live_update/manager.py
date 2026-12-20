"""Unified parent coordinator and rank-side lockstep executor for live updates."""

from __future__ import annotations

import enum
import os
import sys
import threading
import time
import types
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import msgspec

from sglang.srt.live_update import plan as plan_mod, recorder, stages, swap
from sglang.srt.live_update.capabilities import build_capabilities, capabilities_to_dict
from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild, validate_kernel_builds
from sglang.srt.live_update.plan import FileChange, Level, Plan, evaluate_apply_policy
from sglang.srt.live_update.recorder import LiveEntry, ProcessRole, StageRecord
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry, RankScheduler
from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceRollbackFailedError,
    SourceTree,
    StaleTreeError,
    validate_rel_path,
)
from sglang.srt.live_update.stages import ResetRegistry, WeightCorruptedError


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"
    CAPABILITIES = "capabilities"


class EngineState(str, enum.Enum):
    SERVING = "serving"
    PREPARING = "preparing"
    UPDATING = "updating"
    RESTARTING = "restarting"
    UNHEALTHY = "unhealthy"


class RankStep(str, enum.Enum):
    SNAPSHOT = "snapshot"
    QUIESCE = "quiesce"
    ABORT = "abort"
    SWAP_AND_FLUSH = "swap_and_flush"
    REBUILD_AND_VERIFY = "rebuild_and_verify"
    FINALIZE = "finalize"
    UNDO = "undo"


class RankStepReply(msgspec.Struct, frozen=True, kw_only=True):
    rank: int
    pid: int
    generation: int
    tx_id: str
    step: RankStep
    ok: bool = True
    busy: bool = False
    weights_corrupted: bool = False
    can_stash_graphs: bool = False
    stashed_graph_epoch: str = ""
    free_bytes: int = 0
    refresh_deepgemm: bool = False
    error: str = ""
    record: Optional[StageRecord] = None
    previous_kernels: tuple[KernelBuild, ...] = ()


class PreparedUpdate(msgspec.Struct, frozen=True, kw_only=True):
    tx_id: str
    base_digest: str
    candidate_digest: str
    weight_digest: str
    forward_digest: str
    plan: Plan
    loaded_kernels: tuple[str, ...] = ()
    kernel_builds: tuple[KernelBuild, ...] = ()


class LiveUpdateStatus(msgspec.Struct, frozen=True, kw_only=True):
    tree_digest: str
    enabled: bool = True
    ready: bool = True
    state: EngineState = EngineState.SERVING
    weight_digest: str = ""
    forward_digest: str = ""
    updates: int = 0
    rollback_depth: int = 0
    retained_versions: int = 0
    loaded_kernels: dict[str, str] = {}
    last_error: str = ""


class LiveUpdateReply(msgspec.Struct, frozen=True, kw_only=True):
    success: bool
    message: str = ""
    tx_id: str = ""
    error_code: str = ""
    tree_digest: str = ""
    graph_action: str = ""
    plan: Optional[Plan] = None
    status: Optional[LiveUpdateStatus] = None
    capabilities: Optional[dict[str, Any]] = None
    seconds: dict[str, float] = {}


class WorkerSupervisor(Protocol):
    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]: ...
    def collect_records(self, deadline_s: float = 30.0) -> list[StageRecord]: ...
    def run_rank_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> list[RankStepReply]: ...
    def warm_restart(
        self,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        active_kernels: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> None: ...


def _rel_to_mod_name(rel_path: str) -> str:
    return "sglang." + rel_path[:-3].removesuffix("/__init__").replace("/", ".")


# ---------------------------------------------------------------------------
# Rank-side lockstep executor (lives inside each TP Scheduler process)
# ---------------------------------------------------------------------------


@dataclass
class _RankTx:
    tx_id: str
    phase: str = "quiesced"
    plan: Optional[Plan] = None
    baseline_sig: bytes = b""
    invariants_before: dict[str, Any] | None = None
    swapped: list[tuple[types.ModuleType, str, tuple[str, ...], swap.SwapReport]] | None = None
    kernel_undos: list[tuple[KernelAdapter, list[KernelBuild]]] | None = None
    applied_kbs: list[tuple[KernelAdapter, list[KernelBuild]]] | None = None
    graphs_released: bool = False


class RankUpdater:
    """Rank-local executor with strict step ordering and verified local rollback."""

    def __init__(
        self,
        rank: int,
        scheduler: RankScheduler,
        kernels: Sequence[KernelAdapter] = (),
        resets: Optional[ResetRegistry] = None,
        generation: int = 0,
        snapshot_fn: Optional[Callable[[], Optional[StageRecord]]] = None,
        pid: Optional[int] = None,
        module_resolver: Optional[Callable[[str], Optional[types.ModuleType]]] = None,
    ):
        self._rank = rank
        self._pid = pid if pid is not None else os.getpid()
        self._scheduler = scheduler
        self._kernels = tuple(kernels)
        self._resets = resets if resets is not None else ResetRegistry()
        raw_sched = getattr(scheduler, "scheduler", scheduler)
        stages.register_builtin_resets(self._resets, raw_sched)
        self._generation = generation
        self._snapshot_fn = snapshot_fn or recorder.snapshot
        self._resolve_mod = module_resolver or (lambda rel: sys.modules.get(_rel_to_mod_name(rel)))
        self._tx: Optional[_RankTx] = None
        self._last_committed_swaps: list[tuple[types.ModuleType, str, tuple[str, ...], swap.SwapReport]] = []

    def _reply(self, tx_id: str, step: RankStep, **kw: Any) -> RankStepReply:
        return RankStepReply(
            rank=self._rank,
            pid=self._pid,
            generation=self._generation,
            tx_id=tx_id,
            step=step,
            **kw,
        )

    def _rollback_local_swaps(self, tx: _RankTx) -> None:
        for adapter, prev_kbs in reversed(tx.kernel_undos or ()):
            adapter.activate(prev_kbs)
        for _, _, _, rep in reversed(tx.swapped or ()):
            swap.rollback(rep)

    def handle_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        stash_epoch: str = "",
    ) -> RankStepReply:
        try:
            if step == RankStep.SNAPSHOT:
                return self._reply(tx_id, step, record=self._snapshot_fn())

            if step == RankStep.QUIESCE:
                if self._tx is not None and self._tx.tx_id != tx_id:
                    return self._reply(tx_id, step, ok=False, busy=True, error="Another transaction is active")
                self._scheduler.set_live_update_gate(True)
                if not self._scheduler.is_fully_idle():
                    self._scheduler.set_live_update_gate(False)
                    return self._reply(tx_id, step, ok=False, busy=True, error="Rank scheduler is busy")
                self._tx = _RankTx(tx_id=tx_id, phase="quiesced")
                can_stash_fn = getattr(self._scheduler, "can_stash_cuda_graphs", None)
                can_stash = bool(can_stash_fn()) if callable(can_stash_fn) else False
                stashed_ep = str(getattr(self._scheduler, "stashed_graph_epoch", "") or "")
                return self._reply(
                    tx_id,
                    step,
                    record=self._snapshot_fn(),
                    can_stash_graphs=can_stash,
                    stashed_graph_epoch=stashed_ep,
                )

            if step == RankStep.ABORT:
                tx = self._tx
                if tx is not None and tx.tx_id != tx_id:
                    return self._reply(tx_id, step, ok=False, error=f"Cannot abort active tx {tx.tx_id!r} with {tx_id!r}")
                self._tx = None
                try:
                    if tx is not None and not tx.graphs_released:
                        self._rollback_local_swaps(tx)
                finally:
                    self._scheduler.set_live_update_gate(False)
                return self._reply(tx_id, step)

            tx = self._tx
            if tx is None or tx.tx_id != tx_id:
                return self._reply(tx_id, step, ok=False, error=f"Unknown or inactive tx_id {tx_id!r}")

            if step == RankStep.SWAP_AND_FLUSH:
                if tx.phase != "quiesced":
                    return self._reply(tx_id, step, ok=False, error=f"Invalid phase {tx.phase!r} for SWAP_AND_FLUSH")
                if plan is None:
                    return self._reply(tx_id, step, ok=False, error="Missing Plan for SWAP_AND_FLUSH")
                installed_fams = {ad.family for ad in self._kernels}
                for _, req_fam in plan.kernel_families:
                    if req_fam not in installed_fams:
                        return self._reply(tx_id, step, ok=False, error=f"Rank missing KernelAdapter for {req_fam!r}")

                tx.plan = plan
                tx.swapped, tx.kernel_undos, tx.applied_kbs = [], [], []
                raw_sched = getattr(self._scheduler, "scheduler", self._scheduler)
                tx.invariants_before = stages.capture_scheduler_invariants(raw_sched)
                release_graphs = plan.level == Level.MODEL_FORWARD
                if release_graphs:
                    tx.graphs_released = True
                if release_graphs and stash_epoch and callable(getattr(self._scheduler, "stash_cuda_graphs", None)):
                    tx.baseline_sig = stages.stash_before_swap(
                        self._scheduler,
                        epoch=stash_epoch,
                        invalidate_archive=plan.invalidate_graph_archive,
                    )
                else:
                    tx.baseline_sig = stages.teardown_before_swap(
                        self._scheduler,
                        invalidate_archive=plan.invalidate_graph_archive,
                        release_graphs=release_graphs,
                    )

                try:
                    fn_targets: dict[str, list[str]] = {}
                    for fp in plan.functions:
                        if fp.swappable:
                            p_rel, q_name = fp.function.split("::", 1)
                            fn_targets.setdefault(p_rel, []).append(q_name)
                    kernel_py_paths = {p for p, _ in plan.kernel_families if p.endswith(".py")}
                    old_map, new_map = dict(old_files or {}), dict(files or {})
                    for rel, new_s in sorted(new_map.items()):
                        if not rel.endswith(".py") or new_s is None or (rel in kernel_py_paths and rel not in fn_targets):
                            continue
                        old_s = old_map.get(rel)
                        if old_s is None or old_s == new_s:
                            continue
                        mod_obj = self._resolve_mod(rel)
                        if mod_obj is None:
                            continue
                        rep = swap.apply(mod_obj, old_s, new_s)
                        if rep.functions or rep.added_attrs or rep.replaced_attrs:
                            tx.swapped.append((mod_obj, new_s, tuple(fn_targets.get(rel, rep.functions)), rep))

                    prev_all: list[KernelBuild] = []
                    claimed_kbs = 0
                    for adapter in self._kernels:
                        kbs = [kb for kb in kernel_builds if kb.family == adapter.family or (not kb.family and adapter.owns(kb.name))]
                        if kbs:
                            claimed_kbs += len(kbs)
                            prev_kbs = adapter.activate(kbs)
                            tx.kernel_undos.append((adapter, prev_kbs))
                            tx.applied_kbs.append((adapter, kbs))
                            prev_all.extend(prev_kbs)
                    if claimed_kbs != len(kernel_builds) or (plan.kernel_families and not claimed_kbs):
                        raise RuntimeError("Kernel build inventory did not match rank adapters")

                    self._resets.run_resets()
                    if plan.level in (Level.RUNTIME, Level.MODEL_FORWARD):
                        if not self._scheduler.flush_cache():
                            raise RuntimeError("flush_cache returned False during live swap")
                except Exception:
                    if not tx.graphs_released:
                        self._rollback_local_swaps(tx)
                    raise
                tx.phase = "swapped"
                return self._reply(tx_id, step, previous_kernels=tuple(prev_all))

            if step == RankStep.REBUILD_AND_VERIFY:
                if tx.phase != "swapped" or tx.plan is None:
                    return self._reply(tx_id, step, ok=False, error=f"Invalid phase {tx.phase!r} for REBUILD_AND_VERIFY")
                p = tx.plan
                try:
                    if p.level == Level.MODEL_FORWARD:
                        stages.rebuild(self._scheduler, p.rerun, tx.baseline_sig, resets=self._resets)
                    else:
                        mismatches = self._resets.verify_derived()
                        if mismatches:
                            raise RuntimeError(f"Derived scheduler values drifted: {mismatches}")
                        self._scheduler.verify_model_signature(tx.baseline_sig)

                    for mod_obj, new_s, targets, _ in tx.swapped or ():
                        swap.verify(mod_obj, new_s, targets=targets or None)
                    for adapter, kbs in tx.applied_kbs or ():
                        adapter.verify(kbs)
                    raw_sched = getattr(self._scheduler, "scheduler", self._scheduler)
                    stages.verify_scheduler_invariants(
                        tx.invariants_before or {},
                        stages.capture_scheduler_invariants(raw_sched),
                        graph_changed=(p.level == Level.MODEL_FORWARD),
                    )
                    free_b, ref_dg = stages.verify_serving_headroom(raw_sched)
                except WeightCorruptedError as wexc:
                    return self._reply(tx_id, step, ok=False, weights_corrupted=True, error=str(wexc))
                except Exception as exc:
                    corrupted = True
                    try:
                        self._scheduler.verify_model_signature(tx.baseline_sig)
                        corrupted = False
                    except Exception:
                        corrupted = True
                    return self._reply(tx_id, step, ok=False, weights_corrupted=corrupted, error=f"{type(exc).__name__}: {exc}")
                tx.phase = "verified"
                return self._reply(tx_id, step, free_bytes=free_b, refresh_deepgemm=ref_dg)

            if step == RankStep.UNDO:
                if tx.phase != "quiesced":
                    return self._reply(tx_id, step, ok=False, error=f"Invalid phase {tx.phase!r} for UNDO")
                raw_sched = getattr(self._scheduler, "scheduler", self._scheduler)
                tx.invariants_before = stages.capture_scheduler_invariants(raw_sched)
                tx.baseline_sig = self._scheduler.capture_model_signature()
                tx.plan = plan
                try:
                    if stash_epoch:
                        tx.graphs_released = True
                        try:
                            self._scheduler.release_cuda_graphs(evict_stash=False)  # type: ignore[call-arg]
                        except TypeError:
                            self._scheduler.release_cuda_graphs()

                    new_map = dict(files or {})
                    old_map = dict(old_files or {})
                    if self._last_committed_swaps:
                        for mod_obj, _, targets, rep in reversed(self._last_committed_swaps):
                            swap.rollback(rep)
                        for rel, orig_s in sorted(new_map.items()):
                            if rel.endswith(".py") and orig_s is not None:
                                mod_obj = self._resolve_mod(rel)
                                if mod_obj is not None:
                                    swap.verify(mod_obj, orig_s)
                    else:
                        for rel, orig_s in sorted(new_map.items()):
                            cur_s = old_map.get(rel)
                            if not rel.endswith(".py") or orig_s is None or cur_s is None or orig_s == cur_s:
                                continue
                            mod_obj = self._resolve_mod(rel)
                            if mod_obj is not None:
                                rep = swap.apply(mod_obj, cur_s, orig_s)
                                swap.verify(mod_obj, orig_s, targets=rep.functions or None)

                    for adapter in self._kernels:
                        kbs = [kb for kb in kernel_builds if kb.family == adapter.family or (not kb.family and adapter.owns(kb.name))]
                        if kbs:
                            adapter.activate(kbs)
                            adapter.verify(kbs)

                    self._resets.run_resets()
                    if stash_epoch:
                        restored_sig = self._scheduler.restore_stashed_cuda_graphs(stash_epoch)  # type: ignore[attr-defined]
                        self._scheduler.verify_model_signature(restored_sig)
                    else:
                        self._scheduler.verify_model_signature(tx.baseline_sig)

                    if not self._scheduler.flush_cache():
                        raise RuntimeError("flush_cache returned False during UNDO")
                    stages.verify_scheduler_invariants(
                        tx.invariants_before or {},
                        stages.capture_scheduler_invariants(raw_sched),
                        graph_changed=bool(stash_epoch),
                    )
                    free_b, ref_dg = stages.verify_serving_headroom(raw_sched)
                except WeightCorruptedError as wexc:
                    return self._reply(tx_id, step, ok=False, weights_corrupted=True, error=str(wexc))
                except Exception as exc:
                    corrupted = True
                    try:
                        self._scheduler.verify_model_signature(tx.baseline_sig)
                        corrupted = False
                    except Exception:
                        corrupted = True
                    return self._reply(tx_id, step, ok=False, weights_corrupted=corrupted, error=f"{type(exc).__name__}: {exc}")
                self._last_committed_swaps = []
                tx.phase = "verified"
                return self._reply(tx_id, step, free_bytes=free_b, refresh_deepgemm=ref_dg)

            if step == RankStep.FINALIZE:
                if tx.phase != "verified":
                    return self._reply(tx_id, step, ok=False, error=f"Invalid phase {tx.phase!r} for FINALIZE")
                if stash_epoch.startswith("dg_budget:"):
                    stages.refresh_deepgemm_budget(int(stash_epoch.split(":", 1)[1]))
                reenter = bool(tx.plan and tx.plan.reenter_event_loop)
                if tx.swapped is not None:
                    self._last_committed_swaps = list(tx.swapped)
                self._tx = None
                self._scheduler.set_live_update_gate(False)
                if reenter:
                    self._scheduler.request_event_loop_reentry()
                return self._reply(tx_id, step)

            return self._reply(tx_id, step, ok=False, error=f"Unsupported RankStep: {step}")
        except LiveUpdateLoopReentry:
            raise
        except WeightCorruptedError as exc:
            return self._reply(tx_id, step, ok=False, weights_corrupted=True, error=str(exc))
        except Exception as exc:
            return self._reply(tx_id, step, ok=False, error=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Parent-side unified transaction coordinator
# ---------------------------------------------------------------------------


@dataclass
class _Candidate:
    tx_id: str
    base_digest: str
    candidate_digest: str
    weight_producer_digest: str
    forward_digest: str
    patch_bytes: dict[str, Optional[bytes]]
    old_text: dict[str, Optional[str]]
    new_text: dict[str, Optional[str]]
    changes: tuple[FileChange, ...]
    plan: Plan
    loaded_kernels: tuple[str, ...]
    kernel_builds: tuple[KernelBuild, ...]
    staged_view: Optional[SourceTree] = None

    def discard(self) -> None:
        if self.staged_view is not None:
            try:
                self.staged_view.discard_staged()
            except Exception:
                pass
            self.staged_view = None


@dataclass
class _PrevCommit:
    prev_digest: str
    committed_digest: str
    undo_patch: dict[str, Optional[bytes]]
    prev_kernels: tuple[KernelBuild, ...]
    old_text: dict[str, Optional[str]] | None = None
    new_text: dict[str, Optional[str]] | None = None
    level: Level = Level.SWAP_ONLY
    reenter_event_loop: bool = False
    was_live_commit: bool = False
    was_noop_commit: bool = False


class LiveUpdateManager:
    """Parent-process coordinator driving TP ranks across 4 lockstep barriers."""

    def __init__(
        self,
        source_tree: SourceTree,
        supervisor: WorkerSupervisor,
        kernels: Sequence[KernelAdapter] = (),
        backend_certified: bool = False,
        allow_live_runtime: bool = False,
        require_state_guard: bool = False,
    ):
        self._source_tree = source_tree
        self._supervisor = supervisor
        self._kernels = tuple(kernels)
        self._backend_certified = backend_certified
        self._allow_live_runtime = allow_live_runtime
        self._require_state_guard = require_state_guard
        self._lock = threading.RLock()
        self._state = EngineState.SERVING
        self._last_error = ""
        self._updates = 0
        self._cur_digest = source_tree.digest()
        self._cur_weight_digest = source_tree.weight_producer_digest()
        self._cur_forward_digest = source_tree.forward_digest()
        self._launch_digest = self._cur_digest
        self._launch_undo: dict[str, Optional[bytes]] = {}
        self._last_good_digest = self._launch_digest
        self._prev: Optional[_PrevCommit] = None
        self._pending: Optional[_Candidate] = None
        self._active_kernels: dict[str, KernelBuild] = {}
        self._baseline_grants: Optional[dict[str, LiveEntry]] = None

    @property
    def is_unhealthy(self) -> bool:
        """Lock-free health probe for ASGI request admission (avoids event-loop lock inversion)."""
        return self._state == EngineState.UNHEALTHY

    def _refresh_cached_digests(self) -> str:
        self._cur_digest = self._source_tree.digest()
        self._cur_weight_digest = self._source_tree.weight_producer_digest()
        self._cur_forward_digest = self._source_tree.forward_digest()
        return self._cur_digest

    def _clear_pending(self) -> None:
        if self._pending is not None:
            self._pending.discard()
            self._pending = None

    def _enter_unhealthy(self, msg: str) -> None:
        self._state = EngineState.UNHEALTHY
        self._last_error = msg

    def _sanitize_records(self, records: Sequence[StageRecord]) -> list[StageRecord]:
        """Freeze launch-time @live_entry grants so warm restarts cannot self-grant new entries."""
        if self._baseline_grants is None:
            grants: dict[str, LiveEntry] = {}
            for r in records:
                if r.is_rank and r.generation == 0 and r.live_entries is not None:
                    grants.update(r.live_entries)
            if any(r.is_rank and r.live_entries is not None for r in records):
                self._baseline_grants = grants
        if self._baseline_grants is None:
            return list(records)
        out: list[StageRecord] = []
        for r in records:
            if r.is_rank and r.live_entries is not None and r.generation > 0:
                clamped = {k: v for k, v in r.live_entries.items() if self._baseline_grants.get(k) == v}
                if clamped != r.live_entries:
                    r = msgspec.structs.replace(r, live_entries=clamped)
            out.append(r)
        return out

    def status(self) -> LiveUpdateStatus:
        with self._lock:
            return LiveUpdateStatus(
                tree_digest=self._cur_digest,
                enabled=True,
                ready=(self._state == EngineState.SERVING),
                state=self._state,
                weight_digest=self._cur_weight_digest,
                forward_digest=self._cur_forward_digest,
                updates=self._updates,
                rollback_depth=1 if self._prev is not None else 0,
                retained_versions=1 + (1 if self._prev is not None else 0),
                loaded_kernels={k: kb.digest for k, kb in sorted(self._active_kernels.items())},
                last_error=self._last_error,
            )

    def _reply(
        self,
        success: bool,
        *,
        message: str = "",
        error_code: str = "",
        tx_id: str = "",
        graph_action: str = "",
        plan: Optional[Plan] = None,
        capabilities: Optional[dict[str, Any]] = None,
        seconds: Optional[dict[str, float]] = None,
    ) -> LiveUpdateReply:
        st = self.status()
        return LiveUpdateReply(
            success=success,
            message=message,
            tx_id=tx_id,
            error_code=error_code,
            tree_digest=st.tree_digest,
            graph_action=graph_action,
            plan=plan,
            status=st,
            capabilities=capabilities,
            seconds=dict(seconds or {}),
        )

    def capabilities(self, deadline_s: float = 30.0) -> LiveUpdateReply:
        t0 = time.monotonic()
        with self._lock:
            if self._state == EngineState.UNHEALTHY:
                return self._reply(False, error_code="unhealthy", message=self._last_error or "Engine is unhealthy")
            roster = tuple(self._supervisor.expected_processes())
            records = self._sanitize_records(self._supervisor.collect_records(deadline_s=deadline_s))
            caps = build_capabilities(
                records,
                self._source_tree,
                expected_processes=roster,
                backend_certified=self._backend_certified,
                allow_live_runtime=self._allow_live_runtime,
            )
            cap_dict = capabilities_to_dict(caps)
            cap_dict["supported_kernel_families"] = [ad.family for ad in self._kernels if ad.family]
            return self._reply(
                True,
                message="ok",
                capabilities=cap_dict,
                seconds={"capabilities": round(time.monotonic() - t0, 4)},
            )

    def _encode_files(self, files: Mapping[str, Optional[str]]) -> dict[str, Optional[bytes]]:
        out: dict[str, Optional[bytes]] = {}
        for raw_p, content in files.items():
            if content is not None and not isinstance(content, str):
                raise TypeError(f"Expected str or None for {raw_p!r}")
            norm = validate_rel_path(raw_p)
            encoded = None if content is None else content.encode("utf-8")
            if norm in out and out[norm] != encoded:
                raise InvalidSourcePathError(f"Duplicate conflicting path {raw_p!r}")
            out[norm] = encoded
        return out

    def _plan_bytes(
        self,
        patch_bytes: Mapping[str, Optional[bytes]],
        base_digest: str,
        records: Sequence[StageRecord],
        roster: Sequence[tuple[ProcessRole, int, int, int]],
        *,
        build_kernels: bool,
        capability_epoch: str = "",
    ) -> _Candidate:
        records = self._sanitize_records(records)
        cur_digest = self._refresh_cached_digests()
        if base_digest and base_digest != cur_digest:
            raise StaleTreeError(f"base_digest {base_digest!r} != active {cur_digest!r}")

        view = self._source_tree.stage_for_plan(patch_bytes, cur_digest)
        try:
            old_text: dict[str, Optional[str]] = {}
            new_text: dict[str, Optional[str]] = {}
            fchanges: list[FileChange] = []
            for rel, new_b in sorted(patch_bytes.items()):
                old_b = self._source_tree.read_bytes(rel)
                if old_b == new_b:
                    continue
                old_s = None if old_b is None else old_b.decode("utf-8", errors="surrogateescape")
                new_s = None if new_b is None else new_b.decode("utf-8", errors="surrogateescape")
                old_text[rel], new_text[rel] = old_s, new_s
                fchanges.append(FileChange(path=rel, old=old_s, new=new_s))

            w_prod_cur = self._cur_weight_digest
            w_prod_new = view.weight_producer_digest()
            f_cur = self._cur_forward_digest
            f_new = view.forward_digest()

            p = plan_mod.plan(
                fchanges,
                records,
                source_tree=view,
                kernels=self._kernels,
                expected_processes=roster,
                weight_changed=(w_prod_new != w_prod_cur),
                forward_changed=(f_new != f_cur),
                backend_certified=self._backend_certified,
                allow_live_runtime=self._allow_live_runtime,
                base_digest=cur_digest if base_digest else None,
                capability_epoch=capability_epoch or None,
            )

            loaded_kernels = tuple(sorted({k for r in records if r.is_rank for k in r.loaded_kernels}))
            built_kernels: list[KernelBuild] = []
            if build_kernels and p.live_eligible and p.kernel_families:
                by_fam: dict[str, list[str]] = {}
                for kp, fam in p.kernel_families:
                    by_fam.setdefault(fam, []).append(kp)
                needs_disk = any(ad.requires_disk_staging and ad.family in by_fam for ad in self._kernels)
                disk_tree = self._source_tree.stage_bytes(patch_bytes, cur_digest) if needs_disk else None
                try:
                    target_tree = disk_tree if disk_tree is not None else view
                    for ad in self._kernels:
                        fpaths = by_fam.get(ad.family)
                        if fpaths:
                            kbs = ad.prepare(target_tree, fpaths, loaded_kernels)
                            validate_kernel_builds(kbs, allow_baseline=False)
                            built_kernels.extend(kbs)
                finally:
                    if disk_tree is not None:
                        disk_tree.discard_staged()

            return _Candidate(
                tx_id=uuid.uuid4().hex[:16],
                base_digest=cur_digest,
                candidate_digest=view.digest(),
                weight_producer_digest=w_prod_new,
                forward_digest=f_new,
                patch_bytes=dict(patch_bytes),
                old_text=old_text,
                new_text=new_text,
                changes=tuple(fchanges),
                plan=p,
                loaded_kernels=loaded_kernels,
                kernel_builds=tuple(built_kernels),
                staged_view=view,
            )
        except BaseException:
            view.discard_staged()
            raise

    def check(self, files: Mapping[str, Optional[str]], deadline_s: float = 30.0, capability_epoch: str = "") -> LiveUpdateReply:
        t0 = time.monotonic()
        with self._lock:
            if self._state == EngineState.UNHEALTHY:
                return self._reply(False, error_code="unhealthy", message=self._last_error or "Engine is unhealthy")
            try:
                patch = self._encode_files(files)
                roster = tuple(self._supervisor.expected_processes())
                records = self._supervisor.collect_records(deadline_s=deadline_s)
                cand = self._plan_bytes(patch, "", records, roster, build_kernels=False, capability_epoch=capability_epoch)
                p = cand.plan
                cand.discard()
                return self._reply(True, message=p.level.value, plan=p, seconds={"check": round(time.monotonic() - t0, 4)})
            except InvalidSourcePathError as exc:
                return self._reply(False, error_code="invalid_path", message=str(exc))
            except Exception as exc:
                return self._reply(False, error_code="check_failed", message=str(exc))

    def prepare(
        self,
        files: Mapping[str, Optional[str]],
        base_digest: str,
        deadline_s: float = 120.0,
        capability_epoch: str = "",
    ) -> LiveUpdateReply:
        t0 = time.monotonic()
        with self._lock:
            if self._state == EngineState.UNHEALTHY:
                return self._reply(False, error_code="unhealthy", message=self._last_error or "Engine is unhealthy")
            if not base_digest:
                return self._reply(False, error_code="missing_base_digest", message="prepare requires base_digest")
            prev_state = self._state
            self._state = EngineState.PREPARING
            try:
                patch = self._encode_files(files)
                roster = tuple(self._supervisor.expected_processes())
                records = self._supervisor.collect_records(deadline_s=min(30.0, deadline_s))
                cand = self._plan_bytes(patch, base_digest, records, roster, build_kernels=True, capability_epoch=capability_epoch)
                if not cand.plan.live_eligible:
                    p = cand.plan
                    cand.discard()
                    self._state = prev_state
                    return self._reply(
                        False,
                        error_code="restart_required",
                        message=f"Edit requires '{p.level.value}' (not live-swappable)",
                        plan=p,
                        seconds={"prepare": round(time.monotonic() - t0, 4)},
                    )
                self._clear_pending()
                self._pending = cand
                self._state = prev_state
                return self._reply(
                    True,
                    tx_id=cand.tx_id,
                    message=cand.plan.level.value,
                    plan=cand.plan,
                    seconds={"prepare": round(time.monotonic() - t0, 4)},
                )
            except StaleTreeError as exc:
                self._state = prev_state
                return self._reply(False, error_code="stale_base_digest", message=str(exc))
            except InvalidSourcePathError as exc:
                self._state = prev_state
                return self._reply(False, error_code="invalid_path", message=str(exc))
            except Exception as exc:
                self._state = prev_state
                return self._reply(False, error_code="prepare_failed", message=str(exc))

    def _expected_ranks(self) -> list[tuple[int, int, int]]:
        roster = self._supervisor.expected_processes()
        ranks = sorted((rk, pid, gen) for role, rk, pid, gen in roster if role == ProcessRole.RANK)
        if not ranks or [r[0] for r in ranks] != list(range(len(ranks))):
            raise RuntimeError(f"Invalid expected TP rank roster: {ranks}")
        return ranks

    def _quorum_step(
        self,
        tx_id: str,
        step: RankStep,
        deadline: float,
        *,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        stash_epoch: str = "",
    ) -> list[RankStepReply]:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Deadline expired before {step.value}")
        exp_ranks = self._expected_ranks()
        extra_kw = {"stash_epoch": stash_epoch} if stash_epoch else {}
        replies = self._supervisor.run_rank_step(
            tx_id=tx_id,
            step=step,
            old_files=old_files,
            files=files,
            plan=plan,
            kernel_builds=kernel_builds,
            deadline_s=rem,
            **extra_kw,  # type: ignore[call-arg]
        )
        by_rk = {r.rank: r for r in replies}
        if len(by_rk) != len(exp_ranks):
            raise RuntimeError(f"Rank quorum mismatch on {step.value}: got {len(by_rk)}, expected {len(exp_ranks)}")
        ordered: list[RankStepReply] = []
        for rk, pid, gen in exp_ranks:
            rep = by_rk.get(rk)
            if rep is None or rep.tx_id != tx_id or rep.step != step or rep.pid != pid or rep.generation != gen:
                raise RuntimeError(f"Rank[{rk}] identity/step mismatch on {step.value}: {rep}")
            ordered.append(rep)
        return ordered

    def _abort_quiesced(self, tx_id: str, deadline: float) -> bool:
        try:
            abort_dl = max(deadline, time.monotonic() + 3.0)
            reps = self._quorum_step(tx_id, RankStep.ABORT, abort_dl)
            return all(r.ok for r in reps)
        except Exception:
            return False

    def _abort_or_unhealthy(
        self,
        tx_id: str,
        deadline: float,
        *,
        error_code: str,
        message: str,
        plan: Optional[Plan] = None,
        seconds: Optional[dict[str, float]] = None,
    ) -> LiveUpdateReply:
        if self._abort_quiesced(tx_id, deadline):
            self._state = EngineState.SERVING
            return self._reply(False, tx_id=tx_id, error_code=error_code, message=message, plan=plan, seconds=seconds)
        msg = f"{message}; ABORT failed to reopen rank gates"
        self._enter_unhealthy(msg)
        return self._reply(False, tx_id=tx_id, error_code="unhealthy", message=msg, plan=plan, seconds=seconds)

    def _record_commit_history(
        self,
        *,
        before_digest: str,
        after_digest: str,
        undo_bytes: dict[str, Optional[bytes]],
        prev_kernels: tuple[KernelBuild, ...],
        applied_kernels: Sequence[KernelBuild],
        is_rollback: bool,
        old_text: Optional[dict[str, Optional[str]]] = None,
        new_text: Optional[dict[str, Optional[str]]] = None,
        level: Level = Level.SWAP_ONLY,
        reenter_event_loop: bool = False,
        was_live_commit: bool = False,
        was_noop_commit: bool = False,
    ) -> None:
        for rel, orig_b in undo_bytes.items():
            if rel not in self._launch_undo:
                self._launch_undo[rel] = orig_b
        for kb in applied_kernels:
            if kb.is_baseline:
                self._active_kernels.pop(kb.name, None)
            else:
                self._active_kernels[kb.name] = kb
        if is_rollback:
            self._prev = None
            self._updates = max(0, self._updates - 1)
        else:
            if self._prev is not None and self._prev.prev_kernels:
                for ad in self._kernels:
                    ad.release([kb for kb in self._prev.prev_kernels if kb.family == ad.family])
            self._prev = _PrevCommit(
                prev_digest=before_digest,
                committed_digest=after_digest,
                undo_patch=undo_bytes,
                prev_kernels=prev_kernels,
                old_text=dict(old_text) if old_text is not None else None,
                new_text=dict(new_text) if new_text is not None else None,
                level=level,
                reenter_event_loop=reenter_event_loop,
                was_live_commit=was_live_commit,
                was_noop_commit=was_noop_commit,
            )
            self._updates += 1
        self._last_good_digest = after_digest
        self._last_error = ""

    def _recover_to_last_good(
        self,
        *,
        undo_to_last_good: Optional[Mapping[str, Optional[bytes]]],
        reload_weights: bool,
        deadline: float,
        reason: str,
    ) -> LiveUpdateReply:
        self._state = EngineState.RESTARTING
        try:
            if undo_to_last_good:
                self._source_tree.write_bytes(undo_to_last_good)
            cur_digest = self._refresh_cached_digests()
            rem = max(5.0, deadline - time.monotonic())
            self._supervisor.warm_restart(
                tree_digest=cur_digest,
                weight_digest=self._cur_weight_digest,
                forward_digest=self._cur_forward_digest,
                reload_weights=reload_weights,
                invalidate_graph_archive=True,
                active_kernels=(),
                deadline_s=rem,
            )
            self._active_kernels.clear()
            self._prev = None
            self._updates = 0
            self._last_good_digest = cur_digest
            self._state = EngineState.SERVING
            self._last_error = reason
            return self._reply(
                False,
                error_code="recovered_via_warm_restart",
                message=f"{reason}; recovered via warm_restart (reload_weights={reload_weights})",
            )
        except Exception as rec_exc:
            msg = f"{reason}; warm_restart recovery failed: {rec_exc}"
            self._enter_unhealthy(msg)
            return self._reply(False, error_code="unhealthy", message=msg)

    def _execute_candidate(
        self,
        cand: _Candidate,
        *,
        deadline: float,
        allow_fallback: bool,
        is_rollback: bool,
        capability_epoch: str = "",
    ) -> LiveUpdateReply:
        t0 = time.monotonic()
        secs: dict[str, float] = {}
        tx_id = cand.tx_id
        self._state = EngineState.UPDATING

        # 1. QUIESCE all TP ranks and gather fresh quiesced StageRecords in 1 RPC
        tq = time.monotonic()
        try:
            q_reps = self._quorum_step(tx_id, RankStep.QUIESCE, deadline)
        except Exception as exc:
            return self._abort_or_unhealthy(tx_id, deadline, error_code="quiesce_failed", message=str(exc))
        secs["quiesce"] = round(time.monotonic() - tq, 4)

        if any(not r.ok for r in q_reps):
            busy = any(r.busy for r in q_reps)
            err = "; ".join(f"rank[{r.rank}]: {r.error}" for r in q_reps if not r.ok)
            return self._abort_or_unhealthy(tx_id, deadline, error_code="busy" if busy else "quiesce_failed", message=err, seconds=secs)

        # Re-validate obligations against post-quiesce rank records + parent/detok/daemon records
        try:
            roster = tuple(self._supervisor.expected_processes())
            rem_rec = max(0.5, min(15.0, deadline - time.monotonic()))
            all_recs = self._supervisor.collect_records(deadline_s=rem_rec)
            non_ranks = [r for r in all_recs if not r.is_rank]
            fresh_records = [*non_ranks, *(r.record for r in q_reps if r.record is not None)]
            fresh_cand = self._plan_bytes(
                cand.patch_bytes, cand.base_digest, fresh_records, roster, build_kernels=False, capability_epoch=capability_epoch
            )
            fresh_plan = fresh_cand.plan
            fresh_loaded = fresh_cand.loaded_kernels
            fresh_cand.discard()
        except Exception as exc:
            return self._abort_or_unhealthy(tx_id, deadline, error_code="recheck_failed", message=str(exc), seconds=secs)

        decision = evaluate_apply_policy(fresh_plan, allow_fallback=allow_fallback)
        if decision.action == "restart":
            return self._execute_warm_restart(
                patch_bytes=cand.patch_bytes,
                base_digest=cand.base_digest,
                reload_weights=fresh_plan.reload_weights,
                invalidate_archive=fresh_plan.invalidate_graph_archive,
                plan_out=fresh_plan,
                deadline=deadline,
                t0=t0,
                already_quiesced_tx=tx_id,
            )
        if decision.action != "live":
            return self._abort_or_unhealthy(
                tx_id,
                deadline,
                error_code=decision.action,
                message=f"Live swap refused ({decision.action}; level='{fresh_plan.level.value}')",
                plan=fresh_plan,
                seconds=secs,
            )

        if cand.kernel_builds and fresh_loaded != cand.loaded_kernels:
            return self._abort_or_unhealthy(
                tx_id,
                deadline,
                error_code="stale_prepare",
                message="Loaded kernel specializations changed after prepare; re-run prepare",
                plan=fresh_plan,
                seconds=secs,
            )

        # No-op SWAP_ONLY fast path (comments / whitespace / docstrings only)
        if (
            fresh_plan.level == Level.SWAP_ONLY
            and not fresh_plan.functions
            and not fresh_plan.kernel_families
            and not fresh_plan.reenter_event_loop
        ):
            try:
                undo_bytes = self._source_tree.write_bytes(cand.patch_bytes, cand.base_digest)
                after_digest = self._refresh_cached_digests()
            except SourceRollbackFailedError as exc:
                self._abort_quiesced(tx_id, deadline)
                self._enter_unhealthy(str(exc))
                return self._reply(False, tx_id=tx_id, error_code="unhealthy", message=str(exc))
            except Exception as exc:
                return self._abort_or_unhealthy(tx_id, deadline, error_code="write_failed", message=str(exc))

            if not self._abort_quiesced(tx_id, deadline):
                return self._recover_to_last_good(
                    undo_to_last_good=undo_bytes, reload_weights=False, deadline=deadline, reason="ABORT failed after SWAP_ONLY write"
                )
            self._record_commit_history(
                before_digest=cand.base_digest,
                after_digest=after_digest,
                undo_bytes=undo_bytes,
                prev_kernels=(),
                applied_kernels=(),
                is_rollback=is_rollback,
                level=Level.SWAP_ONLY,
                was_live_commit=True,
                was_noop_commit=True,
            )
            self._state = EngineState.SERVING
            secs["total"] = round(time.monotonic() - t0, 4)
            return self._reply(
                True, tx_id=tx_id, message=fresh_plan.level.value, graph_action="noop", plan=fresh_plan, seconds=secs
            )

        # Publish candidate bytes to engine SourceTree BEFORE SWAP_AND_FLUSH
        try:
            undo_bytes = self._source_tree.write_bytes(cand.patch_bytes, cand.base_digest)
            self._refresh_cached_digests()
        except SourceRollbackFailedError as exc:
            self._abort_quiesced(tx_id, deadline)
            self._enter_unhealthy(str(exc))
            return self._reply(False, tx_id=tx_id, error_code="unhealthy", message=str(exc))
        except Exception as exc:
            return self._abort_or_unhealthy(tx_id, deadline, error_code="write_failed", message=str(exc))

        destructive = fresh_plan.level == Level.MODEL_FORWARD
        use_stash = (
            destructive
            and not is_rollback
            and not fresh_plan.rebuild_backends
            and all(r.can_stash_graphs for r in q_reps)
        )
        stash_epoch = cand.base_digest if use_stash else ""

        # 2. Barrier SWAP_AND_FLUSH
        tsw = time.monotonic()
        try:
            sw_reps = self._quorum_step(
                tx_id,
                RankStep.SWAP_AND_FLUSH,
                deadline,
                old_files=cand.old_text,
                files=cand.new_text,
                plan=fresh_plan,
                kernel_builds=cand.kernel_builds,
                stash_epoch=stash_epoch,
            )
        except Exception as exc:
            if not destructive:
                try:
                    self._source_tree.write_bytes(undo_bytes)
                    self._refresh_cached_digests()
                    if self._abort_quiesced(tx_id, deadline):
                        self._state = EngineState.SERVING
                        return self._reply(False, tx_id=tx_id, error_code="swap_failed", message=str(exc), plan=fresh_plan)
                except Exception:
                    pass
            return self._recover_to_last_good(
                undo_to_last_good=undo_bytes, reload_weights=destructive, deadline=deadline, reason=f"SWAP_AND_FLUSH transport failed: {exc}"
            )
        secs["swap"] = round(time.monotonic() - tsw, 4)

        if any(not r.ok for r in sw_reps):
            err = "; ".join(f"rank[{r.rank}]: {r.error}" for r in sw_reps if not r.ok)
            w_corrupt = any(r.weights_corrupted for r in sw_reps)
            if not destructive and not w_corrupt:
                try:
                    self._source_tree.write_bytes(undo_bytes)
                    self._refresh_cached_digests()
                    if self._abort_quiesced(tx_id, deadline):
                        self._state = EngineState.SERVING
                        return self._reply(False, tx_id=tx_id, error_code="swap_failed", message=err, plan=fresh_plan, seconds=secs)
                except Exception:
                    pass
            return self._recover_to_last_good(
                undo_to_last_good=undo_bytes, reload_weights=w_corrupt, deadline=deadline, reason=f"SWAP_AND_FLUSH failed ({err})"
            )

        prev_kernels = sw_reps[0].previous_kernels if sw_reps else ()

        # 3. Barrier REBUILD_AND_VERIFY (entered ONLY after every rank succeeded SWAP_AND_FLUSH)
        trb = time.monotonic()
        try:
            rb_reps = self._quorum_step(tx_id, RankStep.REBUILD_AND_VERIFY, deadline)
        except Exception as exc:
            return self._recover_to_last_good(
                undo_to_last_good=undo_bytes, reload_weights=True, deadline=deadline, reason=f"REBUILD_AND_VERIFY transport failed: {exc}"
            )
        secs["rebuild"] = round(time.monotonic() - trb, 4)

        if any(not r.ok for r in rb_reps):
            err = "; ".join(f"rank[{r.rank}]: {r.error}" for r in rb_reps if not r.ok)
            w_corrupt = any(r.weights_corrupted for r in rb_reps)
            return self._recover_to_last_good(
                undo_to_last_good=undo_bytes, reload_weights=w_corrupt, deadline=deadline, reason=f"REBUILD_AND_VERIFY failed ({err})"
            )

        # 4. Barrier FINALIZE (unanimously refreshes DeepGEMM MoE budget when active)
        dg_tok = (
            f"dg_budget:{min(r.free_bytes for r in rb_reps)}"
            if rb_reps and all(r.refresh_deepgemm and r.free_bytes > 0 for r in rb_reps)
            else ""
        )
        tfin = time.monotonic()
        try:
            fin_reps = self._quorum_step(tx_id, RankStep.FINALIZE, deadline, stash_epoch=dg_tok)
            if any(not r.ok for r in fin_reps):
                raise RuntimeError("; ".join(f"rank[{r.rank}]: {r.error}" for r in fin_reps if not r.ok))
        except Exception as exc:
            return self._recover_to_last_good(
                undo_to_last_good=undo_bytes, reload_weights=False, deadline=deadline, reason=f"FINALIZE failed: {exc}"
            )
        secs["finalize"] = round(time.monotonic() - tfin, 4)

        after_digest = self._refresh_cached_digests()
        self._record_commit_history(
            before_digest=cand.base_digest,
            after_digest=after_digest,
            undo_bytes=undo_bytes,
            prev_kernels=prev_kernels,
            applied_kernels=cand.kernel_builds,
            is_rollback=is_rollback,
            old_text=cand.old_text,
            new_text=cand.new_text,
            level=fresh_plan.level,
            reenter_event_loop=fresh_plan.reenter_event_loop,
            was_live_commit=True,
            was_noop_commit=False,
        )
        self._state = EngineState.SERVING
        secs["total"] = round(time.monotonic() - t0, 4)
        g_action = "recapture" if destructive else "keep"
        return self._reply(
            True, tx_id=tx_id, message=fresh_plan.level.value, graph_action=g_action, plan=fresh_plan, seconds=secs
        )

    def commit(
        self,
        base_digest: str,
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        *,
        allow_fallback: bool = False,
        capability_epoch: str = "",
    ) -> LiveUpdateReply:
        deadline = time.monotonic() + deadline_s
        with self._lock:
            if self._state == EngineState.UNHEALTHY:
                return self._reply(False, error_code="unhealthy", message=self._last_error or "Engine is unhealthy")
            if not base_digest:
                return self._reply(False, error_code="missing_base_digest", message="commit requires base_digest")

            cand: Optional[_Candidate] = None
            if tx_id:
                if self._pending is None or self._pending.tx_id != tx_id:
                    return self._reply(False, error_code="unknown_tx_id", message=f"Unknown prepared tx_id {tx_id!r}")
                if self._pending.base_digest != base_digest or self._refresh_cached_digests() != base_digest:
                    self._clear_pending()
                    return self._reply(False, error_code="stale_base_digest", message="Active tree changed since prepare")
                cand = self._pending
                self._pending = None
            else:
                if files is None:
                    return self._reply(False, error_code="missing_files", message="commit requires tx_id or files")
                self._clear_pending()
                try:
                    patch = self._encode_files(files)
                    roster = tuple(self._supervisor.expected_processes())
                    records = self._supervisor.collect_records(deadline_s=min(30.0, deadline_s))
                    cand = self._plan_bytes(patch, base_digest, records, roster, build_kernels=True, capability_epoch=capability_epoch)
                except StaleTreeError as exc:
                    return self._reply(False, error_code="stale_base_digest", message=str(exc))
                except InvalidSourcePathError as exc:
                    return self._reply(False, error_code="invalid_path", message=str(exc))
                except Exception as exc:
                    return self._reply(False, error_code="plan_failed", message=str(exc))

            try:
                return self._execute_candidate(
                    cand, deadline=deadline, allow_fallback=allow_fallback, is_rollback=False, capability_epoch=capability_epoch
                )
            finally:
                cand.discard()

    def _try_fast_undo(self, prev: _PrevCommit, cur_digest: str, deadline: float) -> Optional[LiveUpdateReply]:
        """Attempt 0-recompile / 0-recapture FAST_UNDO; returns None if full recapture rollback is needed."""
        t0 = time.monotonic()
        secs: dict[str, float] = {}
        tx_id = uuid.uuid4().hex[:16]
        self._state = EngineState.UPDATING

        tq = time.monotonic()
        try:
            q_reps = self._quorum_step(tx_id, RankStep.QUIESCE, deadline)
        except Exception as exc:
            return self._abort_or_unhealthy(tx_id, deadline, error_code="quiesce_failed", message=str(exc))
        secs["quiesce"] = round(time.monotonic() - tq, 4)

        if any(not r.ok for r in q_reps):
            busy = any(r.busy for r in q_reps)
            err = "; ".join(f"rank[{r.rank}]: {r.error}" for r in q_reps if not r.ok)
            return self._abort_or_unhealthy(tx_id, deadline, error_code="busy" if busy else "quiesce_failed", message=err, seconds=secs)

        if prev.was_noop_commit:
            try:
                redo_bytes = self._source_tree.write_bytes(prev.undo_patch, cur_digest)
                after_digest = self._refresh_cached_digests()
                if after_digest != prev.prev_digest:
                    self._source_tree.write_bytes(redo_bytes)
                    self._refresh_cached_digests()
                    return self._abort_or_unhealthy(tx_id, deadline, error_code="rollback_digest_mismatch", message="Rollback digest mismatch")
            except SourceRollbackFailedError as exc:
                self._abort_quiesced(tx_id, deadline)
                self._enter_unhealthy(str(exc))
                return self._reply(False, tx_id=tx_id, error_code="unhealthy", message=str(exc))
            except Exception as exc:
                return self._abort_or_unhealthy(tx_id, deadline, error_code="write_failed", message=str(exc))
            if not self._abort_quiesced(tx_id, deadline):
                return self._recover_to_last_good(undo_to_last_good=None, reload_weights=False, deadline=deadline, reason="ABORT failed after noop undo")
            self._prev = None
            self._updates = max(0, self._updates - 1)
            self._last_good_digest = after_digest
            self._state = EngineState.SERVING
            secs["total"] = round(time.monotonic() - t0, 4)
            return self._reply(True, tx_id=tx_id, message=prev.level.value, graph_action="noop", seconds=secs)

        can_restore_stash = (
            prev.level == Level.MODEL_FORWARD
            and bool(prev.prev_digest)
            and all(r.stashed_graph_epoch == prev.prev_digest for r in q_reps)
        )
        if prev.level == Level.MODEL_FORWARD and not can_restore_stash:
            # Unanimous fallback to full recapture rollback when any rank lacks the stashed epoch
            if not self._abort_quiesced(tx_id, deadline):
                self._enter_unhealthy("ABORT failed before recapture rollback fallback")
                return self._reply(False, tx_id=tx_id, error_code="unhealthy", message=self._last_error)
            self._state = EngineState.SERVING
            return None

        try:
            redo_bytes = self._source_tree.write_bytes(prev.undo_patch, cur_digest)
            after_digest = self._refresh_cached_digests()
            if after_digest != prev.prev_digest:
                self._source_tree.write_bytes(redo_bytes)
                self._refresh_cached_digests()
                return self._abort_or_unhealthy(tx_id, deadline, error_code="rollback_digest_mismatch", message="Rollback digest mismatch")
        except SourceRollbackFailedError as exc:
            self._abort_quiesced(tx_id, deadline)
            self._enter_unhealthy(str(exc))
            return self._reply(False, tx_id=tx_id, error_code="unhealthy", message=str(exc))
        except Exception as exc:
            return self._abort_or_unhealthy(tx_id, deadline, error_code="write_failed", message=str(exc))

        undo_plan = Plan(level=prev.level, reenter_event_loop=prev.reenter_event_loop)
        tu = time.monotonic()
        try:
            u_reps = self._quorum_step(
                tx_id,
                RankStep.UNDO,
                deadline,
                old_files=prev.new_text,
                files=prev.old_text,
                plan=undo_plan,
                kernel_builds=prev.prev_kernels,
                stash_epoch=(prev.prev_digest if can_restore_stash else ""),
            )
        except Exception as exc:
            return self._recover_to_last_good(
                undo_to_last_good=None, reload_weights=can_restore_stash, deadline=deadline, reason=f"UNDO transport failed: {exc}"
            )
        secs["undo"] = round(time.monotonic() - tu, 4)

        if any(not r.ok for r in u_reps):
            err = "; ".join(f"rank[{r.rank}]: {r.error}" for r in u_reps if not r.ok)
            w_corrupt = any(r.weights_corrupted for r in u_reps)
            return self._recover_to_last_good(
                undo_to_last_good=None, reload_weights=w_corrupt, deadline=deadline, reason=f"UNDO failed ({err})"
            )

        dg_tok = (
            f"dg_budget:{min(r.free_bytes for r in u_reps)}"
            if u_reps and all(r.refresh_deepgemm and r.free_bytes > 0 for r in u_reps)
            else ""
        )
        tfin = time.monotonic()
        try:
            fin_reps = self._quorum_step(tx_id, RankStep.FINALIZE, deadline, stash_epoch=dg_tok)
            if any(not r.ok for r in fin_reps):
                raise RuntimeError("; ".join(f"rank[{r.rank}]: {r.error}" for r in fin_reps if not r.ok))
        except Exception as exc:
            return self._recover_to_last_good(
                undo_to_last_good=None, reload_weights=False, deadline=deadline, reason=f"UNDO FINALIZE failed: {exc}"
            )
        secs["finalize"] = round(time.monotonic() - tfin, 4)

        for kb in prev.prev_kernels:
            if kb.is_baseline:
                self._active_kernels.pop(kb.name, None)
            else:
                self._active_kernels[kb.name] = kb
        self._prev = None
        self._updates = max(0, self._updates - 1)
        self._last_good_digest = after_digest
        self._last_error = ""
        self._state = EngineState.SERVING
        secs["total"] = round(time.monotonic() - t0, 4)
        return self._reply(
            True,
            tx_id=tx_id,
            message=prev.level.value,
            graph_action=("restore" if can_restore_stash else "undo"),
            plan=undo_plan,
            seconds=secs,
        )

    def rollback(self, tx_id: str = "", base_digest: str = "", deadline_s: float = 120.0) -> LiveUpdateReply:
        deadline = time.monotonic() + deadline_s
        with self._lock:
            if self._state == EngineState.UNHEALTHY:
                return self._reply(False, error_code="unhealthy", message=self._last_error or "Engine is unhealthy")
            if tx_id:
                if self._pending is None or self._pending.tx_id != tx_id:
                    return self._reply(False, error_code="unknown_tx_id", message=f"Unknown pending tx_id {tx_id!r}")
                self._clear_pending()
                return self._reply(True, tx_id=tx_id, message="discarded pending update")

            if self._prev is None:
                return self._reply(False, error_code="no_rollback_history", message="No committed update available to roll back")
            prev = self._prev
            cur_digest = self._refresh_cached_digests()
            if cur_digest != prev.committed_digest or (base_digest and base_digest != cur_digest):
                return self._reply(
                    False,
                    error_code="stale_base_digest",
                    message=f"Active tree {cur_digest!r} does not match committed {prev.committed_digest!r}",
                )

            self._clear_pending()
            if prev.was_live_commit:
                fast_rep = self._try_fast_undo(prev, cur_digest, deadline)
                if fast_rep is not None:
                    return fast_rep
            try:
                roster = tuple(self._supervisor.expected_processes())
                records = self._supervisor.collect_records(deadline_s=min(30.0, deadline_s))
                need_build = not bool(prev.prev_kernels)
                cand = self._plan_bytes(prev.undo_patch, cur_digest, records, roster, build_kernels=need_build)
                if prev.prev_kernels:
                    cand.kernel_builds = prev.prev_kernels
                if cand.candidate_digest != prev.prev_digest:
                    cand.discard()
                    return self._reply(False, error_code="rollback_digest_mismatch", message="Rollback candidate did not match previous digest")
            except Exception as exc:
                return self._reply(False, error_code="rollback_plan_failed", message=str(exc))

            try:
                if cand.plan.live_eligible:
                    return self._execute_candidate(cand, deadline=deadline, allow_fallback=False, is_rollback=True)
                dec = evaluate_apply_policy(cand.plan, allow_fallback=True)
                if dec.action != "restart":
                    return self._reply(False, error_code=dec.action, message=f"Rollback refused ({dec.action})", plan=cand.plan)
                return self._execute_warm_restart(
                    patch_bytes=prev.undo_patch,
                    base_digest=cur_digest,
                    reload_weights=cand.plan.reload_weights,
                    invalidate_archive=True,
                    plan_out=cand.plan,
                    deadline=deadline,
                    t0=time.monotonic(),
                    clear_prev=True,
                )
            finally:
                cand.discard()

    def _execute_warm_restart(
        self,
        *,
        patch_bytes: Optional[Mapping[str, Optional[bytes]]],
        base_digest: str,
        reload_weights: bool,
        invalidate_archive: bool,
        plan_out: Optional[Plan],
        deadline: float,
        t0: float,
        clear_prev: bool = False,
        already_quiesced_tx: str = "",
    ) -> LiveUpdateReply:
        q_tx = already_quiesced_tx
        if not q_tx and self._state == EngineState.SERVING:
            q_tx = uuid.uuid4().hex[:16]
            try:
                q_reps = self._quorum_step(q_tx, RankStep.QUIESCE, min(deadline, time.monotonic() + 10.0))
            except Exception as exc:
                return self._abort_or_unhealthy(q_tx, deadline, error_code="quiesce_failed", message=str(exc), plan=plan_out)
            if any(not r.ok for r in q_reps):
                busy = any(r.busy for r in q_reps)
                err = "; ".join(f"rank[{r.rank}]: {r.error}" for r in q_reps if not r.ok)
                return self._abort_or_unhealthy(
                    q_tx, deadline, error_code="busy" if busy else "quiesce_failed", message=err, plan=plan_out
                )

        self._state = EngineState.RESTARTING
        undo_bytes: Optional[dict[str, Optional[bytes]]] = None
        try:
            if patch_bytes:
                undo_bytes = self._source_tree.write_bytes(patch_bytes, base_digest or None)
                for rel, orig_b in undo_bytes.items():
                    if rel not in self._launch_undo:
                        self._launch_undo[rel] = orig_b
            cur_digest = self._refresh_cached_digests()
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Deadline expired before warm_restart")
            self._supervisor.warm_restart(
                tree_digest=cur_digest,
                weight_digest=self._cur_weight_digest,
                forward_digest=self._cur_forward_digest,
                reload_weights=reload_weights,
                invalidate_graph_archive=invalidate_archive,
                active_kernels=(),
                deadline_s=rem,
            )
            for ad in self._kernels:
                if self._prev and self._prev.prev_kernels:
                    ad.release(self._prev.prev_kernels)
            self._active_kernels.clear()
            self._updates = 0
            if clear_prev or undo_bytes is None:
                self._prev = None
            else:
                self._prev = _PrevCommit(
                    prev_digest=base_digest or cur_digest,
                    committed_digest=cur_digest,
                    undo_patch=undo_bytes,
                    prev_kernels=(),
                )
            self._last_good_digest = cur_digest
            self._last_error = ""
            self._state = EngineState.SERVING
            return self._reply(
                True,
                message="warm restart",
                plan=plan_out,
                seconds={"restart": round(time.monotonic() - t0, 4)},
            )
        except Exception as exc:
            if getattr(exc, "preflight_only", False):
                try:
                    if undo_bytes is not None:
                        self._source_tree.write_bytes(undo_bytes)
                        self._refresh_cached_digests()
                    if q_tx:
                        return self._abort_or_unhealthy(
                            q_tx, deadline, error_code="restart_preflight_failed", message=str(exc), plan=plan_out
                        )
                    self._state = EngineState.SERVING
                    return self._reply(False, error_code="restart_preflight_failed", message=str(exc), plan=plan_out)
                except Exception:
                    pass
            msg = f"Warm restart failed: {exc}"
            self._enter_unhealthy(msg)
            return self._reply(False, error_code="unhealthy", message=msg, plan=plan_out)

    def restart(
        self,
        base_digest: str = "",
        target_digest: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
    ) -> LiveUpdateReply:
        t0 = time.monotonic()
        deadline = t0 + deadline_s
        with self._lock:
            self._clear_pending()
            if target_digest and files is not None:
                return self._reply(False, error_code="conflicting_inputs", message="Specify either target_digest or files, not both")
            cur_digest = self._refresh_cached_digests()
            if base_digest and base_digest != cur_digest:
                return self._reply(False, error_code="stale_base_digest", message=f"base_digest {base_digest!r} != {cur_digest!r}")

            patch_bytes: Optional[dict[str, Optional[bytes]]] = None
            plan_out: Optional[Plan] = None
            reload_w = force_reload_weights
            inv_arch = True

            if target_digest:
                if target_digest == cur_digest:
                    patch_bytes = None
                elif target_digest == self._launch_digest:
                    patch_bytes = dict(self._launch_undo)
                elif self._prev is not None and target_digest == self._prev.prev_digest:
                    patch_bytes = dict(self._prev.undo_patch)
                else:
                    return self._reply(False, error_code="unknown_target_digest", message=f"Unknown target_digest {target_digest!r}")

            if files is not None:
                try:
                    patch_bytes = self._encode_files(files)
                except InvalidSourcePathError as exc:
                    return self._reply(False, error_code="invalid_path", message=str(exc))

            if patch_bytes:
                try:
                    roster = tuple(self._supervisor.expected_processes())
                    records = self._supervisor.collect_records(deadline_s=min(20.0, deadline_s))
                    cand = self._plan_bytes(patch_bytes, cur_digest, records, roster, build_kernels=False)
                    plan_out = cand.plan
                    cand_target = cand.candidate_digest
                    cand.discard()
                except Exception as exc:
                    return self._reply(False, error_code="restart_plan_failed", message=str(exc))
                if target_digest and cand_target != target_digest:
                    return self._reply(False, error_code="target_digest_mismatch", message="Target restore patch did not match target_digest")
                dec = evaluate_apply_policy(plan_out, allow_fallback=True)
                if dec.action not in ("restart", "live"):
                    return self._reply(
                        False,
                        error_code=dec.action,
                        message=f"Restart candidate refused ({dec.action}; level='{plan_out.level.value}')",
                        plan=plan_out,
                    )
                reload_w = reload_w or plan_out.reload_weights
                inv_arch = plan_out.invalidate_graph_archive

            return self._execute_warm_restart(
                patch_bytes=patch_bytes,
                base_digest=cur_digest,
                reload_weights=reload_w,
                invalidate_archive=inv_arch,
                plan_out=plan_out,
                deadline=deadline,
                t0=t0,
                clear_prev=bool(target_digest),
            )

    def execute(
        self,
        phase: Phase,
        base_digest: str = "",
        target_digest: str = "",
        tx_id: str = "",
        files: Optional[Mapping[str, Optional[str]]] = None,
        deadline_s: float = 120.0,
        force_reload_weights: bool = False,
        allow_fallback: bool = False,
        capability_epoch: str = "",
    ) -> LiveUpdateReply:
        if phase == Phase.STATUS:
            return self._reply(True, message=self._state.value)
        if phase == Phase.CAPABILITIES:
            return self.capabilities(deadline_s=deadline_s)
        if phase == Phase.CHECK:
            return self.check(files or {}, deadline_s=deadline_s, capability_epoch=capability_epoch)
        if phase == Phase.PREPARE:
            return self.prepare(files or {}, base_digest=base_digest, deadline_s=deadline_s, capability_epoch=capability_epoch)
        if phase == Phase.COMMIT:
            return self.commit(
                base_digest=base_digest,
                tx_id=tx_id,
                files=files,
                deadline_s=deadline_s,
                allow_fallback=allow_fallback,
                capability_epoch=capability_epoch,
            )
        if phase == Phase.ROLLBACK:
            return self.rollback(tx_id=tx_id, base_digest=base_digest, deadline_s=deadline_s)
        if phase == Phase.RESTART:
            return self.restart(
                base_digest=base_digest,
                target_digest=target_digest,
                files=files,
                deadline_s=deadline_s,
                force_reload_weights=force_reload_weights,
            )
        return self._reply(False, error_code="unsupported_phase", message=f"Unsupported phase: {phase}")


# ---------------------------------------------------------------------------
# Strict wire helpers (no loose truthy string coercion!)
# ---------------------------------------------------------------------------


def handle_scheduler_live_update_step(
    updater: Optional[RankUpdater],
    recv_req: Any,
    tp_rank: int = 0,
    all_gather: Optional[Callable[[Any], list[Any]]] = None,
) -> Any:
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    tx_id = getattr(recv_req, "tx_id", "")
    raw_step = getattr(recv_req, "step", "")
    try:
        step = RankStep(raw_step)
        if updater is None:
            rep = RankStepReply(
                rank=tp_rank, pid=0, generation=0, tx_id=tx_id,
                step=step, ok=False, error="RankUpdater not initialized",
            )
        else:
            plan_obj = (
                msgspec.convert(recv_req.plan_payload, Plan)
                if getattr(recv_req, "plan_payload", None) is not None
                else None
            )
            kbs = tuple(
                msgspec.convert(item, KernelBuild)
                for item in (getattr(recv_req, "kernel_builds_payload", None) or ())
            )
            rep = updater.handle_step(
                tx_id=tx_id,
                step=step,
                old_files=getattr(recv_req, "old_files", None),
                files=getattr(recv_req, "files", None),
                plan=plan_obj,
                kernel_builds=kbs,
                stash_epoch=str(getattr(recv_req, "stash_epoch", "") or ""),
            )
        rep_dict = msgspec.to_builtins(rep)
    except Exception as exc:
        rep_dict = {
            "rank": tp_rank, "pid": 0, "generation": 0, "tx_id": tx_id,
            "step": RankStep.ABORT.value, "ok": False, "error": f"{type(exc).__name__}: {exc}",
        }

    gathered = all_gather(rep_dict) if all_gather is not None else [rep_dict]
    if tp_rank == 0:
        return LiveUpdateWorkerReqOutput(replies=list(gathered))
    return None


def decode_rank_step_replies(wire_outputs: Sequence[Any]) -> list[RankStepReply]:
    """Strictly decode RankStepReply structs; rejects missing/coerced fields or illegal flag combos."""
    if len(wire_outputs) != 1:
        raise RuntimeError(f"Expected 1 aggregated worker output, got {len(wire_outputs)}")
    raw_list = getattr(wire_outputs[0], "replies", None)
    if not isinstance(raw_list, list) or not raw_list:
        raise RuntimeError("Empty or invalid LiveUpdateWorkerReqOutput.replies")
    decoded: list[RankStepReply] = []
    seen_ranks: set[int] = set()
    for raw in raw_list:
        if not isinstance(raw, dict) or "ok" not in raw:
            raise RuntimeError(f"Missing required 'ok' in RankStepReply payload: {raw!r}")
        for bfield in ("ok", "busy", "weights_corrupted", "can_stash_graphs", "refresh_deepgemm"):
            if bfield in raw and type(raw[bfield]) is not bool:
                raise RuntimeError(f"Non-boolean {bfield}={raw[bfield]!r} in RankStepReply")
        for ifield in ("rank", "pid", "generation"):
            if ifield not in raw or type(raw[ifield]) is not int:
                raise RuntimeError(f"Missing or non-int {ifield} in RankStepReply: {raw!r}")
        rep = msgspec.convert(raw, RankStepReply, strict=False)
        if rep.ok and (rep.busy or rep.weights_corrupted):
            raise RuntimeError(f"Contradictory RankStepReply flags: {rep}")
        if rep.rank in seen_ranks:
            raise RuntimeError(f"Duplicate rank {rep.rank} in RankStepReply list")
        seen_ranks.add(rep.rank)
        decoded.append(rep)
    decoded.sort(key=lambda r: r.rank)
    if [r.rank for r in decoded] != list(range(len(decoded))):
        raise RuntimeError(f"Non-contiguous rank IDs in replies: {[r.rank for r in decoded]}")
    return decoded


def format_live_update_reply(reply: LiveUpdateReply) -> Any:
    from sglang.srt.managers.io_struct import LiveUpdateReqOutput

    p = reply.plan
    return LiveUpdateReqOutput(
        success=reply.success,
        message=reply.message,
        tx_id=reply.tx_id,
        error_code=reply.error_code,
        tree_digest=reply.tree_digest,
        level=p.level.value if p is not None else "",
        graph_action=reply.graph_action,
        reload_weights=p.reload_weights if p is not None else False,
        invalidate_graph_archive=p.invalidate_graph_archive if p is not None else False,
        diagnostics=msgspec.to_builtins(list(p.diagnostics)) if p is not None else [],
        plan=msgspec.to_builtins(p) if p is not None else None,
        status=msgspec.to_builtins(reply.status) if reply.status is not None else None,
        capabilities=reply.capabilities,
        seconds=dict(reply.seconds),
    )
