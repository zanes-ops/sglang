# SPDX-License-Identifier: Apache-2.0
"""Parent-process coordinator and rank-local executor for live updates (#55337)."""

from __future__ import annotations

import math
import threading
import time
import uuid
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import msgspec

from sglang.srt.live_update.differ import CodeDiffer
from sglang.srt.live_update.kernels import (
    KernelUpdateAdapter,
    validate_prepared_kernel_builds,
)
from sglang.srt.live_update.plan import build_update_plan
from sglang.srt.live_update.schema import (
    ArchiveGraphAction,
    EngineUpdateState,
    KernelBuildArtifact,
    LiveGraphAction,
    LiveUpdatePhase,
    LiveUpdateStatus,
    PreparedCandidate,
    ProcessAction,
    ProcessIdentity,
    ProcessRole,
    ProcessStageReport,
    SourceDiff,
    StartupStage,
    UpdatePlan,
    WeightAction,
    WhenBusyPolicy,
    WorkerStep,
    WorkerStepReply,
)
from sglang.srt.live_update.source_tree import (
    SourceTreeStore,
    StaleBaseDigestError,
    validate_candidate_files,
)
from sglang.srt.live_update.stages import (
    BackendLiveCapabilities,
    BusyEngineError,
    LiveUpdateEventLoopRestart,
    ResetHookRegistry,
    StageRebuilder,
    WeightStorageCorruptedError,
)
from sglang.srt.live_update.swap import CodeSwapper, SwapUndoHandle


class TransactionResult(msgspec.Struct, frozen=True, kw_only=True):
    """Structured outcome of any live-update control phase."""

    success: bool
    phase: LiveUpdatePhase
    tree_digest: str
    tx_id: str = ""
    error_code: str = ""
    plan: Optional[UpdatePlan] = None
    status: Optional[LiveUpdateStatus] = None
    seconds: Dict[str, float] = {}
    message: str = ""


class _DeadlineBudget:
    """Monotonic deadline tracker shared across all steps of one transaction."""

    def __init__(self, deadline_s: float) -> None:
        if not math.isfinite(deadline_s) or deadline_s <= 0.0:
            raise ValueError(
                f"deadline_s must be a positive finite number, got {deadline_s!r}"
            )
        self._start = time.monotonic()
        self._deadline_at = self._start + deadline_s

    def elapsed(self) -> float:
        return round(time.monotonic() - self._start, 4)

    def remaining(self, *, floor_s: float = 0.0) -> float:
        rem = self._deadline_at - time.monotonic()
        if rem <= 0.0:
            if floor_s > 0.0:
                return floor_s
            raise TimeoutError("live update transaction deadline exceeded")
        return rem


class WorkerControlTransport(ABC):
    """Parent-process control channel to TP rank schedulers and detokenizer."""

    @abstractmethod
    def expected_participants(self) -> Sequence[ProcessIdentity]:
        """Return every live process (HTTP, Detokenizer, all TP ranks, optional Daemon)."""

    @abstractmethod
    def local_http_report(self) -> ProcessStageReport:
        """Snapshot the HTTP / TokenizerManager parent process's own stage report."""

    @abstractmethod
    def collect_worker_reports(self, *, deadline_s: float) -> List[ProcessStageReport]:
        """Collect stage reports from Detokenizer, all TP ranks, and optional WeightDaemon."""

    @abstractmethod
    def run_rank_step(
        self,
        *,
        tx_id: str,
        step: WorkerStep,
        diff: Optional[SourceDiff] = None,
        files: Optional[Mapping[str, bytes]] = None,
        kernel_builds: Optional[Mapping[str, KernelBuildArtifact]] = None,
        kernel_targets: Sequence[str] = (),
        live_graph_action: LiveGraphAction = LiveGraphAction.KEEP,
        archive_graph_action: ArchiveGraphAction = ArchiveGraphAction.KEEP,
        stages_to_rerun: Sequence[StartupStage] = (),
        when_busy: WhenBusyPolicy = WhenBusyPolicy.REFUSE,
        deadline_s: float = 120.0,
    ) -> List[WorkerStepReply]:
        """Broadcast ``step`` to every TP rank in lockstep and return one reply per rank."""


class SupervisorRecovery(ABC):
    """Parent-process lifecycle hook that respawns workers while HTTP stays up."""

    @abstractmethod
    def warm_restart(
        self,
        *,
        candidate_digest: str,
        candidate_weight_digest: str,
        candidate_forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        deadline_s: float,
    ) -> None:
        """Respawn TP ranks + Detokenizer on ``candidate_digest`` (#55337 Part 2)."""

    @abstractmethod
    def recover_previous_tree(
        self,
        *,
        previous_digest: str,
        reload_weights: bool,
        deadline_s: float,
        active_kernel_builds: Optional[Mapping[str, KernelBuildArtifact]] = None,
    ) -> None:
        """Respawn workers on ``previous_digest`` (and re-bind ``active_kernel_builds``)."""


class _RankTxContext:
    def __init__(self, tx_id: str) -> None:
        self.tx_id: str = tx_id
        self.phase_state: str = "quiesced"
        self.pre_sig: bytes = b""
        self.pre_refs: object = None
        self.swap_handle: Optional[SwapUndoHandle] = None
        self.kernel_undo: object = None


class RankLiveUpdateExecutor:
    """Rank-local worker executor hosted inside each TP ``Scheduler`` process."""

    def __init__(
        self,
        *,
        identity: ProcessIdentity,
        swapper: CodeSwapper,
        rebuilder: StageRebuilder,
        kernels: KernelUpdateAdapter,
        report_provider: Optional[Callable[[], ProcessStageReport]] = None,
        reset_registry: Optional[ResetHookRegistry] = None,
    ) -> None:
        self._identity = identity
        self._swapper = swapper
        self._rebuilder = rebuilder
        self._kernels = kernels
        self._report_provider = report_provider
        self._reset_registry = (
            reset_registry if reset_registry is not None else ResetHookRegistry()
        )
        self._tx: Optional[_RankTxContext] = None
        self._last_finalized_tx: str = ""

    @property
    def reset_registry(self) -> ResetHookRegistry:
        return self._reset_registry

    def _current_report(self) -> ProcessStageReport:
        if self._report_provider is not None:
            return self._report_provider()
        return ProcessStageReport(identity=self._identity, coverage_complete=False)

    def execute_step(
        self,
        *,
        tx_id: str,
        step: WorkerStep,
        diff: Optional[SourceDiff] = None,
        files: Optional[Mapping[str, bytes]] = None,
        kernel_builds: Optional[Mapping[str, KernelBuildArtifact]] = None,
        kernel_targets: Sequence[str] = (),
        live_graph_action: LiveGraphAction = LiveGraphAction.KEEP,
        archive_graph_action: ArchiveGraphAction = ArchiveGraphAction.KEEP,
        stages_to_rerun: Sequence[StartupStage] = (),
        when_busy: WhenBusyPolicy = WhenBusyPolicy.REFUSE,
        deadline_s: float = 120.0,
    ) -> WorkerStepReply:
        """Execute one rank-local step without crashing Scheduler (propagates loop bounce)."""
        file_map: Mapping[str, bytes] = files if files is not None else {}
        k_map: Mapping[str, KernelBuildArtifact] = (
            kernel_builds if kernel_builds is not None else {}
        )
        try:
            if step == WorkerStep.REPORT_STAGES:
                return WorkerStepReply(
                    identity=self._identity,
                    tx_id=tx_id,
                    step=step,
                    ok=True,
                    report=self._current_report(),
                )
            if step == WorkerStep.QUIESCE_PRE_RELEASE:
                return self._step_quiesce(
                    tx_id=tx_id,
                    diff=diff,
                    kernel_targets=kernel_targets,
                    when_busy=when_busy,
                    deadline_s=deadline_s,
                )
            if step == WorkerStep.ABORT_PRE_RELEASE:
                return self._step_abort_pre_release(tx_id=tx_id)
            if step == WorkerStep.TEARDOWN_AND_SWAP:
                return self._step_teardown_and_swap(
                    tx_id=tx_id,
                    diff=diff,
                    files=file_map,
                    kernel_builds=k_map,
                    live_graph_action=live_graph_action,
                    archive_graph_action=archive_graph_action,
                    stages_to_rerun=stages_to_rerun,
                )
            if step == WorkerStep.REBUILD_AND_VERIFY:
                return self._step_rebuild_and_verify(
                    tx_id=tx_id,
                    stages_to_rerun=stages_to_rerun,
                )
            if step == WorkerStep.COMMIT_FINALIZE:
                return self._step_commit_finalize(tx_id=tx_id)
            if step == WorkerStep.LOCAL_UNDO:
                return self._step_local_undo(tx_id=tx_id)
            return WorkerStepReply(
                identity=self._identity,
                tx_id=tx_id,
                step=step,
                ok=False,
                error=f"Unsupported worker step: {step}",
            )
        except LiveUpdateEventLoopRestart:
            raise
        except BusyEngineError as exc:
            return WorkerStepReply(
                identity=self._identity,
                tx_id=tx_id,
                step=step,
                ok=False,
                busy_refused=True,
                error=str(exc),
            )
        except WeightStorageCorruptedError as exc:
            return WorkerStepReply(
                identity=self._identity,
                tx_id=tx_id,
                step=step,
                ok=False,
                weights_corrupted=True,
                error=str(exc),
            )
        except Exception as exc:
            return WorkerStepReply(
                identity=self._identity,
                tx_id=tx_id,
                step=step,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _require_tx_state(self, tx_id: str, expected_state: str) -> _RankTxContext:
        ctx = self._tx
        if ctx is None or ctx.tx_id != tx_id:
            raise RuntimeError(f"No active rank transaction for tx_id={tx_id!r}")
        if ctx.phase_state != expected_state:
            raise RuntimeError(
                f"Invalid step order for tx_id={tx_id!r}: state={ctx.phase_state!r}, expected={expected_state!r}"
            )
        return ctx

    def _step_quiesce(
        self,
        *,
        tx_id: str,
        diff: Optional[SourceDiff],
        kernel_targets: Sequence[str],
        when_busy: WhenBusyPolicy,
        deadline_s: float,
    ) -> WorkerStepReply:
        if self._tx is not None:
            raise RuntimeError(
                f"Rank already holds active tx_id={self._tx.tx_id!r} (state={self._tx.phase_state!r})"
            )
        self._rebuilder.quiesce_and_sync_streams(
            when_busy=when_busy, deadline_s=deadline_s
        )
        try:
            if diff is not None and diff.has_python_edits:
                self._swapper.check_preconditions(diff)
            snap_kernels = (
                self._kernels.snapshot_active_builds(kernel_targets)
                if kernel_targets
                else {}
            )
            ctx = _RankTxContext(tx_id)
            ctx.pre_sig = self._rebuilder.capture_model_signature()
            ctx.pre_refs = self._rebuilder.snapshot_replaceable_refs()
            self._tx = ctx
        except Exception:
            self._rebuilder.resume_ingress()
            self._tx = None
            raise
        return WorkerStepReply(
            identity=self._identity,
            tx_id=tx_id,
            step=WorkerStep.QUIESCE_PRE_RELEASE,
            ok=True,
            report=self._current_report(),
            active_kernels=snap_kernels,
        )

    def _step_abort_pre_release(self, *, tx_id: str) -> WorkerStepReply:
        if self._tx is not None and self._tx.tx_id != tx_id:
            raise RuntimeError(
                f"Cannot abort tx_id={tx_id!r}; rank holds {self._tx.tx_id!r}"
            )
        if self._tx is not None and self._tx.phase_state != "quiesced":
            raise RuntimeError(
                f"Cannot abort pre-release after state={self._tx.phase_state!r}"
            )
        self._tx = None
        self._rebuilder.resume_ingress()
        return WorkerStepReply(
            identity=self._identity,
            tx_id=tx_id,
            step=WorkerStep.ABORT_PRE_RELEASE,
            ok=True,
        )

    def _step_teardown_and_swap(
        self,
        *,
        tx_id: str,
        diff: Optional[SourceDiff],
        files: Mapping[str, bytes],
        kernel_builds: Mapping[str, KernelBuildArtifact],
        live_graph_action: LiveGraphAction,
        archive_graph_action: ArchiveGraphAction,
        stages_to_rerun: Sequence[StartupStage],
    ) -> WorkerStepReply:
        ctx = self._require_tx_state(tx_id, "quiesced")
        ctx.phase_state = "tearing_down"
        if archive_graph_action == ArchiveGraphAction.INVALIDATE:
            self._rebuilder.invalidate_saved_graph_archive()
        if live_graph_action == LiveGraphAction.RECAPTURE_ALL:
            self._rebuilder.release_all_graphs_and_hooks(stages=stages_to_rerun)

        has_code_swap = diff is not None and (
            diff.function_edits or diff.added_functions or diff.import_edits
        )
        if has_code_swap and diff is not None:
            ctx.swap_handle = self._swapper.apply(diff=diff, new_files=files)
            self._swapper.verify_loaded_code(diff=diff, new_files=files)
        if kernel_builds:
            ctx.kernel_undo = self._kernels.activate_builds(kernel_builds)
            self._kernels.verify_active_builds(kernel_builds)

        # Run all rank-local resets and KV invalidation BEFORE any rank enters collectives!
        self._reset_registry.run_reset_hooks()
        if (
            live_graph_action == LiveGraphAction.RECAPTURE_ALL
            or bool(stages_to_rerun)
            or bool(kernel_builds)
        ):
            self._rebuilder.flush_kv_cache()

        ctx.phase_state = "swapped"
        return WorkerStepReply(
            identity=self._identity,
            tx_id=tx_id,
            step=WorkerStep.TEARDOWN_AND_SWAP,
            ok=True,
        )

    def _step_rebuild_and_verify(
        self,
        *,
        tx_id: str,
        stages_to_rerun: Sequence[StartupStage],
    ) -> WorkerStepReply:
        ctx = self._require_tx_state(tx_id, "swapped")
        ctx.phase_state = "rebuilding"
        forward_stages = [s for s in stages_to_rerun if s != StartupStage.SERVE]
        if forward_stages:
            self._rebuilder.rerun_stages(forward_stages)
        self._rebuilder.verify_post_rebuild(
            pre_signature=ctx.pre_sig,
            pre_refs=ctx.pre_refs,
            stages=stages_to_rerun,
        )
        derived_errs = self._reset_registry.verify_derived_checks()
        if derived_errs:
            raise RuntimeError("Derived check mismatch: " + "; ".join(derived_errs))
        ctx.phase_state = "rebuilt"
        return WorkerStepReply(
            identity=self._identity,
            tx_id=tx_id,
            step=WorkerStep.REBUILD_AND_VERIFY,
            ok=True,
        )

    def _step_commit_finalize(self, *, tx_id: str) -> WorkerStepReply:
        if self._tx is None and self._last_finalized_tx == tx_id:
            return WorkerStepReply(
                identity=self._identity,
                tx_id=tx_id,
                step=WorkerStep.COMMIT_FINALIZE,
                ok=True,
            )
        self._require_tx_state(tx_id, "rebuilt")
        self._tx = None
        self._last_finalized_tx = tx_id
        self._rebuilder.resume_ingress()
        return WorkerStepReply(
            identity=self._identity,
            tx_id=tx_id,
            step=WorkerStep.COMMIT_FINALIZE,
            ok=True,
        )

    def _step_local_undo(self, *, tx_id: str) -> WorkerStepReply:
        ctx = self._tx
        errs: List[str] = []
        if ctx is not None and ctx.tx_id == tx_id:
            if ctx.kernel_undo is not None:
                try:
                    self._kernels.rollback_builds(ctx.kernel_undo)
                except Exception as exc:
                    errs.append(f"kernel_rollback: {exc}")
            if ctx.swap_handle is not None:
                try:
                    self._swapper.rollback(ctx.swap_handle)
                except Exception as exc:
                    errs.append(f"swap_rollback: {exc}")
            self._tx = None
        return WorkerStepReply(
            identity=self._identity,
            tx_id=tx_id,
            step=WorkerStep.LOCAL_UNDO,
            ok=not errs,
            error="; ".join(errs) if errs else None,
        )


class _CommittedRevision(msgspec.Struct, frozen=True, kw_only=True):
    previous_digest: str
    head_digest: str
    previous_kernel_snapshot: Dict[str, KernelBuildArtifact] = {}
    activated_targets: Tuple[str, ...] = ()


class _PreparedBundle(msgspec.Struct, frozen=True, kw_only=True):
    candidate: PreparedCandidate
    diff: SourceDiff
    files: Dict[str, bytes]
    deleted_files: Tuple[str, ...]


class LiveUpdateCoordinator:
    """Surviving parent-process coordinator hosted alongside ``TokenizerManager``."""

    def __init__(
        self,
        *,
        source_tree: SourceTreeStore,
        differ: CodeDiffer,
        transport: WorkerControlTransport,
        kernels: KernelUpdateAdapter,
        supervisor: SupervisorRecovery,
        backend_capabilities: Optional[BackendLiveCapabilities] = None,
    ) -> None:
        self._source_tree = source_tree
        self._differ = differ
        self._transport = transport
        self._kernels = kernels
        self._supervisor = supervisor
        self._backend_capabilities = backend_capabilities

        self._tx_lock = threading.Lock()
        self._state: EngineUpdateState = EngineUpdateState.SERVING
        self._last_good_digest: str = source_tree.active_digest()
        self._weights_tainted: bool = False
        self._prepared: Optional[_PreparedBundle] = None
        self._history: List[_CommittedRevision] = []
        self._updates_applied: int = 0
        self._active_kernel_artifacts: Dict[str, KernelBuildArtifact] = {}
        self._last_plan: Optional[UpdatePlan] = None
        self._last_error: Optional[str] = None

    def status(self) -> LiveUpdateStatus:
        active = self._source_tree.active_digest()
        return LiveUpdateStatus(
            enabled=True,
            ready=True,
            state=self._state,
            tree_digest=active,
            weight_code_digest=self._source_tree.compute_weight_code_digest(),
            forward_code_digest=self._source_tree.compute_forward_code_digest(),
            updates_applied=self._updates_applied,
            loaded_kernel_builds={
                k: v.binary_sha256
                for k, v in self._active_kernel_artifacts.items()
                if not v.is_baseline
            },
            last_plan=self._last_plan,
            last_error=self._last_error,
        )

    def _safe_status(self) -> Tuple[str, LiveUpdateStatus]:
        try:
            st = self.status()
            return st.tree_digest, st
        except Exception:
            fallback = LiveUpdateStatus(
                enabled=True,
                ready=True,
                state=self._state,
                tree_digest=self._last_good_digest,
                updates_applied=self._updates_applied,
                last_plan=self._last_plan,
                last_error=self._last_error,
            )
            return self._last_good_digest, fallback

    def execute(
        self,
        *,
        phase: LiveUpdatePhase,
        base_digest: str = "",
        target_digest: str = "",
        tx_id: str = "",
        files: Optional[Mapping[str, bytes]] = None,
        deleted_files: Sequence[str] = (),
        when_busy: WhenBusyPolicy = WhenBusyPolicy.REFUSE,
        deadline_s: float = 120.0,
    ) -> TransactionResult:
        """Serialize control operations under ``_tx_lock`` with an outer failsafe."""
        if phase == LiveUpdatePhase.STATUS:
            digest, st = self._safe_status()
            return TransactionResult(
                success=True,
                phase=phase,
                tree_digest=digest,
                status=st,
                message=self._state.value,
            )

        try:
            budget = _DeadlineBudget(deadline_s)
        except Exception as exc:
            return self._fail(phase, str(exc), tx_id=tx_id)

        if not self._tx_lock.acquire(blocking=False):
            return self._fail(
                phase,
                f"another update is in progress ({self._state.value})",
                tx_id=tx_id,
            )

        prior_state = self._state
        file_map: Mapping[str, bytes] = files if files is not None else {}
        try:
            if self._state == EngineUpdateState.UNHEALTHY and phase not in (
                LiveUpdatePhase.RESTART,
                LiveUpdatePhase.CHECK,
            ):
                return self._fail(
                    phase,
                    f"engine is UNHEALTHY ({self._last_error}); invoke phase='restart' first",
                    tx_id=tx_id,
                )
            if phase == LiveUpdatePhase.CHECK:
                return self._run_check(
                    base_digest=base_digest,
                    files=file_map,
                    deleted_files=deleted_files,
                    budget=budget,
                )
            if phase == LiveUpdatePhase.PREPARE:
                return self._run_prepare(
                    base_digest=base_digest,
                    files=file_map,
                    deleted_files=deleted_files,
                    budget=budget,
                )
            if phase == LiveUpdatePhase.COMMIT:
                return self._run_commit(
                    base_digest=base_digest,
                    tx_id=tx_id,
                    files=file_map,
                    deleted_files=deleted_files,
                    when_busy=when_busy,
                    budget=budget,
                )
            if phase == LiveUpdatePhase.ROLLBACK:
                return self._run_rollback(
                    base_digest=base_digest, when_busy=when_busy, budget=budget
                )
            if phase == LiveUpdatePhase.RESTART:
                return self._run_restart(
                    base_digest=base_digest,
                    target_digest=target_digest,
                    files=file_map,
                    deleted_files=deleted_files,
                    budget=budget,
                )
            return self._fail(phase, f"Unknown phase: {phase}")
        except Exception as exc:
            if self._state == EngineUpdateState.PREPARING:
                self._state = prior_state
            elif self._state in (
                EngineUpdateState.UPDATING,
                EngineUpdateState.RESTARTING,
            ):
                self._state = EngineUpdateState.UNHEALTHY
            return self._fail(phase, f"{type(exc).__name__}: {exc}", tx_id=tx_id)
        finally:
            self._tx_lock.release()

    def _fail(
        self,
        phase: LiveUpdatePhase,
        message: str,
        *,
        tx_id: str = "",
        error_code: str = "",
        plan: Optional[UpdatePlan] = None,
        seconds: Optional[Dict[str, float]] = None,
    ) -> TransactionResult:
        self._last_error = message
        digest, st = self._safe_status()
        return TransactionResult(
            success=False,
            phase=phase,
            tx_id=tx_id,
            error_code=error_code,
            tree_digest=digest,
            plan=plan,
            status=st,
            seconds=seconds or {},
            message=message,
        )

    def _sorted_participants(self) -> Tuple[ProcessIdentity, ...]:
        return tuple(
            sorted(
                self._transport.expected_participants(),
                key=lambda p: (p.role.value, p.rank, p.pid, p.generation),
            )
        )

    @staticmethod
    def _ranks_from_participants(
        participants: Sequence[ProcessIdentity],
    ) -> Tuple[ProcessIdentity, ...]:
        ranks = tuple(p for p in participants if p.role == ProcessRole.SCHEDULER_RANK)
        if not ranks:
            raise RuntimeError("no scheduler_rank participants configured")
        return ranks

    def _call_rank_step_quorum(
        self,
        *,
        expected_ranks: Sequence[ProcessIdentity],
        tx_id: str,
        step: WorkerStep,
        budget: _DeadlineBudget,
        floor_s: float = 0.0,
        destructive: bool = False,
        diff: Optional[SourceDiff] = None,
        files: Optional[Mapping[str, bytes]] = None,
        kernel_builds: Optional[Mapping[str, KernelBuildArtifact]] = None,
        kernel_targets: Sequence[str] = (),
        live_graph_action: LiveGraphAction = LiveGraphAction.KEEP,
        archive_graph_action: ArchiveGraphAction = ArchiveGraphAction.KEEP,
        stages_to_rerun: Sequence[StartupStage] = (),
        when_busy: WhenBusyPolicy = WhenBusyPolicy.REFUSE,
    ) -> Tuple[bool, List[WorkerStepReply], str]:
        if not expected_ranks:
            return False, [], "expected_ranks must not be empty"
        try:
            replies = list(
                self._transport.run_rank_step(
                    tx_id=tx_id,
                    step=step,
                    diff=diff,
                    files=files if files is not None else {},
                    kernel_builds=kernel_builds if kernel_builds is not None else {},
                    kernel_targets=kernel_targets,
                    live_graph_action=live_graph_action,
                    archive_graph_action=archive_graph_action,
                    stages_to_rerun=stages_to_rerun,
                    when_busy=when_busy,
                    deadline_s=budget.remaining(floor_s=floor_s),
                )
            )
        except Exception as exc:
            if destructive:
                self._weights_tainted = True
            return (
                False,
                [],
                f"{step.value} transport error: {type(exc).__name__}: {exc}",
            )

        if any(r.weights_corrupted for r in replies):
            self._weights_tainted = True

        if len(replies) != len(expected_ranks) or {r.identity for r in replies} != set(
            expected_ranks
        ):
            if destructive:
                self._weights_tainted = True
            return (
                False,
                replies,
                f"{step.value} quorum/identity mismatch: expected {list(expected_ranks)}, got {[r.identity for r in replies]}",
            )
        for rep in replies:
            if rep.tx_id != tx_id or rep.step != step:
                if destructive:
                    self._weights_tainted = True
                return (
                    False,
                    replies,
                    f"{step.value} reply envelope mismatch: ({rep.tx_id!r}, {rep.step!r})",
                )
        failed = [r for r in replies if not r.ok]
        if failed:
            err = "; ".join(
                f"rank {r.identity.rank}: {r.error or 'failed'}" for r in failed
            )
            return False, replies, err
        return True, replies, ""

    def _gather_all_reports(
        self, *, budget: _DeadlineBudget
    ) -> List[ProcessStageReport]:
        return [
            self._transport.local_http_report(),
            *self._transport.collect_worker_reports(deadline_s=budget.remaining()),
        ]

    def _plan_from_staged(
        self,
        *,
        base_digest: str,
        cand_digest: str,
        staging_id: str,
        clean_files: Dict[str, bytes],
        clean_deleted: Tuple[str, ...],
        reports: Sequence[ProcessStageReport],
        expected_participants: Sequence[ProcessIdentity],
    ) -> Tuple[SourceDiff, UpdatePlan, str, str]:
        touched = tuple(sorted(set(clean_files) | set(clean_deleted)))
        old_files = self._source_tree.read_revision_files(base_digest, touched)
        diff = self._differ.diff(
            base_digest=base_digest,
            candidate_digest=cand_digest,
            old_files=old_files,
            new_files=clean_files,
            deleted_files=clean_deleted,
        )
        active_w = self._source_tree.compute_weight_code_digest()
        cand_w = self._source_tree.compute_weight_code_digest(staging_id=staging_id)
        active_f = self._source_tree.compute_forward_code_digest()
        cand_f = self._source_tree.compute_forward_code_digest(staging_id=staging_id)

        k_targets: Tuple[str, ...] = ()
        unmapped: Tuple[str, ...] = ()
        rebind = False
        if diff.native_edits:
            k_targets, unmapped, rebind = self._kernels.resolve_affected_targets(
                diff.native_edits
            )

        # V1 holds SERVE-stage runtime edits at WARM_RESTART until Part 5 rank loop-reentry receipts land.
        plan = build_update_plan(
            diff=diff,
            reports=reports,
            expected_participants=expected_participants,
            active_weight_digest=active_w,
            candidate_weight_digest=cand_w,
            active_forward_digest=active_f,
            candidate_forward_digest=cand_f,
            kernel_targets=k_targets,
            unmapped_native_files=unmapped,
            rebind_backends_for_kernels=rebind,
            backend_capabilities=self._backend_capabilities,
            allow_live_runtime=False,
            event_loop_handoff_ready=False,
        )
        return diff, plan, cand_w, cand_f

    def _stage_and_plan(
        self,
        *,
        base_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
        budget: _DeadlineBudget,
    ) -> Tuple[
        str,
        str,
        Dict[str, bytes],
        Tuple[str, ...],
        SourceDiff,
        UpdatePlan,
        str,
        str,
        Tuple[ProcessIdentity, ...],
    ]:
        clean_files, clean_deleted = validate_candidate_files(
            dict(files), deleted_files=deleted_files
        )
        cand_digest, staging_id = self._source_tree.stage_candidate(
            base_digest=base_digest,
            files=clean_files,
            deleted_files=clean_deleted,
        )
        try:
            participants = self._sorted_participants()
            self._ranks_from_participants(participants)
            reports = self._gather_all_reports(budget=budget)
            diff, plan, cand_w, cand_f = self._plan_from_staged(
                base_digest=base_digest,
                cand_digest=cand_digest,
                staging_id=staging_id,
                clean_files=clean_files,
                clean_deleted=clean_deleted,
                reports=reports,
                expected_participants=participants,
            )
            return (
                staging_id,
                cand_digest,
                clean_files,
                clean_deleted,
                diff,
                plan,
                cand_w,
                cand_f,
                participants,
            )
        except Exception:
            self._source_tree.discard_staged(staging_id=staging_id)
            raise

    def _discard_prepared(self) -> None:
        if self._prepared is not None:
            self._source_tree.discard_staged(
                staging_id=self._prepared.candidate.staging_id
            )
            self._prepared = None

    def _discard_bundle(self, bundle: _PreparedBundle) -> None:
        if self._prepared is bundle:
            self._prepared = None
        self._source_tree.discard_staged(staging_id=bundle.candidate.staging_id)

    def _run_check(
        self,
        *,
        base_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        try:
            staging_id, _, _, _, _, plan, _, _, _ = self._stage_and_plan(
                base_digest=base_digest,
                files=files,
                deleted_files=deleted_files,
                budget=budget,
            )
            self._source_tree.discard_staged(staging_id=staging_id)
            self._last_plan = plan
            return TransactionResult(
                success=True,
                phase=LiveUpdatePhase.CHECK,
                tree_digest=self._source_tree.active_digest(),
                plan=plan,
                status=self.status(),
                seconds={"check": budget.elapsed()},
                message=plan.process_action.value,
            )
        except Exception as exc:
            return self._fail(
                LiveUpdatePhase.CHECK, str(exc), seconds={"check": budget.elapsed()}
            )

    def _run_prepare(
        self,
        *,
        base_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        self._discard_prepared()
        staging_id: Optional[str] = None
        try:
            (
                staging_id,
                cand_digest,
                clean_files,
                clean_deleted,
                diff,
                plan,
                cand_w,
                cand_f,
                participants,
            ) = self._stage_and_plan(
                base_digest=base_digest,
                files=files,
                deleted_files=deleted_files,
                budget=budget,
            )
            self._last_plan = plan
            if plan.process_action in (
                ProcessAction.WARM_RESTART,
                ProcessAction.FULL_RESTART,
            ):
                self._source_tree.discard_staged(staging_id=staging_id)
                return TransactionResult(
                    success=True,
                    phase=LiveUpdatePhase.PREPARE,
                    tx_id="",
                    tree_digest=self._source_tree.active_digest(),
                    plan=plan,
                    status=self.status(),
                    seconds={"prepare": budget.elapsed()},
                    message=f"plan requires {plan.process_action.value}",
                )

            minted_tx = uuid.uuid4().hex[:12]
            self._state = EngineUpdateState.PREPARING
            builds: Dict[str, KernelBuildArtifact] = {}
            if plan.kernel_targets:
                raw_builds = self._kernels.prepare_builds(
                    staging_id=staging_id,
                    targets=plan.kernel_targets,
                    deadline_s=budget.remaining(),
                )
                builds = dict(raw_builds)
                validate_prepared_kernel_builds(
                    plan.kernel_targets, builds, allow_baseline=False
                )

            cand = PreparedCandidate(
                tx_id=minted_tx,
                base_digest=base_digest,
                candidate_digest=cand_digest,
                staging_id=staging_id,
                plan=plan,
                weight_code_digest=cand_w,
                forward_code_digest=cand_f,
                participant_identities=participants,
                kernel_builds=builds,
            )
            self._prepared = _PreparedBundle(
                candidate=cand,
                diff=diff,
                files=clean_files,
                deleted_files=clean_deleted,
            )
            self._state = EngineUpdateState.SERVING
            return TransactionResult(
                success=True,
                phase=LiveUpdatePhase.PREPARE,
                tx_id=minted_tx,
                tree_digest=self._source_tree.active_digest(),
                plan=plan,
                status=self.status(),
                seconds={"prepare": budget.elapsed()},
                message="prepared",
            )
        except Exception as exc:
            self._state = EngineUpdateState.SERVING
            if staging_id is not None:
                self._source_tree.discard_staged(staging_id=staging_id)
            return self._fail(
                LiveUpdatePhase.PREPARE,
                str(exc),
                plan=self._last_plan,
                seconds={"prepare": budget.elapsed()},
            )

    def _resolve_commit_bundle(
        self,
        *,
        base_digest: str,
        tx_id: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
        budget: _DeadlineBudget,
    ) -> _PreparedBundle:
        active = self._source_tree.active_digest()
        if base_digest != active:
            raise StaleBaseDigestError(
                f"stale base_digest {base_digest!r} != active {active!r}"
            )

        if tx_id:
            p = self._prepared
            if p is None or p.candidate.tx_id != tx_id:
                raise RuntimeError(f"Unknown or expired prepared tx_id {tx_id!r}")
            if p.candidate.base_digest != active:
                self._discard_prepared()
                raise StaleBaseDigestError("prepared candidate base is stale")
            if files or deleted_files:
                clean_f, clean_d = validate_candidate_files(
                    dict(files), deleted_files=deleted_files
                )
                if clean_f != p.files or clean_d != p.deleted_files:
                    raise RuntimeError(
                        f"commit payload does not match immutable prepared tx_id {tx_id!r}"
                    )
            if self._sorted_participants() != p.candidate.participant_identities:
                self._discard_prepared()
                raise RuntimeError(
                    f"participant identities changed since prepare for tx_id {tx_id!r}"
                )
            if p.candidate.plan.kernel_targets:
                validate_prepared_kernel_builds(
                    p.candidate.plan.kernel_targets,
                    p.candidate.kernel_builds,
                    allow_baseline=False,
                )
            return p

        self._discard_prepared()
        (
            staging_id,
            cand_digest,
            clean_files,
            clean_deleted,
            diff,
            plan,
            cand_w,
            cand_f,
            participants,
        ) = self._stage_and_plan(
            base_digest=base_digest,
            files=files,
            deleted_files=deleted_files,
            budget=budget,
        )
        self._last_plan = plan
        if plan.kernel_targets and plan.process_action not in (
            ProcessAction.FULL_RESTART,
            ProcessAction.WARM_RESTART,
        ):
            self._source_tree.discard_staged(staging_id=staging_id)
            raise RuntimeError(
                "native kernel targets require phase='prepare' before commit"
            )
        return _PreparedBundle(
            candidate=PreparedCandidate(
                tx_id=uuid.uuid4().hex[:12],
                base_digest=base_digest,
                candidate_digest=cand_digest,
                staging_id=staging_id,
                plan=plan,
                weight_code_digest=cand_w,
                forward_code_digest=cand_f,
                participant_identities=participants,
            ),
            diff=diff,
            files=clean_files,
            deleted_files=clean_deleted,
        )

    def _run_commit(
        self,
        *,
        base_digest: str,
        tx_id: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
        when_busy: WhenBusyPolicy,
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        try:
            bundle = self._resolve_commit_bundle(
                base_digest=base_digest,
                tx_id=tx_id,
                files=files,
                deleted_files=deleted_files,
                budget=budget,
            )
        except Exception as exc:
            return self._fail(
                LiveUpdatePhase.COMMIT, str(exc), tx_id=tx_id, plan=self._last_plan
            )

        cand = bundle.candidate
        plan = cand.plan
        self._last_plan = plan

        if plan.process_action in (
            ProcessAction.FULL_RESTART,
            ProcessAction.WARM_RESTART,
        ):
            self._discard_bundle(bundle)
            hint = (
                "restart the server externally"
                if plan.process_action == ProcessAction.FULL_RESTART
                else "invoke phase='restart'"
            )
            return self._fail(
                LiveUpdatePhase.COMMIT,
                f"plan requires {plan.process_action.value}; {hint}",
                tx_id=cand.tx_id,
                plan=plan,
            )
        if plan.process_action == ProcessAction.NOOP:
            return self._commit_noop(bundle=bundle, budget=budget)

        return self._commit_live_swap(bundle=bundle, when_busy=when_busy, budget=budget)

    def _commit_noop(
        self, *, bundle: _PreparedBundle, budget: _DeadlineBudget
    ) -> TransactionResult:
        cand = bundle.candidate
        try:
            new_digest = self._source_tree.promote_staged(
                expected_base_digest=cand.base_digest,
                staging_id=cand.staging_id,
                expected_candidate_digest=cand.candidate_digest,
            )
            if self._prepared is bundle:
                self._prepared = None
            self._last_good_digest = new_digest
            if self._history and self._history[-1].head_digest == cand.base_digest:
                self._history[-1] = msgspec.structs.replace(
                    self._history[-1], head_digest=new_digest
                )
            return TransactionResult(
                success=True,
                phase=LiveUpdatePhase.COMMIT,
                tx_id=cand.tx_id,
                tree_digest=new_digest,
                plan=cand.plan,
                status=self.status(),
                seconds={"commit": budget.elapsed()},
                message="noop",
            )
        except Exception as exc:
            self._discard_bundle(bundle)
            return self._fail(
                LiveUpdatePhase.COMMIT, str(exc), tx_id=cand.tx_id, plan=cand.plan
            )

    def _abort_pre_release_or_recover(
        self,
        *,
        expected_ranks: Sequence[ProcessIdentity],
        phase: LiveUpdatePhase,
        tx_id: str,
        plan: UpdatePlan,
        timings: Dict[str, float],
        error: str,
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        abort_ok, _, abort_err = self._call_rank_step_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=WorkerStep.ABORT_PRE_RELEASE,
            budget=budget,
            floor_s=5.0,
        )
        if not abort_ok:
            return self._recover_to_last_good(
                phase=phase,
                tx_id=tx_id,
                reload_weights=False,
                plan=plan,
                timings=timings,
                error=f"{error}; abort_pre_release failed ({abort_err})",
                budget=budget,
            )
        self._state = EngineUpdateState.SERVING
        return self._fail(
            phase,
            f"aborted before release: {error}",
            tx_id=tx_id,
            plan=plan,
            seconds=timings,
        )

    def _reverify_post_quiesce_plan(
        self,
        *,
        base_digest: str,
        cand_digest: str,
        staging_id: str,
        clean_files: Dict[str, bytes],
        clean_deleted: Tuple[str, ...],
        expected_identities: Tuple[ProcessIdentity, ...],
        expected_plan: UpdatePlan,
        expected_w: Optional[str],
        expected_f: Optional[str],
        q_replies: Sequence[WorkerStepReply],
        budget: _DeadlineBudget,
    ) -> None:
        if self._sorted_participants() != expected_identities:
            raise RuntimeError("participant identities changed during quiesce")
        rank_reports = [r.report for r in q_replies if r.report is not None]
        non_rank_reports = [
            rep
            for rep in self._gather_all_reports(budget=budget)
            if rep.identity.role != ProcessRole.SCHEDULER_RANK
        ]
        _, fresh_plan, cand_w, cand_f = self._plan_from_staged(
            base_digest=base_digest,
            cand_digest=cand_digest,
            staging_id=staging_id,
            clean_files=clean_files,
            clean_deleted=clean_deleted,
            reports=[*non_rank_reports, *rank_reports],
            expected_participants=expected_identities,
        )
        if expected_w is not None and cand_w != expected_w:
            raise RuntimeError("candidate weight_code_digest changed since prepare")
        if expected_f is not None and cand_f != expected_f:
            raise RuntimeError("candidate forward_code_digest changed since prepare")
        if fresh_plan.digest() != expected_plan.digest():
            self._last_plan = fresh_plan
            raise RuntimeError(
                f"plan changed after quiesce ({expected_plan.process_action.value} -> {fresh_plan.process_action.value})"
            )

    def _quiesce_and_reverify(
        self,
        *,
        expected_ranks: Sequence[ProcessIdentity],
        phase: LiveUpdatePhase,
        tx_id: str,
        base_digest: str,
        cand_digest: str,
        staging_id: str,
        clean_files: Dict[str, bytes],
        clean_deleted: Tuple[str, ...],
        diff: SourceDiff,
        expected_identities: Tuple[ProcessIdentity, ...],
        expected_plan: UpdatePlan,
        expected_w: Optional[str] = None,
        expected_f: Optional[str] = None,
        kernel_targets: Sequence[str] = (),
        when_busy: WhenBusyPolicy,
        timings: Dict[str, float],
        budget: _DeadlineBudget,
        preserve_bundle: Optional[_PreparedBundle] = None,
    ) -> Tuple[Optional[TransactionResult], List[WorkerStepReply]]:
        tq = time.monotonic()
        q_ok, q_replies, q_err = self._call_rank_step_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=WorkerStep.QUIESCE_PRE_RELEASE,
            budget=budget,
            diff=diff,
            kernel_targets=kernel_targets,
            stages_to_rerun=expected_plan.stages_to_rerun,
            when_busy=when_busy,
        )
        timings["quiesce"] = round(time.monotonic() - tq, 4)
        if not q_ok:
            failed_q = [r for r in q_replies if not r.ok]
            only_busy = bool(failed_q) and all(r.busy_refused for r in failed_q)
            if (
                preserve_bundle is not None
                and only_busy
                and len(q_replies) == len(expected_ranks)
            ):
                self._prepared = preserve_bundle
            elif preserve_bundle is not None:
                self._discard_bundle(preserve_bundle)
            else:
                self._source_tree.discard_staged(staging_id=staging_id)
            return (
                self._abort_pre_release_or_recover(
                    expected_ranks=expected_ranks,
                    phase=phase,
                    tx_id=tx_id,
                    plan=expected_plan,
                    timings=timings,
                    error=q_err,
                    budget=budget,
                ),
                [],
            )

        try:
            self._reverify_post_quiesce_plan(
                base_digest=base_digest,
                cand_digest=cand_digest,
                staging_id=staging_id,
                clean_files=clean_files,
                clean_deleted=clean_deleted,
                expected_identities=expected_identities,
                expected_plan=expected_plan,
                expected_w=expected_w,
                expected_f=expected_f,
                q_replies=q_replies,
                budget=budget,
            )
        except Exception as exc:
            if preserve_bundle is not None:
                self._discard_bundle(preserve_bundle)
            else:
                self._source_tree.discard_staged(staging_id=staging_id)
            return (
                self._abort_pre_release_or_recover(
                    expected_ranks=expected_ranks,
                    phase=phase,
                    tx_id=tx_id,
                    plan=self._last_plan or expected_plan,
                    timings=timings,
                    error=str(exc),
                    budget=budget,
                ),
                [],
            )
        return None, q_replies

    @staticmethod
    def _collect_unanimous_kernel_baseline(
        targets: Sequence[str],
        q_replies: Sequence[WorkerStepReply],
        active_overrides: Mapping[str, KernelBuildArtifact],
    ) -> Dict[str, KernelBuildArtifact]:
        if not targets:
            return {}
        ref: Optional[Dict[str, KernelBuildArtifact]] = None
        for rep in q_replies:
            validate_prepared_kernel_builds(
                targets, rep.active_kernels, allow_baseline=True
            )
            if ref is None:
                ref = dict(rep.active_kernels)
                continue
            for uri in targets:
                if rep.active_kernels[uri].binary_sha256 != ref[uri].binary_sha256:
                    raise RuntimeError(
                        f"Rank {rep.identity.rank} kernel binding diverged on {uri!r}"
                    )
        assert ref is not None
        return {uri: active_overrides.get(uri, ref[uri]) for uri in targets}

    def _execute_two_phase_swap(
        self,
        *,
        expected_ranks: Sequence[ProcessIdentity],
        phase: LiveUpdatePhase,
        tx_id: str,
        diff: SourceDiff,
        files: Mapping[str, bytes],
        kernel_builds: Mapping[str, KernelBuildArtifact],
        plan: UpdatePlan,
        commit_durable_state_fn: Callable[[], None],
        timings: Dict[str, float],
        budget: _DeadlineBudget,
    ) -> Tuple[bool, Optional[TransactionResult]]:
        ts = time.monotonic()
        swap_ok, _, swap_err = self._call_rank_step_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=WorkerStep.TEARDOWN_AND_SWAP,
            budget=budget,
            destructive=True,
            diff=diff,
            files=files,
            kernel_builds=kernel_builds,
            live_graph_action=plan.live_graph_action,
            archive_graph_action=plan.archive_graph_action,
            stages_to_rerun=plan.stages_to_rerun,
        )
        timings["swap"] = round(time.monotonic() - ts, 4)
        if not swap_ok:
            return False, self._recover_to_last_good(
                phase=phase,
                tx_id=tx_id,
                reload_weights=self._weights_tainted,
                plan=plan,
                timings=timings,
                error=swap_err,
                budget=budget,
            )

        tr = time.monotonic()
        rb_ok, _, rb_err = self._call_rank_step_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=WorkerStep.REBUILD_AND_VERIFY,
            budget=budget,
            destructive=True,
            stages_to_rerun=plan.stages_to_rerun,
        )
        timings["rebuild"] = round(time.monotonic() - tr, 4)
        if not rb_ok:
            return False, self._recover_to_last_good(
                phase=phase,
                tx_id=tx_id,
                reload_weights=self._weights_tainted,
                plan=plan,
                timings=timings,
                error=rb_err,
                budget=budget,
            )

        # All ranks verified! Promote tree + record durable commit BEFORE opening ingress!
        try:
            commit_durable_state_fn()
        except Exception as exc:
            return False, self._recover_to_last_good(
                phase=phase,
                tx_id=tx_id,
                reload_weights=self._weights_tainted,
                plan=plan,
                timings=timings,
                error=str(exc),
                budget=budget,
            )

        fin_ok, _, fin_err = self._call_rank_step_quorum(
            expected_ranks=expected_ranks,
            tx_id=tx_id,
            step=WorkerStep.COMMIT_FINALIZE,
            budget=budget,
            destructive=True,
        )
        if not fin_ok:
            # New revision is already committed; respawn workers on new _last_good_digest!
            return False, self._recover_to_last_good(
                phase=phase,
                tx_id=tx_id,
                reload_weights=self._weights_tainted,
                plan=plan,
                timings=timings,
                error=fin_err,
                budget=budget,
            )
        return True, None

    def _commit_live_swap(
        self,
        *,
        bundle: _PreparedBundle,
        when_busy: WhenBusyPolicy,
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        cand = bundle.candidate
        plan = cand.plan
        expected_ranks = self._ranks_from_participants(cand.participant_identities)
        timings: Dict[str, float] = {}
        self._state = EngineUpdateState.UPDATING

        k_builds = dict(cand.kernel_builds)
        if plan.kernel_targets:
            try:
                validate_prepared_kernel_builds(
                    plan.kernel_targets, k_builds, allow_baseline=False
                )
            except Exception as exc:
                self._discard_bundle(bundle)
                self._state = EngineUpdateState.SERVING
                return self._fail(
                    LiveUpdatePhase.COMMIT, str(exc), tx_id=cand.tx_id, plan=plan
                )

        q_err_res, q_replies = self._quiesce_and_reverify(
            expected_ranks=expected_ranks,
            phase=LiveUpdatePhase.COMMIT,
            tx_id=cand.tx_id,
            base_digest=cand.base_digest,
            cand_digest=cand.candidate_digest,
            staging_id=cand.staging_id,
            clean_files=bundle.files,
            clean_deleted=bundle.deleted_files,
            diff=bundle.diff,
            expected_identities=cand.participant_identities,
            expected_plan=plan,
            expected_w=cand.weight_code_digest,
            expected_f=cand.forward_code_digest,
            kernel_targets=plan.kernel_targets,
            when_busy=when_busy,
            timings=timings,
            budget=budget,
            preserve_bundle=bundle,
        )
        if q_err_res is not None:
            return q_err_res

        try:
            prev_kernel_snapshot = self._collect_unanimous_kernel_baseline(
                plan.kernel_targets, q_replies, self._active_kernel_artifacts
            )
        except Exception as exc:
            self._discard_bundle(bundle)
            return self._abort_pre_release_or_recover(
                expected_ranks=expected_ranks,
                phase=LiveUpdatePhase.COMMIT,
                tx_id=cand.tx_id,
                plan=plan,
                timings=timings,
                error=str(exc),
                budget=budget,
            )

        if self._prepared is bundle:
            self._prepared = None

        def _commit_durable() -> None:
            try:
                new_digest = self._source_tree.promote_staged(
                    expected_base_digest=cand.base_digest,
                    staging_id=cand.staging_id,
                    expected_candidate_digest=cand.candidate_digest,
                )
            except Exception:
                self._source_tree.discard_staged(staging_id=cand.staging_id)
                raise
            self._active_kernel_artifacts.update(k_builds)
            self._last_good_digest = new_digest
            self._updates_applied += 1
            self._history.append(
                _CommittedRevision(
                    previous_digest=cand.base_digest,
                    head_digest=new_digest,
                    previous_kernel_snapshot=prev_kernel_snapshot,
                    activated_targets=tuple(sorted(k_builds)),
                )
            )

        ok, err_res = self._execute_two_phase_swap(
            expected_ranks=expected_ranks,
            phase=LiveUpdatePhase.COMMIT,
            tx_id=cand.tx_id,
            diff=bundle.diff,
            files=bundle.files,
            kernel_builds=k_builds,
            plan=plan,
            commit_durable_state_fn=_commit_durable,
            timings=timings,
            budget=budget,
        )
        if not ok and err_res is not None:
            return err_res

        self._state = EngineUpdateState.SERVING
        self._last_error = None
        timings["commit"] = budget.elapsed()
        return TransactionResult(
            success=True,
            phase=LiveUpdatePhase.COMMIT,
            tx_id=cand.tx_id,
            tree_digest=self._last_good_digest,
            plan=plan,
            status=self.status(),
            seconds=timings,
            message="committed",
        )

    def _recover_to_last_good(
        self,
        *,
        phase: LiveUpdatePhase,
        tx_id: str,
        reload_weights: bool,
        plan: Optional[UpdatePlan],
        timings: Dict[str, float],
        error: str,
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        target = self._last_good_digest
        must_reload = reload_weights or self._weights_tainted
        self._state = EngineUpdateState.UNHEALTHY
        self._last_error = error
        notes: List[str] = []

        # Best-effort local undo; never fail recovery if ranks vanished!
        try:
            self._transport.run_rank_step(
                tx_id=tx_id,
                step=WorkerStep.LOCAL_UNDO,
                deadline_s=budget.remaining(floor_s=5.0),
            )
        except Exception as exc:
            notes.append(f"local_undo: {exc}")

        try:
            self._discard_prepared()
        except Exception:
            pass

        tree_ok = False
        try:
            self._source_tree.activate_revision(target)
            tree_ok = self._source_tree.active_digest() == target
        except Exception as exc:
            notes.append(f"activate_revision({target}): {exc}")

        sup_ok = False
        try:
            self._supervisor.recover_previous_tree(
                previous_digest=target,
                reload_weights=must_reload,
                deadline_s=budget.remaining(floor_s=15.0),
                active_kernel_builds=dict(self._active_kernel_artifacts),
            )
            sup_ok = True
        except Exception as exc:
            notes.append(f"supervisor: {exc}")

        if tree_ok and sup_ok:
            if must_reload:
                self._weights_tainted = False
            self._state = EngineUpdateState.SERVING
            msg = f"{phase.value} failed after release; recovered on {target}: {error}"
        else:
            detail = "; ".join(notes) if notes else "tree/worker state diverged"
            msg = f"{phase.value} failed ({error}) and recovery incomplete ({detail})"
            self._last_error = msg

        return self._fail(phase, msg, tx_id=tx_id, plan=plan, seconds=timings)

    def _validate_rollback_head(
        self, base_digest: str
    ) -> Tuple[str, _CommittedRevision]:
        active = self._source_tree.active_digest()
        if base_digest and base_digest != active:
            raise StaleBaseDigestError(
                f"stale base_digest {base_digest!r} != active {active!r}"
            )
        if not self._history:
            raise RuntimeError("no committed live update to roll back")
        rev = self._history[-1]
        if rev.head_digest != active:
            raise RuntimeError(
                f"active tree {active!r} diverged from rollback head {rev.head_digest!r}"
            )
        if not self._source_tree.has_revision(rev.previous_digest):
            raise RuntimeError(
                f"retained revision {rev.previous_digest!r} is no longer available"
            )
        return active, rev

    def _run_rollback(
        self,
        *,
        base_digest: str,
        when_busy: WhenBusyPolicy,
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        try:
            active, rev = self._validate_rollback_head(base_digest)
            current_all = self._source_tree.read_revision_files(active)
            target_all = self._source_tree.read_revision_files(rev.previous_digest)
            deleted = tuple(sorted(set(current_all) - set(target_all)))
            changed_files = {
                p: b for p, b in target_all.items() if current_all.get(p) != b
            }
            (
                staging_id,
                cand_digest,
                clean_f,
                clean_d,
                diff,
                rb_plan,
                _,
                _,
                expected_ids,
            ) = self._stage_and_plan(
                base_digest=active,
                files=changed_files,
                deleted_files=deleted,
                budget=budget,
            )
            self._last_plan = rb_plan
        except Exception as exc:
            return self._fail(LiveUpdatePhase.ROLLBACK, str(exc))

        untracked_targets = sorted(
            set(rb_plan.kernel_targets) - set(rev.previous_kernel_snapshot)
        )
        if untracked_targets or rb_plan.process_action not in (
            ProcessAction.LIVE_FORWARD,
            ProcessAction.LIVE_RUNTIME,
            ProcessAction.NOOP,
        ):
            self._source_tree.discard_staged(staging_id=staging_id)
            hint = (
                f"invoke phase='restart' with target_digest={rev.previous_digest!r}"
                if rb_plan.process_action != ProcessAction.FULL_RESTART
                else "restart the server externally"
            )
            reason_str = (
                f"untracked kernel specialization(s) {untracked_targets}"
                if untracked_targets
                else rb_plan.process_action.value
            )
            return self._fail(
                LiveUpdatePhase.ROLLBACK,
                f"rollback requires restart ({reason_str}); {hint}",
                plan=rb_plan,
            )

        expected_ranks = self._ranks_from_participants(expected_ids)
        rb_tx = uuid.uuid4().hex[:12]
        timings: Dict[str, float] = {}
        self._state = EngineUpdateState.UPDATING

        q_err_res, _ = self._quiesce_and_reverify(
            expected_ranks=expected_ranks,
            phase=LiveUpdatePhase.ROLLBACK,
            tx_id=rb_tx,
            base_digest=active,
            cand_digest=cand_digest,
            staging_id=staging_id,
            clean_files=clean_f,
            clean_deleted=clean_d,
            diff=diff,
            expected_identities=expected_ids,
            expected_plan=rb_plan,
            when_busy=when_busy,
            timings=timings,
            budget=budget,
        )
        if q_err_res is not None:
            return q_err_res
        self._source_tree.discard_staged(staging_id=staging_id)

        def _commit_rb_durable() -> None:
            if not self._history or self._history[-1] != rev:
                raise RuntimeError("rollback head changed concurrently")
            if self._source_tree.active_digest() != active:
                raise StaleBaseDigestError("active tree changed before rollback")
            self._source_tree.activate_revision(rev.previous_digest)
            self._history.pop()
            for uri in rev.activated_targets:
                prev_art = rev.previous_kernel_snapshot.get(uri)
                if prev_art is None or prev_art.is_baseline:
                    self._active_kernel_artifacts.pop(uri, None)
                else:
                    self._active_kernel_artifacts[uri] = prev_art
            self._last_good_digest = rev.previous_digest
            self._updates_applied = max(0, self._updates_applied - 1)

        ok, err_res = self._execute_two_phase_swap(
            expected_ranks=expected_ranks,
            phase=LiveUpdatePhase.ROLLBACK,
            tx_id=rb_tx,
            diff=diff,
            files=changed_files,
            kernel_builds=rev.previous_kernel_snapshot,
            plan=rb_plan,
            commit_durable_state_fn=_commit_rb_durable,
            timings=timings,
            budget=budget,
        )
        if not ok and err_res is not None:
            return err_res

        self._state = EngineUpdateState.SERVING
        self._last_error = None
        timings["rollback"] = budget.elapsed()
        return TransactionResult(
            success=True,
            phase=LiveUpdatePhase.ROLLBACK,
            tx_id=rb_tx,
            tree_digest=self._last_good_digest,
            plan=rb_plan,
            status=self.status(),
            seconds=timings,
            message="rolled back",
        )

    def _emergency_restart_to_last_good(
        self, *, base_digest: str, budget: _DeadlineBudget
    ) -> TransactionResult:
        target = self._last_good_digest
        if base_digest and base_digest != target:
            return self._fail(
                LiveUpdatePhase.RESTART,
                f"stale base_digest {base_digest!r} != last_good {target!r}",
            )
        self._state = EngineUpdateState.RESTARTING
        notes: List[str] = []
        tree_ok = False
        try:
            self._source_tree.activate_revision(target)
            tree_ok = self._source_tree.active_digest() == target
        except Exception as exc:
            notes.append(f"activate_revision: {exc}")

        sup_ok = False
        try:
            self._supervisor.recover_previous_tree(
                previous_digest=target,
                reload_weights=True,
                deadline_s=budget.remaining(floor_s=15.0),
                active_kernel_builds=dict(self._active_kernel_artifacts),
            )
            sup_ok = True
        except Exception as exc:
            notes.append(f"supervisor: {exc}")

        if not (tree_ok and sup_ok):
            self._state = EngineUpdateState.UNHEALTHY
            return self._fail(
                LiveUpdatePhase.RESTART,
                "; ".join(notes) or "emergency recovery failed",
            )
        self._weights_tainted = False
        self._state = EngineUpdateState.SERVING
        self._last_error = None
        return TransactionResult(
            success=True,
            phase=LiveUpdatePhase.RESTART,
            tree_digest=target,
            status=self.status(),
            seconds={"restart": budget.elapsed()},
            message="recovered",
        )

    def _resolve_restart_patch(
        self,
        *,
        base_digest: str,
        target_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
    ) -> Tuple[str, Mapping[str, bytes], Sequence[str]]:
        if not target_digest:
            return base_digest, files, deleted_files
        active = self._source_tree.active_digest()
        if files or deleted_files:
            raise ValueError("cannot combine target_digest with files/deleted_files")
        if base_digest and base_digest != active:
            raise StaleBaseDigestError(
                f"stale base_digest {base_digest!r} != active {active!r}"
            )
        if not self._source_tree.has_revision(target_digest):
            raise KeyError(f"unknown retained target_digest {target_digest!r}")
        cur_all = self._source_tree.read_revision_files(active)
        tgt_all = self._source_tree.read_revision_files(target_digest)
        patch_files = {p: b for p, b in tgt_all.items() if cur_all.get(p) != b}
        patch_del = tuple(sorted(set(cur_all) - set(tgt_all)))
        return active, patch_files, patch_del

    def _run_restart(
        self,
        *,
        base_digest: str,
        target_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str],
        budget: _DeadlineBudget,
    ) -> TransactionResult:
        prior_state = self._state
        self._discard_prepared()

        if (
            prior_state == EngineUpdateState.UNHEALTHY
            and not files
            and not deleted_files
            and not target_digest
        ):
            return self._emergency_restart_to_last_good(
                base_digest=base_digest, budget=budget
            )

        try:
            base_digest, files, deleted_files = self._resolve_restart_patch(
                base_digest=base_digest,
                target_digest=target_digest,
                files=files,
                deleted_files=deleted_files,
            )
            staging_id, cand_digest, _, _, _, plan, cand_w, cand_f, _ = (
                self._stage_and_plan(
                    base_digest=base_digest,
                    files=files,
                    deleted_files=deleted_files,
                    budget=budget,
                )
            )
            self._last_plan = plan
        except Exception as exc:
            self._state = prior_state
            return self._fail(LiveUpdatePhase.RESTART, str(exc))

        if plan.process_action == ProcessAction.FULL_RESTART:
            self._source_tree.discard_staged(staging_id=staging_id)
            self._state = prior_state
            return self._fail(
                LiveUpdatePhase.RESTART,
                "plan requires full_restart; restart the server externally",
                plan=plan,
            )

        reload_w = (
            plan.weight_action == WeightAction.RELOAD_WEIGHTS or self._weights_tainted
        )
        inv_arch = plan.archive_graph_action == ArchiveGraphAction.INVALIDATE
        self._state = EngineUpdateState.RESTARTING
        try:
            if target_digest:
                self._source_tree.discard_staged(staging_id=staging_id)
                new_digest = self._source_tree.activate_revision(target_digest)
            else:
                new_digest = self._source_tree.promote_staged(
                    expected_base_digest=base_digest,
                    staging_id=staging_id,
                    expected_candidate_digest=cand_digest,
                )
        except Exception as exc:
            self._source_tree.discard_staged(staging_id=staging_id)
            self._state = prior_state
            return self._fail(LiveUpdatePhase.RESTART, str(exc), plan=plan)

        try:
            self._supervisor.warm_restart(
                candidate_digest=new_digest,
                candidate_weight_digest=cand_w,
                candidate_forward_digest=cand_f,
                reload_weights=reload_w,
                invalidate_graph_archive=inv_arch,
                deadline_s=budget.remaining(),
            )
            if reload_w:
                self._weights_tainted = False
            self._last_good_digest = new_digest
            self._updates_applied = 0 if target_digest else self._updates_applied + 1
            self._active_kernel_artifacts.clear()
            self._history.clear()
            self._state = EngineUpdateState.SERVING
            self._last_error = None
            return TransactionResult(
                success=True,
                phase=LiveUpdatePhase.RESTART,
                tree_digest=new_digest,
                plan=plan,
                status=self.status(),
                seconds={"restart": budget.elapsed()},
                message="warm_restarted",
            )
        except Exception as exc:
            return self._recover_to_last_good(
                phase=LiveUpdatePhase.RESTART,
                tx_id="restart",
                reload_weights=True,
                plan=plan,
                timings={"restart": budget.elapsed()},
                error=str(exc),
                budget=budget,
            )


def format_live_update_req_output(res: TransactionResult):
    """Convert internal ``TransactionResult`` to wire ``LiveUpdateReqOutput``."""
    from sglang.srt.managers.io_struct import LiveUpdateReqOutput

    plan = res.plan
    return LiveUpdateReqOutput(
        success=res.success,
        phase=res.phase.value,
        tx_id=res.tx_id,
        error_code=res.error_code,
        tree_digest=res.tree_digest,
        level=plan.level.value if plan is not None else "",
        process_action=plan.process_action.value if plan is not None else "",
        weight_action=plan.weight_action.value if plan is not None else "",
        live_graph_action=plan.live_graph_action.value if plan is not None else "",
        archive_graph_action=(
            plan.archive_graph_action.value if plan is not None else ""
        ),
        plan=plan.summary_lines() if plan is not None else [],
        status=msgspec.to_builtins(res.status) if res.status is not None else None,
        seconds=dict(res.seconds),
        message=res.message,
    )


def decode_worker_step_reply(wire) -> WorkerStepReply:
    """Decode wire ``LiveUpdateWorkerReqOutput`` preserving named ``ProcessIdentity``."""
    if not wire.identity_payload:
        raise RuntimeError("Worker reply missing required identity_payload")
    identity = msgspec.convert(wire.identity_payload, ProcessIdentity)
    rep = (
        msgspec.convert(wire.report_payload, ProcessStageReport)
        if wire.report_payload is not None
        else None
    )
    act_k = {
        k: msgspec.convert(v, KernelBuildArtifact)
        for k, v in wire.active_kernels_payload.items()
    }
    return WorkerStepReply(
        identity=identity,
        tx_id=wire.tx_id,
        step=WorkerStep(wire.step),
        ok=wire.ok,
        busy_refused=wire.busy_refused,
        weights_corrupted=wire.weights_corrupted,
        error=wire.error or None,
        report=rep,
        active_kernels=act_k,
    )


def handle_scheduler_live_update_step(
    executor: Optional[RankLiveUpdateExecutor],
    recv_req,
):
    """Adapter called by ``Scheduler.handle_live_update_step`` without crashing rank."""
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    if executor is None:
        return LiveUpdateWorkerReqOutput(
            tx_id=recv_req.tx_id,
            step=recv_req.step,
            ok=False,
            error="rank live_update_executor is not initialized",
        )
    try:
        step = WorkerStep(recv_req.step)
        diff = (
            msgspec.convert(recv_req.diff_payload, SourceDiff)
            if recv_req.diff_payload is not None
            else None
        )
        files = {p: text.encode("utf-8") for p, text in recv_req.files.items()}
        k_builds = {
            k: msgspec.convert(v, KernelBuildArtifact)
            for k, v in recv_req.kernel_builds_payload.items()
        }
        stages = [StartupStage(s) for s in recv_req.stages_to_rerun]
        reply = executor.execute_step(
            tx_id=recv_req.tx_id,
            step=step,
            diff=diff,
            files=files,
            kernel_builds=k_builds,
            kernel_targets=recv_req.kernel_targets,
            live_graph_action=LiveGraphAction(recv_req.live_graph_action),
            archive_graph_action=ArchiveGraphAction(recv_req.archive_graph_action),
            stages_to_rerun=stages,
            when_busy=WhenBusyPolicy(recv_req.when_busy),
            deadline_s=recv_req.deadline_s,
        )
        return LiveUpdateWorkerReqOutput(
            identity_payload=msgspec.to_builtins(reply.identity),
            tx_id=reply.tx_id,
            step=reply.step.value,
            ok=reply.ok,
            busy_refused=reply.busy_refused,
            weights_corrupted=reply.weights_corrupted,
            error=reply.error or "",
            report_payload=(
                msgspec.to_builtins(reply.report) if reply.report is not None else None
            ),
            active_kernels_payload={
                k: msgspec.to_builtins(v) for k, v in reply.active_kernels.items()
            },
        )
    except LiveUpdateEventLoopRestart:
        raise
    except Exception as exc:
        return LiveUpdateWorkerReqOutput(
            identity_payload=msgspec.to_builtins(executor._identity),
            tx_id=recv_req.tx_id,
            step=recv_req.step,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )
