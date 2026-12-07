# SPDX-License-Identifier: Apache-2.0
"""Data contracts of live code update (sgl-project/sglang#55337).

msgspec and stdlib types only, importing nothing from torch or the rest of
sglang so every live-update collaborator shares one schema without cycles.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Dict, List, Optional, Tuple

import msgspec


class LiveUpdatePhase(StrEnum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"


class WorkerStep(StrEnum):
    REPORT_STAGES = "report_stages"
    QUIESCE_PRE_RELEASE = "quiesce_pre_release"
    ABORT_PRE_RELEASE = "abort_pre_release"
    TEARDOWN_AND_SWAP = "teardown_and_swap"
    REBUILD_AND_VERIFY = "rebuild_and_verify"
    COMMIT_FINALIZE = "commit_finalize"
    LOCAL_UNDO = "local_undo"


class WhenBusyPolicy(StrEnum):
    REFUSE = "refuse"
    RETRACT = "retract"
    KEEP = "keep"


class EngineUpdateState(StrEnum):
    SERVING = "serving"
    PREPARING = "preparing"
    UPDATING = "updating"
    RESTARTING = "restarting"
    UNHEALTHY = "unhealthy"


class ProcessRole(StrEnum):
    HTTP = "http"
    DETOKENIZER = "detokenizer"
    SCHEDULER_RANK = "scheduler_rank"
    WEIGHT_DAEMON = "weight_daemon"


class StartupStage(StrEnum):
    BOOT = "boot"
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"
    SERVE = "serve"
    FORWARD = "forward"


class UpdateLevel(StrEnum):
    NOOP = "noop"
    RUNTIME = "runtime"
    MODEL_FORWARD = "model_forward"
    WEIGHT = "weight"
    WARM_RESTART = "warm_restart"
    FULL_RESTART = "full_restart"


class ProcessAction(StrEnum):
    NOOP = "noop"
    LIVE_FORWARD = "live_forward"
    LIVE_RUNTIME = "live_runtime"
    WARM_RESTART = "warm_restart"
    FULL_RESTART = "full_restart"


class WeightAction(StrEnum):
    KEEP_WEIGHTS = "keep_weights"
    RELOAD_WEIGHTS = "reload_weights"


class LiveGraphAction(StrEnum):
    KEEP = "keep"
    RECAPTURE_ALL = "recapture_all"


class ArchiveGraphAction(StrEnum):
    KEEP = "keep"
    INVALIDATE = "invalidate"


class ProcessIdentity(msgspec.Struct, frozen=True, kw_only=True):
    """One participating process in an engine instance."""

    role: ProcessRole
    rank: int = 0
    pid: int = 0
    generation: int = 0


class FunctionEdit(msgspec.Struct, frozen=True, kw_only=True):
    """One Python callable whose executable semantics or literal defaults changed."""

    path: str
    qualname: str
    body_changed: bool = True
    defaults_changed: bool = False
    added_local_helpers: Tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"{self.path}::{self.qualname}"


class AddedModuleFunction(msgspec.Struct, frozen=True, kw_only=True):
    """A new module-private helper whose stage obligation derives from callers."""

    path: str
    qualname: str
    caller_keys: Tuple[str, ...] = ()
    has_unknown_callers: bool = False

    @property
    def key(self) -> str:
        return f"{self.path}::{self.qualname}"


class ImportBindingEdit(msgspec.Struct, frozen=True, kw_only=True):
    """A single absolute import binding verified against loaded plain modules."""

    path: str
    module_path: str
    attr: Optional[str] = None
    bound_name: str = ""
    # Non-empty only when the differ proved the binding is exclusively referenced
    # inside these callables of ``path`` and has no module-init side effect.
    used_only_by_qualnames: Tuple[str, ...] = ()


class NativeFileEdit(msgspec.Struct, frozen=True, kw_only=True):
    """A changed C++/CUDA source, header, or codegen template file."""

    path: str
    content_sha256: str


class RefusalItem(msgspec.Struct, frozen=True, kw_only=True):
    """A structural or unsafe-effect refusal anchored to its file and symbol."""

    path: str
    symbol: str
    detail: str


class SourceDiff(msgspec.Struct, frozen=True, kw_only=True):
    """Normalized statement- and bytecode-level diff between two source trees."""

    base_digest: str
    candidate_digest: str
    function_edits: Tuple[FunctionEdit, ...] = ()
    added_functions: Tuple[AddedModuleFunction, ...] = ()
    import_edits: Tuple[ImportBindingEdit, ...] = ()
    native_edits: Tuple[NativeFileEdit, ...] = ()
    deleted_files: Tuple[str, ...] = ()
    refusals: Tuple[RefusalItem, ...] = ()
    affected_files: Tuple[str, ...] = ()

    @property
    def has_python_edits(self) -> bool:
        return bool(
            self.function_edits
            or self.added_functions
            or self.import_edits
            or self.deleted_files
            or self.refusals
        )

    def all_touched_files(self) -> Tuple[str, ...]:
        paths = set(self.affected_files) | set(self.deleted_files)
        paths.update(e.path for e in self.function_edits)
        paths.update(e.path for e in self.added_functions)
        paths.update(e.path for e in self.import_edits)
        paths.update(e.path for e in self.native_edits)
        paths.update(e.path for e in self.refusals)
        return tuple(sorted(paths))


class ProcessStageReport(msgspec.Struct, frozen=True, kw_only=True):
    """Recorded stage memberships reported by one process during check."""

    identity: ProcessIdentity
    # Must be set True explicitly by an armed recorder with complete coverage.
    coverage_complete: bool = False
    observation_epoch: int = 0
    # Maps "<rel_path>::<qualname>" -> stages observed in this process.
    function_stages: Dict[str, Tuple[StartupStage, ...]] = {}
    # Maps "<rel_path>::<qualname>@<stage>" -> first caller chain for diagnostics.
    first_callers: Dict[str, Tuple[str, ...]] = {}
    # Callables registered on live dispatch tables (e.g. FastAPI routes) even before first call.
    registered_symbols: Tuple[str, ...] = ()
    loaded_files: Tuple[str, ...] = ()
    uncovered_boot_files: Tuple[str, ...] = ()
    error: Optional[str] = None


class PlanReason(msgspec.Struct, frozen=True, kw_only=True):
    """Diagnostic attribution explaining why an action or invalidation was chosen."""

    symbol: str
    role: ProcessRole
    stage: Optional[StartupStage] = None
    detail: str = ""


class UpdatePlan(msgspec.Struct, frozen=True, kw_only=True):
    """Four-way orthogonal update plan agreed upon across all participating processes."""

    base_digest: str
    candidate_digest: str
    level: UpdateLevel
    process_action: ProcessAction
    weight_action: WeightAction
    live_graph_action: LiveGraphAction
    archive_graph_action: ArchiveGraphAction
    stages_to_rerun: Tuple[StartupStage, ...] = ()
    kernel_targets: Tuple[str, ...] = ()
    reasons: Tuple[PlanReason, ...] = ()

    def digest(self) -> str:
        payload = json.dumps(msgspec.to_builtins(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def summary_lines(self) -> List[str]:
        lines = [
            f"level: {self.level.value}",
            f"process: {self.process_action.value}",
            f"weights: {self.weight_action.value}",
            f"live_graphs: {self.live_graph_action.value}",
            f"archive_graphs: {self.archive_graph_action.value}",
        ]
        if self.stages_to_rerun:
            joined = ", ".join(s.value for s in self.stages_to_rerun)
            lines.append(f"rerun_stages: {joined}")
        if self.kernel_targets:
            lines.append(f"kernels: {', '.join(self.kernel_targets)}")
        for reason in self.reasons:
            stage_part = f" ({reason.stage.value})" if reason.stage is not None else ""
            lines.append(
                f"reason[{reason.role.value}]{stage_part}: {reason.symbol} - {reason.detail}"
            )
        return lines


class KernelBuildArtifact(msgspec.Struct, frozen=True, kw_only=True):
    """One native specialization built out-of-process or captured as baseline."""

    target_uri: str
    family: str
    library_path: str
    binary_sha256: str
    dep_digest: str
    is_baseline: bool = False


class PreparedCandidate(msgspec.Struct, frozen=True, kw_only=True):
    """Artifacts staged during prepare and verified before commit teardown."""

    tx_id: str
    base_digest: str
    candidate_digest: str
    staging_id: str
    plan: UpdatePlan
    weight_code_digest: str
    forward_code_digest: str
    participant_identities: Tuple[ProcessIdentity, ...] = ()
    kernel_builds: Dict[str, KernelBuildArtifact] = {}


class WorkerStepReply(msgspec.Struct, frozen=True, kw_only=True):
    """Structured reply from one worker (rank or detokenizer) for one step."""

    identity: ProcessIdentity
    tx_id: str
    step: WorkerStep
    ok: bool = True
    busy_refused: bool = False
    weights_corrupted: bool = False
    error: Optional[str] = None
    report: Optional[ProcessStageReport] = None
    active_kernels: Dict[str, KernelBuildArtifact] = {}


class LiveUpdateStatus(msgspec.Struct, frozen=True, kw_only=True):
    """Live-update block reported by /server_info and status queries."""

    enabled: bool
    ready: bool = True
    state: EngineUpdateState = EngineUpdateState.SERVING
    tree_digest: str = ""
    weight_code_digest: str = ""
    forward_code_digest: str = ""
    updates_applied: int = 0
    loaded_kernel_builds: Dict[str, str] = {}
    last_plan: Optional[UpdatePlan] = None
    last_error: Optional[str] = None
