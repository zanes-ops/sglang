"""Typed messages private to the development tool and its workers."""

from __future__ import annotations

import enum
from typing import Literal

import msgspec
from sglang.srt.live_update.lifecycle import Level, ProcessRole, Stage
from sglang.srt.live_update.manager import LiveUpdateStatus


class Diagnostic(msgspec.Struct, frozen=True):
    code: str
    category: Literal["REWRITE", "RESTART", "REFRESH", "INVALID"]
    path: str
    symbol: str
    reason: str
    risk: str
    rewrite: str
    rewrite_allowed: bool
    fallback: str | None


class FileChange(msgspec.Struct, frozen=True, kw_only=True):
    path: str
    old: str | None
    new: str | None


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    function: str  # "<file>::<qualname>"
    level: Level
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True
    inferred_stage: Stage | None = None
    inferred_stages: tuple[Stage, ...] = ()


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    level: Level
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    kernel_paths: tuple[str, ...] = ()
    kernel_families: tuple[tuple[str, str], ...] = ()
    target_roles: tuple[ProcessRole, ...] = ()
    role_files: dict[ProcessRole, tuple[str, ...]] = {}
    semantic_files: tuple[str, ...] = ()
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()
    full_restart: bool = False
    worker_restart: bool = False
    rebuild_backends: bool = False
    rebuild_graphs: bool = False
    diagnostics: tuple[Diagnostic, ...] = ()
    live_eligible: bool = False
    rewrite_limit: int = 0
    fallback_level: Level | None = None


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
    registered: tuple[str, ...] = ()
    code_as_data: tuple[str, ...] = ()
    graph_archive_digest: str = ""
    local_hits: tuple[str, ...] = ()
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


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False
    symbols: tuple[str, ...] = ()


class Phase(str, enum.Enum):
    CHECK = "check"
    PREPARE = "prepare"
    COMMIT = "commit"
    ROLLBACK = "rollback"
    RESTART = "restart"
    STATUS = "status"
    CAPABILITIES = "capabilities"


class RankStep(str, enum.Enum):
    SNAPSHOT = "snapshot"
    QUIESCE = "quiesce"
    ABORT = "abort"
    SWAP_AND_FLUSH = "swap_and_flush"
    REBUILD_AND_VERIFY = "rebuild_and_verify"
    RECOVERY_VOTE = "recovery_vote"
    FAST_UNDO = "fast_undo"
    FINALIZE = "finalize"
    UNDO = "undo"


class RankStepReply(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    rank: int
    pid: int
    generation: int
    tx_id: str
    step: RankStep
    ok: bool = True
    busy: bool = False
    can_stash_graphs: bool = False
    stashed_graph_epoch: str = ""
    free_bytes: int = 0
    refresh_deepgemm: bool = False
    weights_corrupted: bool = False
    error: str = ""
    record: StageRecord | None = None
    previous_kernels: tuple[KernelBuild, ...] = ()


class PreparedUpdate(msgspec.Struct, frozen=True, kw_only=True):
    tx_id: str
    base_digest: str
    candidate_digest: str
    weight_digest: str = ""
    forward_digest: str
    plan: Plan
    loaded_kernels: tuple[str, ...] = ()
    kernel_builds: tuple[KernelBuild, ...] = ()


class LiveUpdateReply(msgspec.Struct, frozen=True, kw_only=True):
    success: bool
    message: str = ""
    tx_id: str = ""
    error_code: str = ""
    tree_digest: str = ""
    plan: Plan | None = None
    status: LiveUpdateStatus | None = None
    capabilities: dict | None = None
    graph_action: str = ""
    seconds: dict[str, float] = {}
