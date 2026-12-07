# SPDX-License-Identifier: Apache-2.0
"""Live code update interfaces and transaction state machine (#55337).

Uses PEP 562 lazy attribute loading so early bootstrap imports such as
``from sglang.srt.live_update import recorder`` load stdlib-only ``recorder.py``
without pulling in ``msgspec`` or ``manager.py``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.live_update.differ import AstBytecodeDiffer, CodeDiffer
    from sglang.srt.live_update.kernels import (
        KernelUpdateAdapter,
        validate_prepared_kernel_builds,
    )
    from sglang.srt.live_update.manager import (
        LiveUpdateCoordinator,
        RankLiveUpdateExecutor,
        SupervisorRecovery,
        TransactionResult,
        WorkerControlTransport,
        decode_worker_step_reply,
        format_live_update_req_output,
        handle_scheduler_live_update_step,
    )
    from sglang.srt.live_update.plan import build_update_plan
    from sglang.srt.live_update.recorder import (
        STAGE_MARKERS,
        StageMarkerSpec,
        StageRecorder,
        get_process_recorder,
    )
    from sglang.srt.live_update.schema import (
        AddedModuleFunction,
        ArchiveGraphAction,
        EngineUpdateState,
        FunctionEdit,
        ImportBindingEdit,
        KernelBuildArtifact,
        LiveGraphAction,
        LiveUpdatePhase,
        LiveUpdateStatus,
        NativeFileEdit,
        PlanReason,
        PreparedCandidate,
        ProcessAction,
        ProcessIdentity,
        ProcessRole,
        ProcessStageReport,
        RefusalItem,
        SourceDiff,
        StartupStage,
        UpdateLevel,
        UpdatePlan,
        WeightAction,
        WhenBusyPolicy,
        WorkerStep,
        WorkerStepReply,
    )
    from sglang.srt.live_update.source_tree import (
        InvalidSourcePathError,
        SourceTreeStore,
        StaleBaseDigestError,
        digest_file_map,
        validate_candidate_files,
        validate_relative_path,
    )
    from sglang.srt.live_update.stages import (
        BackendLiveCapabilities,
        BusyEngineError,
        DerivedValueCheck,
        EventLoopSupervisorHandoff,
        LiveUpdateEventLoopRestart,
        ResetHookRegistry,
        StageRebuilder,
        WeightStorageCorruptedError,
    )
    from sglang.srt.live_update.swap import CodeSwapper, SwapUndoHandle
    from sglang.srt.live_update.table_check import verify_stage_markers

_EXPORT_MAP = {
    "AddedModuleFunction": ("schema", "AddedModuleFunction"),
    "ArchiveGraphAction": ("schema", "ArchiveGraphAction"),
    "AstBytecodeDiffer": ("differ", "AstBytecodeDiffer"),
    "BackendLiveCapabilities": ("stages", "BackendLiveCapabilities"),
    "BusyEngineError": ("stages", "BusyEngineError"),
    "CodeDiffer": ("differ", "CodeDiffer"),
    "CodeSwapper": ("swap", "CodeSwapper"),
    "DerivedValueCheck": ("stages", "DerivedValueCheck"),
    "EngineUpdateState": ("schema", "EngineUpdateState"),
    "EventLoopSupervisorHandoff": ("stages", "EventLoopSupervisorHandoff"),
    "FunctionEdit": ("schema", "FunctionEdit"),
    "ImportBindingEdit": ("schema", "ImportBindingEdit"),
    "InvalidSourcePathError": ("source_tree", "InvalidSourcePathError"),
    "KernelBuildArtifact": ("schema", "KernelBuildArtifact"),
    "KernelUpdateAdapter": ("kernels", "KernelUpdateAdapter"),
    "LiveGraphAction": ("schema", "LiveGraphAction"),
    "LiveUpdateCoordinator": ("manager", "LiveUpdateCoordinator"),
    "LiveUpdateEventLoopRestart": ("stages", "LiveUpdateEventLoopRestart"),
    "LiveUpdatePhase": ("schema", "LiveUpdatePhase"),
    "LiveUpdateStatus": ("schema", "LiveUpdateStatus"),
    "NativeFileEdit": ("schema", "NativeFileEdit"),
    "PlanReason": ("schema", "PlanReason"),
    "PreparedCandidate": ("schema", "PreparedCandidate"),
    "ProcessAction": ("schema", "ProcessAction"),
    "ProcessIdentity": ("schema", "ProcessIdentity"),
    "ProcessRole": ("schema", "ProcessRole"),
    "ProcessStageReport": ("schema", "ProcessStageReport"),
    "RankLiveUpdateExecutor": ("manager", "RankLiveUpdateExecutor"),
    "RefusalItem": ("schema", "RefusalItem"),
    "ResetHookRegistry": ("stages", "ResetHookRegistry"),
    "STAGE_MARKERS": ("recorder", "STAGE_MARKERS"),
    "SourceDiff": ("schema", "SourceDiff"),
    "SourceTreeStore": ("source_tree", "SourceTreeStore"),
    "StageMarkerSpec": ("recorder", "StageMarkerSpec"),
    "StageRebuilder": ("stages", "StageRebuilder"),
    "StageRecorder": ("recorder", "StageRecorder"),
    "StaleBaseDigestError": ("source_tree", "StaleBaseDigestError"),
    "StartupStage": ("schema", "StartupStage"),
    "SupervisorRecovery": ("manager", "SupervisorRecovery"),
    "SwapUndoHandle": ("swap", "SwapUndoHandle"),
    "TransactionResult": ("manager", "TransactionResult"),
    "UpdateLevel": ("schema", "UpdateLevel"),
    "UpdatePlan": ("schema", "UpdatePlan"),
    "WeightAction": ("schema", "WeightAction"),
    "WeightStorageCorruptedError": ("stages", "WeightStorageCorruptedError"),
    "WhenBusyPolicy": ("schema", "WhenBusyPolicy"),
    "WorkerControlTransport": ("manager", "WorkerControlTransport"),
    "WorkerStep": ("schema", "WorkerStep"),
    "WorkerStepReply": ("schema", "WorkerStepReply"),
    "build_update_plan": ("plan", "build_update_plan"),
    "decode_worker_step_reply": ("manager", "decode_worker_step_reply"),
    "digest_file_map": ("source_tree", "digest_file_map"),
    "format_live_update_req_output": ("manager", "format_live_update_req_output"),
    "get_process_recorder": ("recorder", "get_process_recorder"),
    "handle_scheduler_live_update_step": (
        "manager",
        "handle_scheduler_live_update_step",
    ),
    "validate_candidate_files": ("source_tree", "validate_candidate_files"),
    "validate_prepared_kernel_builds": ("kernels", "validate_prepared_kernel_builds"),
    "validate_relative_path": ("source_tree", "validate_relative_path"),
    "verify_stage_markers": ("table_check", "verify_stage_markers"),
}

__all__ = [
    "AddedModuleFunction",
    "ArchiveGraphAction",
    "AstBytecodeDiffer",
    "BackendLiveCapabilities",
    "BusyEngineError",
    "CodeDiffer",
    "CodeSwapper",
    "DerivedValueCheck",
    "EngineUpdateState",
    "EventLoopSupervisorHandoff",
    "FunctionEdit",
    "ImportBindingEdit",
    "InvalidSourcePathError",
    "KernelBuildArtifact",
    "KernelUpdateAdapter",
    "LiveGraphAction",
    "LiveUpdateCoordinator",
    "LiveUpdateEventLoopRestart",
    "LiveUpdatePhase",
    "LiveUpdateStatus",
    "NativeFileEdit",
    "PlanReason",
    "PreparedCandidate",
    "ProcessAction",
    "ProcessIdentity",
    "ProcessRole",
    "ProcessStageReport",
    "RankLiveUpdateExecutor",
    "RefusalItem",
    "ResetHookRegistry",
    "STAGE_MARKERS",
    "SourceDiff",
    "SourceTreeStore",
    "StageMarkerSpec",
    "StageRebuilder",
    "StageRecorder",
    "StaleBaseDigestError",
    "StartupStage",
    "SupervisorRecovery",
    "SwapUndoHandle",
    "TransactionResult",
    "UpdateLevel",
    "UpdatePlan",
    "WeightAction",
    "WeightStorageCorruptedError",
    "WhenBusyPolicy",
    "WorkerControlTransport",
    "WorkerStep",
    "WorkerStepReply",
    "build_update_plan",
    "decode_worker_step_reply",
    "digest_file_map",
    "format_live_update_req_output",
    "get_process_recorder",
    "handle_scheduler_live_update_step",
    "validate_candidate_files",
    "validate_prepared_kernel_builds",
    "validate_relative_path",
    "verify_stage_markers",
]


def __getattr__(name: str) -> Any:
    target = _EXPORT_MAP.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(f"{__name__}.{mod_name}")
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
