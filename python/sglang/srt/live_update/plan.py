# SPDX-License-Identifier: Apache-2.0
"""Multi-process level and artifact invalidation planner (#55337 1.4, 2.3, 2.4, 3.5)."""

from __future__ import annotations

from typing import Collection, Dict, List, Optional, Sequence, Set, Tuple

from sglang.srt.live_update.schema import (
    AddedModuleFunction,
    ArchiveGraphAction,
    ImportBindingEdit,
    LiveGraphAction,
    PlanReason,
    ProcessAction,
    ProcessIdentity,
    ProcessRole,
    ProcessStageReport,
    SourceDiff,
    StartupStage,
    UpdateLevel,
    UpdatePlan,
    WeightAction,
)
from sglang.srt.live_update.stages import BackendLiveCapabilities

_RESTART_STAGES: frozenset[StartupStage] = frozenset(
    {
        StartupStage.BOOT,
        StartupStage.LOAD_OTHER,
        StartupStage.CONSTRUCT,
        StartupStage.POOLS,
        StartupStage.POST_CAPTURE,
        StartupStage.SCHED_INIT,
    }
)
_FORWARD_STAGES: frozenset[StartupStage] = frozenset(
    {
        StartupStage.BACKENDS,
        StartupStage.GRAPHS,
        StartupStage.FORWARD,
    }
)


class _PlanAccumulator:
    """Mutable obligation accumulator strictly internal to one build_update_plan call."""

    def __init__(self) -> None:
        self.full_restart: bool = False
        self.warm_restart: bool = False
        self.reload_weights: bool = False
        self.live_forward: bool = False
        self.live_runtime: bool = False
        self.backends_rerun: bool = False
        self.invalidate_archive: bool = False
        self.reasons: List[PlanReason] = []

    def escalate_role(self, role: ProcessRole, reason: PlanReason) -> None:
        if role == ProcessRole.HTTP:
            self.full_restart = True
        else:
            self.warm_restart = True
        self.reasons.append(reason)


def _validate_quorum(
    reports: Sequence[ProcessStageReport],
    expected_participants: Collection[ProcessIdentity],
) -> Dict[Tuple[ProcessRole, int], ProcessStageReport]:
    if not expected_participants:
        raise ValueError("expected_participants must not be empty")

    by_slot: Dict[Tuple[ProcessRole, int], ProcessStageReport] = {}
    for rep in reports:
        slot = (rep.identity.role, rep.identity.rank)
        if slot in by_slot:
            raise RuntimeError(f"Duplicate stage report for {slot}")
        if rep.error is not None:
            raise RuntimeError(
                f"Participant {rep.identity} reported error: {rep.error}"
            )
        by_slot[slot] = rep

    for exp in expected_participants:
        slot = (exp.role, exp.rank)
        got = by_slot.get(slot)
        if got is None:
            raise RuntimeError(f"Missing stage report from {exp}")
        if got.identity.pid != exp.pid or got.identity.generation != exp.generation:
            raise RuntimeError(
                f"Participant generation mismatch for {slot}: expected {exp}, got {got.identity}"
            )

    if len(by_slot) != len(set(expected_participants)):
        unexpected = set(by_slot) - {(e.role, e.rank) for e in expected_participants}
        raise RuntimeError(f"Unexpected stage report(s): {sorted(unexpected)}")
    return by_slot


def _resolve_added_function_stages(
    added: Sequence[AddedModuleFunction],
    known_stages: Dict[str, Set[StartupStage]],
) -> Tuple[Dict[str, Set[StartupStage]], List[PlanReason]]:
    added_map = {fn.key: fn for fn in added}
    resolved: Dict[str, Set[StartupStage]] = {fn.key: set() for fn in added}
    reasons: List[PlanReason] = []

    for fn in sorted(added, key=lambda x: x.key):
        if fn.has_unknown_callers or not fn.caller_keys:
            reasons.append(
                PlanReason(
                    symbol=fn.key,
                    role=ProcessRole.SCHEDULER_RANK,
                    detail="added helper has unknown or empty callers",
                )
            )
            continue
        for caller in fn.caller_keys:
            if caller not in known_stages and caller not in added_map:
                reasons.append(
                    PlanReason(
                        symbol=fn.key,
                        role=ProcessRole.SCHEDULER_RANK,
                        detail=f"added helper references unobserved caller {caller}",
                    )
                )

    changed = True
    while changed:
        changed = False
        for fn in added:
            acc = set(resolved[fn.key])
            for caller in fn.caller_keys:
                if caller in known_stages:
                    acc.update(known_stages[caller])
                elif caller in resolved:
                    acc.update(resolved[caller])
            if acc != resolved[fn.key]:
                resolved[fn.key] = acc
                changed = True

    for key in sorted(resolved):
        if not resolved[key] and not any(r.symbol == key for r in reasons):
            reasons.append(
                PlanReason(
                    symbol=key,
                    role=ProcessRole.SCHEDULER_RANK,
                    detail="added helper callers have no observed execution stage",
                )
            )
    return resolved, reasons


def _check_non_rank_module_edits(
    diff: SourceDiff,
    rep: ProcessStageReport,
    loaded: Set[str],
    acc: _PlanAccumulator,
) -> None:
    role = rep.identity.role
    if role not in (ProcessRole.HTTP, ProcessRole.DETOKENIZER):
        return
    for ref in diff.refusals:
        if ref.path in loaded:
            acc.escalate_role(
                role,
                PlanReason(
                    symbol=f"{ref.path}::{ref.symbol}",
                    role=role,
                    detail=f"structural edit in {role.value}-loaded module: {ref.detail}",
                ),
            )
    for path in diff.deleted_files:
        if path in loaded:
            acc.escalate_role(
                role,
                PlanReason(
                    symbol=path,
                    role=role,
                    detail=f"deleted module was loaded by {role.value} process",
                ),
            )
    for imp in diff.import_edits:
        if imp.path not in loaded:
            continue
        if imp.used_only_by_qualnames:
            owned_by_proc = any(
                f"{imp.path}::{qn}" in rep.function_stages
                or f"{imp.path}::{qn}" in rep.registered_symbols
                for qn in imp.used_only_by_qualnames
            )
            if not owned_by_proc:
                continue
        acc.escalate_role(
            role,
            PlanReason(
                symbol=f"{imp.path}::{imp.bound_name}",
                role=role,
                detail=f"import binding edit in {role.value}-loaded module",
            ),
        )


def _collect_process_obligations(
    diff: SourceDiff,
    by_slot: Dict[Tuple[ProcessRole, int], ProcessStageReport],
    acc: _PlanAccumulator,
) -> Dict[str, Set[StartupStage]]:
    rank_stages_by_fn: Dict[str, Set[StartupStage]] = {}
    affected = set(diff.all_touched_files())

    for (_, _), rep in sorted(
        by_slot.items(), key=lambda kv: (kv[0][0].value, kv[0][1])
    ):
        role = rep.identity.role
        loaded = set(rep.loaded_files)
        registered = set(rep.registered_symbols)

        for path in sorted(affected & set(rep.uncovered_boot_files)):
            acc.escalate_role(
                role,
                PlanReason(
                    symbol=path,
                    role=role,
                    stage=StartupStage.BOOT,
                    detail="file imported before stage recorder was armed",
                ),
            )

        if not rep.coverage_complete and (affected & loaded or not loaded and affected):
            acc.escalate_role(
                role,
                PlanReason(
                    symbol="coverage_incomplete",
                    role=role,
                    detail="incomplete stage coverage on affected process",
                ),
            )

        _check_non_rank_module_edits(diff, rep, loaded, acc)

        for edit in diff.function_edits:
            stages = set(rep.function_stages.get(edit.key, ()))
            if edit.key in registered and role in (
                ProcessRole.HTTP,
                ProcessRole.DETOKENIZER,
            ):
                acc.escalate_role(
                    role,
                    PlanReason(
                        symbol=edit.key,
                        role=role,
                        detail=f"edited callable registered in {role.value} process",
                    ),
                )
            if not stages:
                continue
            if role in (ProcessRole.HTTP, ProcessRole.DETOKENIZER):
                acc.escalate_role(
                    role,
                    PlanReason(
                        symbol=edit.key,
                        role=role,
                        detail=f"edited function executed in {role.value} process",
                    ),
                )
            elif role == ProcessRole.WEIGHT_DAEMON and StartupStage.WEIGHTS in stages:
                acc.reload_weights = True
                acc.warm_restart = True
                acc.reasons.append(
                    PlanReason(
                        symbol=edit.key,
                        role=ProcessRole.WEIGHT_DAEMON,
                        stage=StartupStage.WEIGHTS,
                        detail="edited function executed during daemon weight load",
                    )
                )
            elif role == ProcessRole.SCHEDULER_RANK:
                rank_stages_by_fn.setdefault(edit.key, set()).update(stages)

    return rank_stages_by_fn


def _classify_one_rank_fn(
    fn_key: str,
    stages: Set[StartupStage],
    *,
    runtime_live_ok: bool,
    acc: _PlanAccumulator,
) -> None:
    if stages & _FORWARD_STAGES:
        acc.invalidate_archive = True

    if StartupStage.WEIGHTS in stages:
        acc.reload_weights = True
        acc.warm_restart = True
        acc.reasons.append(
            PlanReason(
                symbol=fn_key,
                role=ProcessRole.SCHEDULER_RANK,
                stage=StartupStage.WEIGHTS,
                detail="ran during weight loading",
            )
        )
        return

    restart_hit = stages & _RESTART_STAGES
    if restart_hit:
        acc.warm_restart = True
        first_stage = sorted(restart_hit, key=lambda s: s.value)[0]
        acc.reasons.append(
            PlanReason(
                symbol=fn_key,
                role=ProcessRole.SCHEDULER_RANK,
                stage=first_stage,
                detail="ran in one-time startup stage",
            )
        )
        return

    if not stages:
        if runtime_live_ok:
            acc.live_runtime = True
            acc.reasons.append(
                PlanReason(
                    symbol=fn_key,
                    role=ProcessRole.SCHEDULER_RANK,
                    stage=StartupStage.SERVE,
                    detail="unobserved rank function escalated to runtime loop bounce + KV flush",
                )
            )
        else:
            acc.warm_restart = True
            acc.reasons.append(
                PlanReason(
                    symbol=fn_key,
                    role=ProcessRole.SCHEDULER_RANK,
                    detail="unobserved function requires warm restart until Part 5",
                )
            )
        return

    in_serve = StartupStage.SERVE in stages
    in_fwd = bool(stages & _FORWARD_STAGES)
    if StartupStage.BACKENDS in stages:
        acc.backends_rerun = True

    if in_serve and not runtime_live_ok:
        acc.warm_restart = True
        acc.reasons.append(
            PlanReason(
                symbol=fn_key,
                role=ProcessRole.SCHEDULER_RANK,
                stage=StartupStage.SERVE,
                detail="event-loop stage edit requires warm restart until Part 5",
            )
        )
        return

    if in_fwd:
        acc.live_forward = True
    if in_serve:
        acc.live_runtime = True
    chosen_stage = (
        StartupStage.BACKENDS
        if StartupStage.BACKENDS in stages
        else (StartupStage.GRAPHS if in_fwd else StartupStage.SERVE)
    )
    acc.reasons.append(
        PlanReason(
            symbol=fn_key,
            role=ProcessRole.SCHEDULER_RANK,
            stage=chosen_stage,
            detail="live stage rebuild",
        )
    )


def _evaluate_rank_imports(
    imports: Sequence[ImportBindingEdit],
    combined_fn_stages: Dict[str, Set[StartupStage]],
    *,
    runtime_live_ok: bool,
    acc: _PlanAccumulator,
) -> None:
    """Evaluate every ImportBindingEdit independently so another edit cannot mask it."""
    for imp in imports:
        sym = f"{imp.path}::{imp.bound_name or imp.module_path}"
        if not imp.used_only_by_qualnames:
            acc.warm_restart = True
            acc.reasons.append(
                PlanReason(
                    symbol=sym,
                    role=ProcessRole.SCHEDULER_RANK,
                    detail="import edit not proven scoped to live-swappable functions",
                )
            )
            continue
        for qn in imp.used_only_by_qualnames:
            fn_key = f"{imp.path}::{qn}"
            if fn_key not in combined_fn_stages:
                acc.warm_restart = True
                acc.reasons.append(
                    PlanReason(
                        symbol=sym,
                        role=ProcessRole.SCHEDULER_RANK,
                        detail=f"import edit references non-edited or unknown callable {fn_key}",
                    )
                )
                break
            _classify_one_rank_fn(
                fn_key,
                combined_fn_stages[fn_key],
                runtime_live_ok=runtime_live_ok,
                acc=acc,
            )


def _apply_digest_and_backend_gates(
    *,
    active_weight_digest: str,
    candidate_weight_digest: str,
    active_forward_digest: str,
    candidate_forward_digest: str,
    kernel_targets: Sequence[str],
    rebind_backends_for_kernels: bool,
    backend_capabilities: Optional[BackendLiveCapabilities],
    acc: _PlanAccumulator,
) -> None:
    if kernel_targets:
        acc.live_forward = True
        acc.invalidate_archive = True
        if rebind_backends_for_kernels:
            acc.backends_rerun = True
        for uri in kernel_targets:
            acc.reasons.append(
                PlanReason(
                    symbol=uri,
                    role=ProcessRole.SCHEDULER_RANK,
                    stage=StartupStage.GRAPHS,
                    detail="native kernel target rebuild",
                )
            )

    if (
        not active_weight_digest
        or not candidate_weight_digest
        or active_weight_digest != candidate_weight_digest
    ):
        acc.reload_weights = True
        acc.warm_restart = True
        acc.reasons.append(
            PlanReason(
                symbol="weight_code_digest",
                role=ProcessRole.WEIGHT_DAEMON,
                stage=StartupStage.WEIGHTS,
                detail="weight production boundary digest changed or missing",
            )
        )

    forward_changed = (
        not active_forward_digest
        or not candidate_forward_digest
        or active_forward_digest != candidate_forward_digest
    )
    if forward_changed or acc.reload_weights or acc.live_forward:
        acc.invalidate_archive = True
    if forward_changed and not (acc.full_restart or acc.warm_restart):
        acc.live_forward = True

    if acc.live_forward and not (acc.full_restart or acc.warm_restart):
        if backend_capabilities is None:
            acc.warm_restart = True
            acc.reasons.append(
                PlanReason(
                    symbol="backend_capabilities",
                    role=ProcessRole.SCHEDULER_RANK,
                    stage=StartupStage.GRAPHS,
                    detail="attention backend live capabilities not certified",
                )
            )
        elif (
            acc.backends_rerun
            and not backend_capabilities.supports_live_backend_rebuild
        ):
            acc.warm_restart = True
            acc.reasons.append(
                PlanReason(
                    symbol=backend_capabilities.backend_name,
                    role=ProcessRole.SCHEDULER_RANK,
                    stage=StartupStage.BACKENDS,
                    detail="attention backend not certified for live rebuild",
                )
            )
        elif not backend_capabilities.supports_graph_state_reset:
            acc.warm_restart = True
            acc.reasons.append(
                PlanReason(
                    symbol=backend_capabilities.backend_name,
                    role=ProcessRole.SCHEDULER_RANK,
                    stage=StartupStage.GRAPHS,
                    detail="attention backend not certified for live graph reset",
                )
            )


def build_update_plan(
    *,
    diff: SourceDiff,
    reports: Sequence[ProcessStageReport],
    expected_participants: Collection[ProcessIdentity],
    active_weight_digest: str,
    candidate_weight_digest: str,
    active_forward_digest: str,
    candidate_forward_digest: str,
    kernel_targets: Sequence[str] = (),
    unmapped_native_files: Sequence[str] = (),
    rebind_backends_for_kernels: bool = False,
    backend_capabilities: Optional[BackendLiveCapabilities] = None,
    allow_live_runtime: bool = False,
    event_loop_handoff_ready: bool = False,
) -> UpdatePlan:
    """Fold source diff, per-process stage records, and producer digests into an UpdatePlan."""
    by_slot = _validate_quorum(reports, expected_participants)
    acc = _PlanAccumulator()
    runtime_live_ok = allow_live_runtime and event_loop_handoff_ready

    rank_stages_by_fn = _collect_process_obligations(diff, by_slot, acc)

    for ref in diff.refusals:
        acc.warm_restart = True
        acc.reasons.append(
            PlanReason(
                symbol=f"{ref.path}::{ref.symbol}",
                role=ProcessRole.SCHEDULER_RANK,
                detail=ref.detail,
            )
        )
    for del_path in diff.deleted_files:
        acc.warm_restart = True
        acc.reasons.append(
            PlanReason(
                symbol=del_path,
                role=ProcessRole.SCHEDULER_RANK,
                detail="file deletion requires warm restart",
            )
        )
    for native_path in unmapped_native_files:
        acc.full_restart = True
        acc.reasons.append(
            PlanReason(
                symbol=native_path,
                role=ProcessRole.SCHEDULER_RANK,
                detail="native edit without live-updatable build recipe",
            )
        )
    if diff.native_edits and not kernel_targets and not unmapped_native_files:
        acc.warm_restart = True
        acc.reasons.append(
            PlanReason(
                symbol=diff.native_edits[0].path,
                role=ProcessRole.SCHEDULER_RANK,
                detail="native file changed with no active specialization recorded",
            )
        )

    added_stages, added_reasons = _resolve_added_function_stages(
        diff.added_functions, rank_stages_by_fn
    )
    if added_reasons:
        acc.warm_restart = True
        acc.reasons.extend(added_reasons)

    combined_fn_stages: Dict[str, Set[StartupStage]] = {
        edit.key: rank_stages_by_fn.get(edit.key, set()) for edit in diff.function_edits
    }
    for key, st in added_stages.items():
        if st:
            combined_fn_stages[key] = st

    for fn_key, stages in sorted(combined_fn_stages.items()):
        _classify_one_rank_fn(fn_key, stages, runtime_live_ok=runtime_live_ok, acc=acc)

    _evaluate_rank_imports(
        diff.import_edits,
        combined_fn_stages,
        runtime_live_ok=runtime_live_ok,
        acc=acc,
    )
    _apply_digest_and_backend_gates(
        active_weight_digest=active_weight_digest,
        candidate_weight_digest=candidate_weight_digest,
        active_forward_digest=active_forward_digest,
        candidate_forward_digest=candidate_forward_digest,
        kernel_targets=kernel_targets,
        rebind_backends_for_kernels=rebind_backends_for_kernels,
        backend_capabilities=backend_capabilities,
        acc=acc,
    )
    return _finalize_plan(diff, kernel_targets, acc)


def _finalize_plan(
    diff: SourceDiff,
    kernel_targets: Sequence[str],
    acc: _PlanAccumulator,
) -> UpdatePlan:
    weight_action = (
        WeightAction.RELOAD_WEIGHTS if acc.reload_weights else WeightAction.KEEP_WEIGHTS
    )
    archive_action = (
        ArchiveGraphAction.INVALIDATE
        if acc.invalidate_archive
        else ArchiveGraphAction.KEEP
    )

    if acc.full_restart:
        process_action = ProcessAction.FULL_RESTART
        level = UpdateLevel.FULL_RESTART
        live_graph = LiveGraphAction.KEEP
        stages: Tuple[StartupStage, ...] = ()
    elif acc.warm_restart:
        process_action = ProcessAction.WARM_RESTART
        level = (
            UpdateLevel.WEIGHT
            if weight_action == WeightAction.RELOAD_WEIGHTS
            else UpdateLevel.WARM_RESTART
        )
        live_graph = LiveGraphAction.KEEP
        stages = ()
    elif acc.live_forward:
        process_action = ProcessAction.LIVE_FORWARD
        level = UpdateLevel.MODEL_FORWARD
        live_graph = LiveGraphAction.RECAPTURE_ALL
        seq = []
        if acc.backends_rerun:
            seq.append(StartupStage.BACKENDS)
        seq.append(StartupStage.GRAPHS)
        if acc.live_runtime:
            seq.append(StartupStage.SERVE)
        stages = tuple(seq)
    elif acc.live_runtime:
        process_action = ProcessAction.LIVE_RUNTIME
        level = UpdateLevel.RUNTIME
        live_graph = LiveGraphAction.KEEP
        stages = (StartupStage.SERVE,)
    else:
        process_action = ProcessAction.NOOP
        level = UpdateLevel.NOOP
        live_graph = LiveGraphAction.KEEP
        stages = ()

    return UpdatePlan(
        base_digest=diff.base_digest,
        candidate_digest=diff.candidate_digest,
        level=level,
        process_action=process_action,
        weight_action=weight_action,
        live_graph_action=live_graph,
        archive_graph_action=archive_action,
        stages_to_rerun=stages,
        kernel_targets=tuple(kernel_targets),
        reasons=tuple(acc.reasons),
    )
