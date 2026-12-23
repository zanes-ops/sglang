"""Rank-local bridge between A2 transactions and the optional CUDA graph package.

Only the decision crosses the rank barrier. Bindings, graph nodes and undo
receipts belong to the worker and stay with the corresponding graph pool.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import msgspec
from sglang.srt.live_update.cuda_graph import forward, registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphUpdateRefused,
    KernelCommunication,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater
from sglang.srt.live_update.recorder import Stage

logger = logging.getLogger(__name__)


def recapture_policy():
    """Scope decisions to the active builds at the start of a serialized recapture."""
    from sglang.srt.live_update.cuda_graph.route_warp import is_local_route_warp
    from sglang.srt.live_update.cuda_jit_adapter import _RUNTIME
    from sglang.srt.live_update.graph_op_policies import classify_cuda_jit_communication

    # New bindings discovered during capture default to full recording.
    with _RUNTIME.lock:
        active = tuple(_RUNTIME.active.items())
    return registry.use_only(
        frozenset(
            f"cuda_jit/{sid}/{name}"
            for sid, binding in active
            if classify_cuda_jit_communication(binding.manifest)
            is not KernelCommunication.LOCAL
            and not is_local_route_warp(binding.manifest)
            for name in binding.manifest.exports
        )
    )


def serving_ids(runner):
    """Exclude the spare rollback slot and reject unknown graph containers."""
    ids = set()
    for name in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner"):
        active = getattr(runner, name, None)
        if active is None or active is runner.eager_runner:
            continue
        graphs = getattr(getattr(active, "backend", None), "_graphs", None)
        if not isinstance(graphs, dict) or not graphs:
            return set()
        for graph in graphs.values():
            parts = getattr(graph, "_segments", (graph,))
            if not isinstance(parts, (tuple, list)) or not parts or any(g is None for g in parts):
                return set()
            ids.update(map(id, parts))
    return ids


@dataclass
class GraphEdit:
    step: GraphStep
    decision: GraphPlan
    launchers: dict
    owners: tuple
    ids: set
    receipt: object = None

    def current(self, runner):
        return (
            self.ids == serving_ids(runner)
            and not self.step.updater.registry.unpatchable()
            and (self.receipt is None or self.step.is_latest(self.receipt))
        )

    def apply(self, runner):
        if self.receipt is not None or not self.current(runner):
            raise GraphUpdateRefused("serving graphs changed after the vote")
        if self.decision.action is GraphAction.KEEP:
            if self.step.graph_plan is not self.decision or self.step.rollback_error:
                raise GraphUpdateRefused("stale graph keep decision")
            # Recheck module coverage on the live templates and journal the inverse.
            self.receipt = self.step.rebuild()
            return
        self.receipt = self.step.commit_prepared(
            self.decision, op_impls=self.launchers, owners=self.owners
        )

    def undo(self, runner):
        if self.receipt is None or not self.current(runner):
            raise GraphUpdateRefused("lost graph rollback receipt")
        self.step.undo(expected=self.receipt)


def _native(adapter, builds, entries):
    """Connect the existing local JIT policies to the current graph inventory."""
    from sglang.srt.live_update.cuda_graph import driver, route_warp
    from sglang.srt.live_update.cuda_jit_adapter import _GraphLibraries
    from sglang.srt.live_update.graph_op_policies import (
        build_cuda_jit_graph_swaps,
        classify_cuda_jit_communication,
    )

    driver.forget_functions()
    swaps, launchers, unused = [], {}, set()
    for build in builds:
        sid = build.name.removeprefix("cuda_jit:")
        prefix = f"cuda_jit/{sid}/"
        if any(key.startswith(prefix) for entry in entries for key in entry.record_errors):
            raise GraphUpdateRefused("incomplete JIT recording")
        sites = [s for entry in entries for s in entry.sites if s.op.startswith(prefix)]
        previous, candidate = adapter.graph_bindings(build)
        mf = previous.manifest
        if not sites:
            # Identify the old CUmodule independently of Python call sites.
            # Its policy and the updater must both confirm it is absent.
            if any(
                classify_cuda_jit_communication(m) is not KernelCommunication.LOCAL
                for m in (mf, candidate.manifest)
            ):
                raise GraphUpdateRefused("uncertified JIT module")
            refs = _GraphLibraries().graph_kernels([previous.build])
            if len(refs) != 1 or not (module := driver.func_module(refs[0].func)):
                raise GraphUpdateRefused("missing JIT module anchor")
            modules = {module}
        else:
            modules = {
                driver.func_module(driver.kernel_node_at(node).func)
                for site in sites
                for node in site.nodes
                if driver.is_kernel_node(node)
            }
            if len(modules) != 1 or not all(modules):
                raise GraphUpdateRefused("missing or ambiguous JIT module")
        if route_warp.is_local_route_warp(mf):
            mapped = route_warp.build_route_warp_swaps(
                previous=mf,
                candidate=candidate.manifest,
                old_module=previous.module,
                new_module=candidate.module,
                old_modules=modules,
                entries=entries,
                communication=KernelCommunication.LOCAL,
            )
        else:
            mapped, impls = build_cuda_jit_graph_swaps(
                sid=sid,
                manifest=mf,
                old_module=previous.module,
                new_module=candidate.module,
                old_modules=modules,
                active_entries=entries,
                communication=classify_cuda_jit_communication(mf),
            )
            launchers.update(impls)
        if not sites:
            # None means the policy refused. Only an explicit empty mapping
            # certifies that no node needs changing.
            if mapped != []:
                raise GraphUpdateRefused("unverified graph coverage")
            unused.update(modules)
            continue
        if not mapped or any(not m.canary_verified or m.mismatches for m in mapped):
            raise GraphUpdateRefused("unverified CUDA JIT specialization")
        swaps.extend(msgspec.structs.replace(m, source_modules=tuple(modules)) for m in mapped)
    if unused and swaps:
        raise GraphUpdateRefused("mixed recorded and unrecorded JIT specializations")
    return swaps, launchers, tuple(sorted(unused))


def _map(adapter, plan, old, new, builds, entries):
    if len(new) != 1 or old.keys() != new.keys():
        raise GraphUpdateRefused("need one complete source mapping")
    path = next(iter(new))
    if not old[path] or not new[path]:
        raise GraphUpdateRefused("missing old or new source")
    if builds and all(b.family == "cuda_jit" for b in builds):
        if plan.kernel_paths != (path,) or plan.functions:
            raise GraphUpdateRefused("mixed CUDA JIT change")
        swaps, launchers, unused = _native(adapter.updater.adapters["cuda_jit"], builds, entries)
        return swaps, launchers, (), unused
    if builds:
        from sglang.srt.live_update.cuda_graph.triton_moe import (
            MOE_PATH,
            build_triton_moe_swaps,
            staged_moe_kernels,
        )

        if (
            path != MOE_PATH
            or len(builds) != 1
            or builds[0].family != "triton.jit"
            or builds[0].name != path
            or plan.functions
            or plan.kernel_paths != (path,)
        ):
            raise GraphUpdateRefused("no verified adapter for this kernel change")
        before, after = old[path].encode(), new[path].encode()
        with staged_moe_kernels(before, after, path, builds[0].digest) as candidate:
            swaps, owners = build_triton_moe_swaps(
                path=path,
                old_source=before,
                new_source=after,
                candidate=candidate,
                entries=entries,
                communication=KernelCommunication.LOCAL,
            )
        return swaps, {}, tuple(owners.values()), ()
    keys = [f.function for f in plan.functions]
    if plan.kernel_paths or not keys or any(k.partition("::")[0] != path for k in keys):
        raise GraphUpdateRefused("incomplete forward edit")
    pairs = forward.source_swaps(keys, old[path], new[path], entries)
    launchers = {getattr(s, "op", None) or s.region: fn for s, fn in pairs}
    if len(launchers) != len(pairs):
        raise GraphUpdateRefused("ambiguous launchers")
    return [s for s, _ in pairs], launchers, (), ()


def prepare(adapter, plan, old, new, builds):
    """Refusal before mutation is a vote for A2's ordinary all-rank capture."""
    if plan.rerun != (Stage.GRAPHS,) or plan.reset_slots:
        return None
    runner = adapter.runner
    ids = serving_ids(runner)
    if not ids:
        return None
    if adapter.graph_step is None:
        view = registry.GraphRegistryView(registry.get_registry(), lambda: serving_ids(runner))
        adapter.graph_step = GraphStep(CudaGraphUpdater(view))
    step = adapter.graph_step
    view = step.updater.registry
    if reasons := view.unpatchable():
        logger.info("Recapturing CUDA graphs: %s", reasons)
        return None
    try:
        swaps, launchers, owners, unused = _map(adapter, plan, old, new, builds, view.entries())
        decision = step.decide(plan=plan, swaps=swaps, verified_unused_modules=unused)
    except GraphUpdateRefused as exc:
        logger.info("Recapturing CUDA graphs: %s", exc)
        return None
    keep = decision.action is GraphAction.KEEP and unused and decision.source_modules == unused
    if not keep and decision.action not in (GraphAction.PATCH, GraphAction.REINSTANTIATE):
        logger.info("Recapturing CUDA graphs: %s", decision.reasons)
        return None
    return GraphEdit(step, decision, launchers, owners, ids)
