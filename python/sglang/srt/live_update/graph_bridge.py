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
    from sglang.srt.live_update.graph_op_policies import (
        build_cuda_jit_graph_swaps,
        classify_cuda_jit_communication,
    )

    driver.forget_functions()
    swaps, launchers = [], {}
    for build in builds:
        sid = build.name.removeprefix("cuda_jit:")
        prefix = f"cuda_jit/{sid}/"
        modules = {
            driver.func_module(driver.kernel_node_at(node).func)
            for entry in entries
            for site in entry.sites
            if site.op.startswith(prefix)
            for node in site.nodes
            if driver.is_kernel_node(node)
        }
        if len(modules) != 1 or any(
            key.startswith(prefix) for entry in entries for key in entry.record_errors
        ):
            raise GraphUpdateRefused("missing or ambiguous JIT module")
        previous, candidate = adapter.graph_bindings(build)
        mf = previous.manifest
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
        if not mapped or any(not m.canary_verified or m.mismatches for m in mapped):
            raise GraphUpdateRefused("unverified CUDA JIT specialization")
        swaps.extend(msgspec.structs.replace(m, source_modules=tuple(modules)) for m in mapped)
    return swaps, launchers, ()


def _map(adapter, plan, old, new, builds, entries):
    if len(new) != 1 or old.keys() != new.keys():
        raise GraphUpdateRefused("need one complete source mapping")
    path = next(iter(new))
    if not old[path] or not new[path]:
        raise GraphUpdateRefused("missing old or new source")
    if builds and all(b.family == "cuda_jit" for b in builds):
        if plan.kernel_paths != (path,) or plan.functions:
            raise GraphUpdateRefused("mixed CUDA JIT change")
        return _native(adapter.updater.adapters["cuda_jit"], builds, entries)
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
        return swaps, {}, tuple(owners.values())
    keys = [f.function for f in plan.functions]
    if plan.kernel_paths or not keys or any(k.partition("::")[0] != path for k in keys):
        raise GraphUpdateRefused("incomplete forward edit")
    pairs = forward.source_swaps(keys, old[path], new[path], entries)
    launchers = {getattr(s, "op", None) or s.region: fn for s, fn in pairs}
    if len(launchers) != len(pairs):
        raise GraphUpdateRefused("ambiguous launchers")
    return [s for s, _ in pairs], launchers, ()


def prepare(adapter, plan, old, new, builds):
    """Refusal before mutation is a vote for A2's ordinary all-rank capture."""
    if plan.rerun != (Stage.GRAPHS,) or plan.reset_slots or plan.reenter_event_loop:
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
        swaps, launchers, owners = _map(adapter, plan, old, new, builds, view.entries())
        decision = step.decide(plan=plan, swaps=swaps)
    except GraphUpdateRefused as exc:
        logger.info("Recapturing CUDA graphs: %s", exc)
        return None
    if decision.action not in (GraphAction.PATCH, GraphAction.REINSTANTIATE):
        logger.info("Recapturing CUDA graphs: %s", decision.reasons)
        return None
    return GraphEdit(step, decision, launchers, owners, ids)
