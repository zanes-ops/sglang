# SPDX-License-Identifier: Apache-2.0
"""Certified operator policies and fail-closed canary builders for CUDA Graph reuse.

Every adapter policy here is strictly fail-closed:
- Unknown or collective kernels return ``KernelCommunication.UNKNOWN`` (forces RECAPTURE).
- Every ``KernelSwap`` / ``OpSwap`` returned MUST have ``canary_verified=True`` and
  empty ``mismatches`` against independent non-zero finite scratch inputs.
- PDL edges are NEVER preserved unless verified at every distinct captured shape
  (otherwise ``pdl_safe=False``, which lets PR #57046's planner cleanly upgrade to
  ``REINSTANTIATE`` with serialized input dependencies).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Optional, Sequence

import msgspec

from sglang.srt.live_update.cuda_graph.spec import (
    GraphSwap,
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    OpSwap,
    is_collective,
)

logger = logging.getLogger(__name__)

# Certified local CUDA JIT source families (relative to python/sglang/).
_LOCAL_CUDA_JIT_PREFIXES = (
    "kernels/jit/csrc/elementwise/activation.cuh",
    "kernels/jit/csrc/elementwise/rmsnorm.cuh",
    "kernels/jit/csrc/sampling/argmax.cuh",
)

# Exports that are known to participate in collectives or unsupported alias/quant paths.
_REFUSED_EXPORT_SUBSTRINGS = (
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "quant",
    "filtered",
    "sorted",
    "rounding",
    "table",
)


def classify_cuda_jit_communication(manifest: Any) -> KernelCommunication:
    """Metadata-only communication classification for a ``JitManifest`` (no GPU launches)."""
    if manifest is None or getattr(manifest, "refusal", ""):
        return KernelCommunication.UNKNOWN
    deps = tuple(rel for rel, _ in getattr(manifest, "deps", ()))
    exports = tuple(getattr(manifest, "exports", ()))
    if not deps or not exports:
        return KernelCommunication.UNKNOWN
    if any(is_collective(exp) for exp in exports):
        return KernelCommunication.UNKNOWN
    # Check whether the primary source unit is one of our certified local families.
    spec_json = getattr(manifest, "spec_json", "") or ""
    if any(is_collective(dep) for dep in deps):
        return KernelCommunication.UNKNOWN
    for pfx in _LOCAL_CUDA_JIT_PREFIXES:
        stem = pfx.split("kernels/jit/csrc/", 1)[-1]
        if pfx in deps or stem in spec_json:
            return KernelCommunication.LOCAL
    return KernelCommunication.UNKNOWN


def _is_dense_activation_manifest(manifest: Any) -> bool:
    deps = tuple(rel for rel, _ in getattr(manifest, "deps", ()))
    exports = tuple(getattr(manifest, "exports", ()))
    return (
        "kernels/jit/csrc/elementwise/activation.cuh" in deps
        and "run_activation" in exports
    )


def _is_rmsnorm_manifest(manifest: Any) -> bool:
    deps = tuple(rel for rel, _ in getattr(manifest, "deps", ()))
    return "kernels/jit/csrc/elementwise/rmsnorm.cuh" in deps


def _extract_module_kernel_nodes(
    active_entries: Sequence[Any], old_modules: set[int]
) -> list[Any]:
    """Return every KernelNode across ``active_entries`` whose CUmodule is in ``old_modules``."""
    from sglang.srt.live_update.cuda_graph import driver

    hits = []
    for entry in active_entries:
        for k in driver.kernel_nodes(entry.template):
            if driver.func_module(k.func) in old_modules:
                hits.append(k)
    return hits


def _make_nonzero_scratch_leaf(leaf: Any) -> Any:
    """Create non-zero finite scratch tensors matching TensorMeta layout for safe canaries."""
    import torch
    from sglang.srt.live_update.cuda_graph.registry import TensorMeta

    if not isinstance(leaf, TensorMeta):
        return leaf
    device = f"cuda:{leaf.device_index}"
    if 0 in leaf.shape:
        return torch.empty(leaf.shape, dtype=leaf.dtype, device=device)
    numel = leaf.storage_numel()
    if leaf.dtype.is_floating_point:
        buf = torch.randn(numel, dtype=torch.float32, device=device).to(leaf.dtype)
        # Avoid exact zeros so scale/weight/division kernels are genuinely exercised.
        buf = torch.where(buf == 0, torch.ones_like(buf) * 0.25, buf)
    else:
        buf = torch.zeros(numel, dtype=leaf.dtype, device=device)
    return buf.as_strided(leaf.shape, leaf.stride)


def _make_nonzero_scratch(value: Any) -> Any:
    from sglang.srt.live_update.cuda_graph.registry import _map_argument

    return _map_argument(value, _make_nonzero_scratch_leaf)


_FATAL_CUDA_TOKENS = (
    "illegal memory access",
    "illegal address",
    "device-side assert",
    "cudaerrorillegaladdress",
    "nccl",
    "communicator",
)


def _reraise_if_fatal(exc: BaseException) -> None:
    low = str(exc).lower()
    if any(tok in low for tok in _FATAL_CUDA_TOKENS):
        raise exc


def _has_recorded_sid_sites(active_entries: Sequence[Any], sid: str) -> bool:
    pfx = f"cuda_jit/{sid}/"
    return any(
        not site.region_signature and site.op.startswith(pfx)
        for entry in active_entries
        for site in entry.sites
    )


def _same_activation_arg_layout(
    old_fn: Callable,
    new_fn: Callable,
    x: Any,
    out: Any,
    op_name: str,
) -> bool:
    """Verify old & new dense activation launchers emit identical normalized argument bytes
    BEFORE any repointed canary launch (prevents NULL/corrupt writes on same-size ABI swaps)."""
    import torch
    from sglang.srt.live_update.cuda_graph import arguments, driver
    from sglang.srt.live_update.cuda_graph.registry import get_registry

    slots = {int(x.data_ptr()): 0, int(out.data_ptr()): 1}

    def _cap_norm(fn: Callable):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with get_registry().suspended(), torch.cuda.graph(g):
            fn(x, out, op_name)
        nodes = driver.kernel_nodes(driver.as_graph(g.raw_cuda_graph()))
        if len(nodes) != 1:
            return None
        # Copy argument bytes BEFORE `g` goes out of scope (driver owns kernelParams!).
        return arguments.OwnedArgs(nodes[0]).normalized(slots)

    try:
        norm_old = _cap_norm(old_fn)
        norm_new = _cap_norm(new_fn)
        return norm_old is not None and norm_old == norm_new
    except Exception as exc:
        _reraise_if_fatal(exc)
        return False


def _silu_rounding_tables_active() -> bool:
    import sys

    act_mod = sys.modules.get("sglang.kernels.ops.activation.activation")
    if act_mod is None:
        return False
    tables = getattr(act_mod, "_silu_rounding_tables", None)
    return isinstance(tables, dict) and bool(tables)


def build_dense_activation_swaps(
    *,
    sid: str,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    active_entries: Sequence[Any],
    communication: KernelCommunication,
) -> tuple[Optional[list[GraphSwap]], dict[str, Callable]]:
    """Build verified ``KernelSwap`` (or fallback ``OpSwap``) for dense ``activation.cuh``.

    Checks every distinct captured ``(rows, cols)`` shape via ``activation_site(k)``.
    If all captured nodes of ``old_modules`` are dense activations and ABI + canary
    pass, returns a verified ``KernelSwap`` (preserving PDL only if ``activation_pdl_canary``
    passes at every captured shape, otherwise ``pdl_safe=False`` -> ``REINSTANTIATE``).
    If ABI changed but recorded ``OpSite``s cover all nodes of ``old_modules``, tries a
    verified ``OpSwap`` with non-zero finite scratch inputs. Otherwise returns ``(None, {})``
    to fail closed into ``RECAPTURE``.
    """
    import torch
    from sglang.srt.live_update.cuda_graph import driver
    from sglang.srt.live_update.cuda_graph.capture import probe
    from sglang.srt.live_update.cuda_graph.kernel_swap import (
        activation_pdl_canary,
        activation_site,
        canary,
        swap_from_probes,
    )
    from sglang.srt.live_update.cuda_graph.op_swap import verify_op_swap

    if _silu_rounding_tables_active():
        # Rounding lookup tables are precomputed by the old activation build; force RECAPTURE
        # so teardown clears _silu_rounding_tables and rebuilds them with the new kernel.
        return None, {}

    nodes = _extract_module_kernel_nodes(active_entries, old_modules)
    if not nodes:
        if _has_recorded_sid_sites(active_entries, sid):
            # Recorded OpSite exists for this SID but no CUmodule matched (context mismatch): fail closed!
            return None, {}
        # Verified unused in active serving graphs (caller handles KEEP via verified_unused_modules).
        return [], {}

    old_fn = getattr(old_module, "run_activation", None)
    new_fn = getattr(new_module, "run_activation", None)
    if not callable(old_fn) or not callable(new_fn):
        return None, {}

    # Discover dtype and op_name from recorded OpSites (if present) or fallback to manifest.
    op_id = f"cuda_jit/{sid}/run_activation"
    recorded_sites = [
        site
        for entry in active_entries
        for site in entry.sites
        if not site.region_signature and site.op == op_id
    ]

    # Determine unique (op_name, dtype) pairs from recorded OpSites.
    site_modes: set[tuple[str, torch.dtype]] = set()
    for s in recorded_sites:
        if len(s.args) >= 3 and isinstance(s.args[2], str):
            site_modes.add((s.args[2], s.args[0].dtype))

    # Require every captured node from old_modules to be a dense act_and_mul_kernel.
    try:
        captured_sites_by_func: dict[int, set[tuple[int, int, Any]]] = {}
        for k in nodes:
            captured_sites_by_func.setdefault(k.func, set()).add(activation_site(k))
    except GraphUpdateRefused:
        return None, {}

    if not site_modes:
        # Fallback if no OpSite was recorded (e.g. direct call without proxy recording):
        # fail closed rather than guessing op_name/dtype.
        return None, {}

    # Try KernelSwap first (fast in-place PATCH via cuGraphExecUpdate when ABI matches!).
    swaps: list[GraphSwap] = []
    covered_funcs: set[int] = set()
    for op_name, dtype in sorted(site_modes, key=lambda x: (x[0], str(x[1]))):
        # Gather shapes from recorded sites matching this (op_name, dtype).
        shapes: set[tuple[int, int]] = set()
        for s in recorded_sites:
            if len(s.args) >= 3 and s.args[2] == op_name and s.args[0].dtype == dtype:
                shapes.add((int(s.args[0].shape[0]), int(s.args[0].shape[1])))
        if not shapes:
            continue
        sorted_shapes = sorted(shapes)

        def _make_pair(rows: int, cols: int, _op: str = op_name, _dt: torch.dtype = dtype):
            x = torch.randn(rows, cols, device="cuda", dtype=_dt)
            a = torch.empty(rows, cols // 2, device="cuda", dtype=_dt)
            b = torch.empty(rows, cols // 2, device="cuda", dtype=_dt)

            def _old():
                old_fn(x, a, _op)
                return a

            def _new():
                new_fn(x, b, _op)
                return b

            return x, _old, _new

        probe_pairs = [_make_pair(r, c) for r, c in sorted_shapes]
        try:
            swap = swap_from_probes(
                [o for _, o, _ in probe_pairs],
                [n for _, _, n in probe_pairs],
                communication=communication,
                infer_launch=True,
                pdl_safe=False,
            )
        except (GraphUpdateRefused, ValueError, RuntimeError) as exc:
            _reraise_if_fatal(exc)
            swap = None

        if swap is not None and swap.old.func in captured_sites_by_func:
            # Verify old & new actually resolve to distinct CUfunctions and log sample diff.
            sample_r, sample_c = sorted_shapes[0]
            chk_x = torch.randn(sample_r, sample_c, device="cuda", dtype=dtype)
            chk_old = torch.empty(sample_r, sample_c // 2, device="cuda", dtype=dtype)
            chk_new = torch.empty(sample_r, sample_c // 2, device="cuda", dtype=dtype)
            old_fn(chk_x, chk_old, op_name)
            new_fn(chk_x, chk_new, op_name)
            torch.cuda.synchronize()
            max_diff = float((chk_old.float() - chk_new.float()).abs().max().item())
            logger.info(
                "live_update dense_activation probe: sid=%s op=%s old_func=%#x(mod=%#x) new_func=%#x(mod=%#x) max_diff=%.6g",
                sid,
                op_name,
                swap.old.func,
                driver.func_module(swap.old.func),
                swap.new.func,
                driver.func_module(swap.new.func),
                max_diff,
            )
            if swap.old.func == swap.new.func:
                logger.warning(
                    "live_update dense_activation: old and new resolved to identical CUfunction %#x; refusing KernelSwap",
                    swap.old.func,
                )
                swap = None
            elif not _same_activation_arg_layout(
                old_fn, new_fn, chk_x, chk_old, op_name
            ):
                swap = None

        if swap is not None and swap.old.func in captured_sites_by_func:
            req_sites = captured_sites_by_func[swap.old.func]
            checked: set[tuple[int, int, Any]] = set()
            bad: list[str] = []
            keep_pdl = bool(req_sites)
            pdl_sig = None
            all_shapes = sorted({(r, c) for r, c, _ in req_sites} | shapes)
            try:
                for r, c in all_shapes:
                    x, o_call, n_call = _make_pair(r, c)
                    p_old = probe(o_call, communication=communication)
                    p_new = probe(n_call, communication=communication)
                    if (
                        len(p_old) != 1
                        or len(p_new) != 1
                        or p_old[0][0] != swap.old
                        or p_new[0][0] != swap.new
                    ):
                        raise GraphUpdateRefused(
                            f"activation specialization mismatch at {r}x{c}"
                        )
                    src_l, dst_l = p_old[0][1], p_new[0][1]
                    if swap.launch is None and src_l != dst_l:
                        raise GraphUpdateRefused(
                            f"activation launch changed at {r}x{c}"
                        )
                    chk_out = torch.empty(r, c // 2, device="cuda", dtype=dtype)
                    if not _same_activation_arg_layout(
                        old_fn, new_fn, x, chk_out, op_name
                    ):
                        raise GraphUpdateRefused(
                            f"activation argument layout changed at {r}x{c}"
                        )
                    bad.extend(
                        canary(
                            [o_call],
                            [n_call],
                            communication=communication,
                            launch=swap.launch,
                            labels=[f"{r}x{c}"],
                        )
                    )
                    if keep_pdl and (r, c) in {(rr, cc) for rr, cc, _ in req_sites}:
                        resolved = (
                            swap.launch.resolve(src_l) if swap.launch else src_l
                        )
                        try:
                            observed = (
                                activation_pdl_canary(
                                    x,
                                    n_call,
                                    swap.new,
                                    dst_l,
                                    communication=communication,
                                )
                                if resolved == dst_l and not bad
                                else None
                            )
                        except GraphUpdateRefused:
                            observed = None
                        keep_pdl = observed is not None and (
                            pdl_sig is None or pdl_sig == observed
                        )
                        pdl_sig = observed if keep_pdl else None
                    checked.add((r, c, src_l))
                if not bad and req_sites <= checked:
                    verified_swap = msgspec.structs.replace(
                        swap,
                        mismatches=(),
                        canary_verified=True,
                        pdl_safe=keep_pdl,
                        verified_pdl=pdl_sig,
                        verified_activations=tuple(
                            sorted(req_sites, key=lambda item: item[:2])
                        ),
                    )
                    swaps.append(verified_swap)
                    covered_funcs.add(swap.old.func)
                    continue
            except (GraphUpdateRefused, ValueError, RuntimeError) as exc:
                _reraise_if_fatal(exc)
                pass

    # If KernelSwap covered every captured CUfunction in old_modules, return them!
    if swaps and covered_funcs == set(captured_sites_by_func):
        return swaps, {}

    # Fallback: try OpSwap if recorded_sites cover EVERY captured node of old_modules
    # (handles ABI / parameter struct changes cleanly via relaunch + splice!).
    recorded_node_ids = {int(n) for s in recorded_sites for n in s.nodes}
    if recorded_sites and {int(k.node) for k in nodes} <= recorded_node_ids:
        seen_keys: set[Any] = set()
        samples = []
        labels = []
        for s in recorded_sites:
            key = (
                tuple(
                    a.layout_key() if hasattr(a, "layout_key") else a for a in s.args
                ),
                tuple(
                    (k, v.layout_key() if hasattr(v, "layout_key") else v)
                    for k, v in sorted(s.kwargs.items())
                ),
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            s_args = tuple(_make_nonzero_scratch(a) for a in s.args)
            s_kwargs = {k: _make_nonzero_scratch(v) for k, v in s.kwargs.items()}
            # Output tensor is positional arg 1 (`out_2d`).
            samples.append((s_args, s_kwargs, lambda a, _kw, _ret: a[1]))
            labels.append(f"{s.args[0].shape[0]}x{s.args[0].shape[1]}")
        if samples:
            try:
                op_swap = verify_op_swap(
                    OpSwap(
                        op=op_id,
                        communication=communication,
                        pdl_safe=False,
                    ),
                    old_fn,
                    new_fn,
                    samples,
                    labels=labels,
                )
                if op_swap.canary_verified and not op_swap.mismatches:
                    return [op_swap], {op_id: new_fn}
            except (GraphUpdateRefused, ValueError, RuntimeError) as exc:
                _reraise_if_fatal(exc)
                pass

    return None, {}


def build_rmsnorm_swaps(
    *,
    sid: str,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    active_entries: Sequence[Any],
    communication: KernelCommunication,
) -> tuple[Optional[list[GraphSwap]], dict[str, Callable]]:
    """Build verified ``OpSwap`` for PLAIN 6-arg non-aliasing ``rmsnorm.cuh`` calls; fail closed otherwise."""
    from sglang.srt.live_update.cuda_graph.op_swap import verify_op_swap
    from sglang.srt.live_update.cuda_graph.registry import TensorMeta

    nodes = _extract_module_kernel_nodes(active_entries, old_modules)
    if not nodes:
        if _has_recorded_sid_sites(active_entries, sid):
            return None, {}
        return [], {}

    prefix = f"cuda_jit/{sid}/"
    sites_by_op: dict[str, list[Any]] = {}
    recorded_node_ids: set[int] = set()
    for entry in active_entries:
        for site in entry.sites:
            if not site.region_signature and site.op.startswith(prefix):
                exp = site.op[len(prefix) :]
                if any(tok in exp.lower() for tok in _REFUSED_EXPORT_SUBSTRINGS):
                    return None, {}
                sites_by_op.setdefault(site.op, []).append(site)
                recorded_node_ids.update(int(n) for n in site.nodes)

    if not sites_by_op or not ({int(k.node) for k in nodes} <= recorded_node_ids):
        return None, {}

    swaps: list[GraphSwap] = []
    op_impls: dict[str, Callable] = {}
    for op_id, sites in sorted(sites_by_op.items()):
        exp = op_id[len(prefix) :]
        # Strictly require 6-arg PLAIN rmsnorm(input, weight, out, residual=None, scale=None, eps).
        if exp != "rmsnorm":
            return None, {}
        old_fn = getattr(old_module, exp, None)
        new_fn = getattr(new_module, exp, None)
        if not callable(old_fn) or not callable(new_fn):
            return None, {}
        seen_keys: set[Any] = set()
        samples = []
        for s in sites:
            if len(s.args) != 6 or s.kwargs:
                return None, {}
            t_in, t_w, t_out, t_res, t_scale, eps = s.args
            if (
                not isinstance(t_in, TensorMeta)
                or not isinstance(t_w, TensorMeta)
                or not isinstance(t_out, TensorMeta)
                or t_res is not None
                or t_scale is not None
                or not isinstance(eps, (int, float))
            ):
                return None, {}
            # Reject overlapping storage spans (in-place or aliased views).
            spans = []
            for tm in (t_in, t_w, t_out):
                if not tm.ptr or 0 in tm.shape:
                    return None, {}
                lo = tm.ptr
                hi = lo + tm.storage_numel() * tm.dtype.itemsize
                if any(lo < e_hi and hi > e_lo for e_lo, e_hi in spans):
                    return None, {}
                spans.append((lo, hi))
            key = tuple(
                a.layout_key() if hasattr(a, "layout_key") else a for a in s.args
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            s_args = tuple(_make_nonzero_scratch(a) for a in s.args)
            samples.append((s_args, {}, lambda a, _kw, _ret: a[2]))
        if not samples:
            return None, {}
        try:
            op_swap = verify_op_swap(
                OpSwap(op=op_id, communication=communication, pdl_safe=False),
                old_fn,
                new_fn,
                samples,
            )
        except (GraphUpdateRefused, ValueError, RuntimeError) as exc:
            _reraise_if_fatal(exc)
            return None, {}
        if not op_swap.canary_verified or op_swap.mismatches:
            return None, {}
        swaps.append(op_swap)
        op_impls[op_id] = new_fn

    return swaps, op_impls


def build_cuda_jit_graph_swaps(
    *,
    sid: str,
    manifest: Any,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    active_entries: Sequence[Any],
    communication: KernelCommunication,
) -> tuple[Optional[list[GraphSwap]], dict[str, Callable]]:
    """Dispatch a CUDA JIT specialization to its certified swap policy (fail-closed)."""
    if communication is not KernelCommunication.LOCAL:
        return None, {}
    if _is_dense_activation_manifest(manifest):
        return build_dense_activation_swaps(
            sid=sid,
            old_module=old_module,
            new_module=new_module,
            old_modules=old_modules,
            active_entries=active_entries,
            communication=communication,
        )
    if _is_rmsnorm_manifest(manifest):
        return build_rmsnorm_swaps(
            sid=sid,
            old_module=old_module,
            new_module=new_module,
            old_modules=old_modules,
            active_entries=active_entries,
            communication=communication,
        )
    # Any other certified local family (e.g. argmax.cuh): allow verified unused KEEP
    # ONLY when ZERO nodes AND ZERO recorded OpSites in active_entries belong to this SID.
    nodes = _extract_module_kernel_nodes(active_entries, old_modules)
    if not nodes and not _has_recorded_sid_sites(active_entries, sid):
        return [], {}
    return None, {}


def build_triton_stage_swap(
    *,
    op_id: str,
    old_fn: Callable,
    new_fn: Callable,
    active_entries: Sequence[Any],
    covered_kernel_paths: Sequence[str],
    covered_functions: Sequence[str] = (),
) -> tuple[Optional[OpSwap], dict[str, Callable]]:
    """Verify an isolated flat-ABI single-kernel Triton stage via ``verify_stage_swap``."""
    from sglang.srt.live_update.cuda_graph.op_swap import verify_stage_swap

    sites = [
        site
        for entry in active_entries
        for site in entry.sites
        if not site.region_signature and site.op == op_id
    ]
    if not sites:
        return None, {}
    # Reject integer/index tensors in generic Triton stage canary (fail-closed).
    import torch

    seen_keys: set[Any] = set()
    samples = []
    for s in sites:
        for arg in (*s.args, *s.kwargs.values()):
            if hasattr(arg, "dtype") and not arg.dtype.is_floating_point:
                return None, {}
        key = (
            tuple(a.layout_key() if hasattr(a, "layout_key") else a for a in s.args),
            tuple(
                (k, v.layout_key() if hasattr(v, "layout_key") else v)
                for k, v in sorted(s.kwargs.items())
            ),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        s_args = tuple(_make_nonzero_scratch(a) for a in s.args)
        s_kwargs = {k: _make_nonzero_scratch(v) for k, v in s.kwargs.items()}
        samples.append((s_args, s_kwargs))
    if not samples:
        return None, {}
    try:
        swap = verify_stage_swap(
            OpSwap(
                op=op_id,
                communication=KernelCommunication.LOCAL,
                pdl_safe=False,
                covered_kernel_paths=tuple(covered_kernel_paths),
                covered_functions=tuple(covered_functions),
            ),
            old_fn,
            new_fn,
            samples,
        )
    except (GraphUpdateRefused, ValueError, RuntimeError, TypeError):
        return None, {}
    if not swap.canary_verified or swap.mismatches:
        return None, {}
    return swap, {op_id: new_fn}
