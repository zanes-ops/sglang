"""Release CUDA graphs, reset memos, rebuild stages, and verify model & pool invariants."""

from __future__ import annotations

import json
import sys
import types
from typing import Any, Callable, Optional, Sequence

from sglang.srt.live_update import recorder
from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler

_LIMIT_FIELDS = (
    "max_total_num_tokens",
    "max_prefill_tokens",
    "max_running_requests",
    "max_queued_requests",
    "max_req_len",
    "max_req_input_len",
)


class WeightCorruptedError(RuntimeError):
    """Raised if an in-process stage rebuild mutates model parameter pointers, shapes, or content."""


class ResetRegistry:
    """Per-rank registry of memo resets and cross-layer derived-value checks."""

    def __init__(self) -> None:
        self._resets: dict[str, Callable[[], None]] = {}
        self._derived: dict[str, tuple[Callable[[], Any], Callable[[], Any]]] = {}

    def register_reset(self, name: str, fn: Callable[[], None]) -> None:
        if not name:
            raise ValueError("Reset callback name must be non-empty")
        self._resets[name] = fn

    def register_derived_check(
        self, name: str, recompute: Callable[[], Any], current: Callable[[], Any]
    ) -> None:
        if not name:
            raise ValueError("Derived check name must be non-empty")
        self._derived[name] = (recompute, current)

    def run_resets(self) -> None:
        for fn in self._resets.values():
            fn()

    def verify_derived(self) -> tuple[str, ...]:
        return tuple(
            f"{name}: expected {exp_v!r}, got {cur_v!r}"
            for name, (recomp, cur) in self._derived.items()
            if (exp_v := recomp()) != (cur_v := cur())
        )


def _tensor_sample_probe(t: Any) -> list[Any]:
    """Fast content digest across CPU and CUDA tensors to catch in-place mutation."""
    try:
        flat = t.detach().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return []
        step = max(1, n // 1024)
        sampled = flat[::step].float()
        s1 = round(float(sampled.sum().item()), 5)
        s2 = round(float((sampled * sampled).sum().item()), 5)
        b0 = round(float(flat[0].float().item()), 6)
        b1 = round(float(flat[-1].float().item()), 6)
        return [s1, s2, b0, b1]
    except Exception:
        return []


def capture_module_tree_signature(model: Any) -> bytes:
    """Capture parameter & buffer storage pointers, offsets, shapes, dtypes, strides, and content probes."""
    entries: dict[str, Any] = {"params": {}, "buffers": {}}
    if hasattr(model, "named_parameters"):
        for name, p in model.named_parameters():
            stride = list(p.stride()) if callable(getattr(p, "stride", None)) else []
            offset = int(p.storage_offset()) if callable(getattr(p, "storage_offset", None)) else 0
            entries["params"][name] = [
                int(p.data_ptr()),
                offset,
                list(p.shape),
                str(p.dtype),
                str(getattr(p, "device", "")),
                stride,
                _tensor_sample_probe(p),
            ]
    if hasattr(model, "named_buffers"):
        for name, b in model.named_buffers():
            stride = list(b.stride()) if callable(getattr(b, "stride", None)) else []
            offset = int(b.storage_offset()) if callable(getattr(b, "storage_offset", None)) else 0
            entries["buffers"][name] = [
                int(b.data_ptr()),
                offset,
                list(b.shape),
                str(b.dtype),
                str(getattr(b, "device", "")),
                stride,
            ]
    return json.dumps(entries, sort_keys=True).encode("utf-8")


def verify_module_tree_signature(model: Any, baseline: bytes) -> None:
    """Verify ``model`` parameters and buffers (ptr, offset, shape, dtype, device, stride, content)."""
    base = json.loads(baseline.decode("utf-8"))
    cur = json.loads(capture_module_tree_signature(model).decode("utf-8"))
    if cur["params"] != base["params"]:
        raise WeightCorruptedError("Model parameters mutated during rebuild")
    if set(cur["buffers"].keys()) != set(base["buffers"].keys()):
        raise WeightCorruptedError("Model buffer set changed during rebuild")
    for bname, binfo in base["buffers"].items():
        cinfo = cur["buffers"].get(bname)
        if cinfo != binfo:
            raise WeightCorruptedError(f"Model buffer {bname} pointer/stride/shape drifted during rebuild")


def _pool_signature(pool: Any, depth: int = 0) -> tuple[Any, ...]:
    if pool is None:
        return ()
    res: list[Any] = [id(pool), getattr(pool, "size", None), getattr(pool, "page_size", None)]
    pvars = vars(pool) if hasattr(pool, "__dict__") else {}
    for key in ("req_to_token", "k_buffer", "v_buffer", "kv_buffer", "_kv_fused", "conv", "temporal"):
        data = pvars.get(key)
        for t in data if isinstance(data, (list, tuple)) else (data,):
            if hasattr(t, "data_ptr"):
                res.append((key, int(t.data_ptr()), tuple(t.shape), str(t.dtype)))
    if depth < 2:
        for sub in ("full_kv_pool", "swa_kv_pool", "mamba_pool", "mamba_cache", "kv_pool"):
            sp = getattr(pool, sub, None)
            if sp is not None and sp is not pool:
                res.append((sub, _pool_signature(sp, depth + 1)))
    return tuple(res)


def capture_scheduler_invariants(scheduler: Any) -> dict[str, Any]:
    """Snapshot fixed worker capacity, KV/request pool bindings, and graph coverage."""
    tp_worker = getattr(scheduler, "tp_worker", None)
    if tp_worker is None or not hasattr(tp_worker, "model_runner"):
        return {}
    runner = tp_worker.model_runner
    eager = getattr(runner, "eager_runner", None)
    dec = getattr(runner, "decode_cuda_graph_runner", None)
    pre = getattr(runner, "prefill_cuda_graph_runner", None)
    limits = tuple(getattr(scheduler, f, None) for f in (*_LIMIT_FIELDS, "chunked_prefill_size"))
    def _graph_keys(r: Any) -> Optional[tuple[str, ...]]:
        if not r or r is eager:
            return None
        graphs = getattr(getattr(r, "backend", None), "graphs", None) or getattr(r, "graphs", None)
        return tuple(sorted(map(str, graphs.keys()))) if isinstance(graphs, dict) else None

    return {
        "limits": limits,
        "pools": (
            _pool_signature(getattr(runner, "req_to_token_pool", None)),
            _pool_signature(getattr(runner, "token_to_kv_pool", None)),
            id(getattr(runner, "token_to_kv_pool_allocator", None)),
        ),
        "graph_tokens": tuple(sorted(pre.capture_num_tokens)) if (pre and pre is not eager and getattr(pre, "capture_num_tokens", None)) else None,
        "graph_batch": tuple(sorted(dec.capture_bs)) if (dec and dec is not eager and getattr(dec, "capture_bs", None)) else None,
        "prefill_keys": _graph_keys(pre),
        "decode_keys": _graph_keys(dec),
    }


def verify_scheduler_invariants(
    before: dict[str, Any], after: dict[str, Any], *, graph_changed: bool
) -> None:
    """Reject silent capacity changes, pool reallocation, or CUDA graph bucket/key loss."""
    if not before or not after:
        return
    if before["limits"] != after["limits"]:
        raise RuntimeError("Worker capacity or chunked_prefill_size changed; warm restart required")
    if before["pools"] != after["pools"]:
        raise RuntimeError("KV/request pool storage changed; warm restart required")
    for field in ("graph_tokens", "graph_batch", "prefill_keys", "decode_keys"):
        ov, nv = before.get(field), after.get(field)
        if not graph_changed and nv != ov:
            raise RuntimeError(f"Runtime edit altered CUDA graph {field} without rebuild")
        if ov is not None and (nv is None or not set(ov).issubset(set(nv))):
            raise RuntimeError(f"CUDA graph coverage shrank on {field}: {ov} -> {nv}")


def verify_serving_headroom(scheduler: Any) -> tuple[int, bool]:
    """Verify post-rebuild free HBM covers sampling/transient serving reserves; return (free_bytes, refresh_deepgemm)."""
    tp_worker = getattr(scheduler, "tp_worker", None)
    runner = getattr(tp_worker, "model_runner", None) if tp_worker is not None else None
    torch_mod = sys.modules.get("torch")
    if runner is None or torch_mod is None or not torch_mod.cuda.is_available():
        return (0, False)
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner_utils.pool import graph_pool_borrow_enabled

    floor = envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.get()
    if floor < 0:
        raise ValueError("SGLANG_LIVE_UPDATE_MIN_FREE_MIB must be non-negative")
    sampling = getattr(runner, "sampling_prewarm_result", None)
    sampling_bytes = 0 if graph_pool_borrow_enabled() else int(getattr(sampling, "sampling_headroom_bytes", 0) or 0)
    reserve = max(floor << 20, sampling_bytes, int(getattr(runner, "post_capture_transient_bytes", 0) or 0))
    free_bytes = int(torch_mod.cuda.mem_get_info()[0])
    if free_bytes < reserve:
        raise RuntimeError(
            f"GPU serving headroom short by {reserve - free_bytes} bytes "
            f"(free={free_bytes}, reserve={reserve}); candidate graph bloated HBM"
        )
    cg_setup = sys.modules.get("sglang.srt.model_executor.model_runner_components.cuda_graph_setup")
    refresh = bool(
        getattr(cg_setup, "_deep_gemm_layout_memory_budget_initialized", False)
        and envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.get().lower() == "auto"
    )
    return (free_bytes, refresh)


def refresh_deepgemm_budget(min_free_bytes: int) -> None:
    if min_free_bytes <= 0:
        return
    from sglang.srt.layers.moe.moe_runner.deep_gemm import set_masked_standard_layout_memory_budget

    set_masked_standard_layout_memory_budget(min_free_bytes, all_rank=True)


def register_builtin_resets(resets: ResetRegistry, scheduler: Any) -> None:
    """Register cross-module caches and auxiliary graph runners cleared before rebuild."""

    def _clear_dsa_budget() -> None:
        mod = sys.modules.get("sglang.srt.layers.attention.dsa.dsa_indexer")
        cache = getattr(getattr(mod, "Indexer", None), "_mqa_logits_budget_bytes", None)
        if isinstance(cache, dict):
            cache.clear()

    def _clear_beam_trie() -> None:
        graphs = getattr(getattr(getattr(scheduler, "beam_coordinator", None), "_trie_selection_graph_cache", None), "graphs", None)
        if isinstance(graphs, dict) and graphs:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            graphs.clear()

    def _clear_dsv4_tail() -> None:
        model = getattr(getattr(getattr(scheduler, "tp_worker", None), "model_runner", None), "model", None)
        tail = getattr(model, "decoder_replay_tail", None) or getattr(getattr(model, "model", None), "decoder_replay_tail", None)
        tr = getattr(tail, "runner", None)
        if tr is not None:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            for attr in ("_graphs", "_static", "_outputs"):
                b = getattr(tr, attr, None)
                if isinstance(b, dict):
                    b.clear()
            if hasattr(tr, "_warm"):
                tr._warm = False

    resets.register_reset("dsa_mqa_logits_budget", _clear_dsa_budget)
    resets.register_reset("beam_trie_selection_graph", _clear_beam_trie)
    resets.register_reset("dsv4_decoder_replay_tail", _clear_dsv4_tail)


def _has_cuda_tensor(obj: Any, seen: set[int], depth: int = 0) -> bool:
    if depth > 6 or obj is None or type(obj).__name__ == "LazyImport" or id(obj) in seen:
        return False
    seen.add(id(obj))
    if type(obj).__name__ == "Tensor" and getattr(obj, "is_cuda", False) is True:
        return True
    if isinstance(obj, dict):
        return any(_has_cuda_tensor(v, seen, depth + 1) for v in list(obj.values()))
    if isinstance(obj, (tuple, list, set, frozenset)):
        return any(_has_cuda_tensor(x, seen, depth + 1) for x in obj)
    return False


def named_buffers_signature() -> tuple[tuple[str, int, int, str, str, tuple[int, ...], tuple[int, ...]], ...]:
    """Read-only scalar snapshot of Tensor entries in RuntimeContext.resources.buffers."""
    rc_mod = sys.modules.get("sglang.srt.runtime_context")
    get_res = getattr(rc_mod, "get_resources", None) if rc_mod is not None else None
    if not callable(get_res):
        return ()
    try:
        bufs = getattr(get_res(), "buffers", None)
    except Exception:
        return ()
    if not isinstance(bufs, dict):
        return ()
    out: list[tuple[str, int, int, str, str, tuple[int, ...], tuple[int, ...]]] = []
    for name in sorted(bufs):
        val = bufs[name]
        if type(val).__name__ == "Tensor" and hasattr(val, "data_ptr") and hasattr(val, "shape"):
            out.append((
                str(name),
                int(val.data_ptr()),
                int(val.numel() * val.element_size()),
                str(val.dtype),
                str(val.device),
                tuple(val.shape),
                tuple(val.stride()),
            ))
    return tuple(out)


def _collect_cuda_tensors(obj: Any, out: list[Any], seen: set[int], depth: int = 0) -> None:
    if depth > 6 or obj is None or type(obj).__name__ == "LazyImport" or id(obj) in seen:
        return
    seen.add(id(obj))
    if type(obj).__name__ == "Tensor" and getattr(obj, "is_cuda", False) is True:
        out.append(obj)
        return
    if isinstance(obj, dict):
        for v in list(obj.values()):
            _collect_cuda_tensors(v, out, seen, depth + 1)
    elif isinstance(obj, (tuple, list, set, frozenset)):
        for x in obj:
            _collect_cuda_tensors(x, out, seen, depth + 1)


def clear_sglang_lru_caches(
    *,
    preserve_cuda_tensors: bool = False,
    pinned_cuda_tensors: Optional[list[Any]] = None,
) -> int:
    """Clear ``functools.lru_cache`` / ``functools.cache`` across loaded ``sglang.*`` modules."""
    import gc

    cleared = 0
    seen_cls: set[int] = set()
    seen_w: set[int] = set()

    def _clear_obj(obj: Any) -> None:
        nonlocal cleared
        if id(obj) not in seen_w and type(obj).__name__ == "_lru_cache_wrapper":
            seen_w.add(id(obj))
            if preserve_cuda_tensors and any(_has_cuda_tensor(r, set()) for r in gc.get_referents(obj)):
                return
            if pinned_cuda_tensors is not None:
                for r in gc.get_referents(obj):
                    _collect_cuda_tensors(r, pinned_cuda_tensors, set())
            try:
                obj.cache_clear()
                cleared += 1
            except Exception:
                pass

    def _scan_cls(cls_obj: type, mod_name: str) -> None:
        if id(cls_obj) in seen_cls:
            return
        seen_cls.add(id(cls_obj))
        for cv in list(cls_obj.__dict__.values()):
            if isinstance(cv, type) and getattr(cv, "__module__", None) == mod_name:
                _scan_cls(cv, mod_name)
            elif isinstance(cv, (staticmethod, classmethod)):
                _clear_obj(cv.__func__)
            else:
                _clear_obj(cv)

    for mname, mod in list(sys.modules.items()):
        if mname.startswith("sglang.") and type(mod) is types.ModuleType:
            for val in list(mod.__dict__.values()):
                if isinstance(val, type) and getattr(val, "__module__", None) == mname:
                    _scan_cls(val, mname)
                else:
                    _clear_obj(val)
    return cleared


def clear_activation_rounding_tables() -> None:
    act_mod = sys.modules.get("sglang.kernels.ops.activation.activation")
    tables = getattr(act_mod, "_silu_rounding_tables", None)
    if isinstance(tables, dict):
        tables.clear()


def stash_before_swap(
    scheduler: Any,
    epoch: str,
    invalidate_archive: bool = False,
) -> bytes:
    """Capture baseline model signature and stash active CUDA graphs into the 1-slot buffer."""
    sig = scheduler.capture_model_signature()
    if invalidate_archive:
        scheduler.invalidate_cuda_graph_archive()
    scheduler.stash_cuda_graphs(epoch, sig)
    return sig


def teardown_before_swap(
    scheduler: RankScheduler,
    invalidate_archive: bool = False,
    release_graphs: bool = True,
) -> bytes:
    """Capture baseline model signature, invalidate archive if needed, and release graphs."""
    sig = scheduler.capture_model_signature()
    if invalidate_archive:
        scheduler.invalidate_cuda_graph_archive()
    if release_graphs:
        scheduler.release_cuda_graphs()
        clear_activation_rounding_tables()
        clear_sglang_lru_caches()
    return sig


def rebuild(
    scheduler: RankScheduler,
    rerun: Sequence[Stage],
    baseline_signature: bytes,
    resets: Optional[ResetRegistry] = None,
) -> None:
    """Re-run ``rerun`` (BACKENDS, GRAPHS) in collective order and verify cold-start parity."""
    clear_sglang_lru_caches()
    if Stage.BACKENDS in rerun:
        with recorder.capture_scope(Stage.BACKENDS):
            scheduler.init_all_attention_backends()
    if Stage.GRAPHS in rerun:
        with recorder.capture_scope(Stage.GRAPHS):
            scheduler.init_all_cuda_graphs()
    if resets is not None:
        mismatches = resets.verify_derived()
        if mismatches:
            raise RuntimeError(f"Derived scheduler values drifted: {mismatches}")
    scheduler.verify_model_signature(baseline_signature)


rebuild_after_swap = rebuild
