# SPDX-License-Identifier: Apache-2.0
"""Static CI check ensuring STAGE_MARKERS and post-capture steps match sglang.srt (#55337 1.5)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from sglang.srt.live_update.recorder import STAGE_MARKERS, StageMarkerSpec

_SRT_ROOT = Path(__file__).resolve().parents[1]

INIT_MODEL_WORKER_ORDERED_CALLS: Tuple[str, ...] = (
    "init_tp_model_worker",
    "init_memory_pools",
    "init_all_attention_backends",
    "init_all_cuda_graphs",
)

# Attributed (receiver_or_empty, func_name) pairs permitted in Scheduler.init_model_worker
# after self.init_all_cuda_graphs(). Any new post-capture call fails CI until classified.
POST_CAPTURE_ATTRIBUTED_CALLS: Set[Tuple[str, str]] = {
    ("", "MinFreeSlotsDelayer"),
    ("", "get_available_gpu_memory"),
    ("", "get_context"),
    ("", "get_device"),
    ("", "get_dp_tp_group"),
    ("", "get_exec"),
    ("", "get_model"),
    ("", "get_parallel"),
    ("", "get_schedule"),
    ("", "max"),
    ("", "prewarm_graph_pool_borrow"),
    ("", "refresh_deep_gemm_layout_memory_budget"),
    ("", "resolve_min_free_slots"),
    ("", "set_random_seed"),
    ("device_module", "stream"),
    ("draft_worker", "_draft_model_runners"),
    ("draft_worker", "prewarm_sampling"),
    ("get_context()", "override"),
    ("kv_cache_builder", "agree_on_stage_request_capacity"),
    ("kv_cache_builder", "prepare_hicache_staging"),
    ("logger", "info"),
    ("model_runner", "post_capture_elastic_ep_recover"),
    ("model_runner", "post_capture_resize_kv_pool"),
    ("model_runner", "prewarm_sampling"),
    ("self", "init_streams"),
    ("spec_algorithm", "is_dflash_family"),
    ("spec_algorithm", "is_none"),
    ("time", "perf_counter"),
    ("torch", "get_device_module"),
    ("tp_worker", "finalize_startup_weight_load"),
    ("tp_worker", "get_pad_input_ids_func"),
    ("tp_worker", "get_worker_info"),
}


def _collect_qualnames(tree: ast.Module) -> Dict[str, ast.AST]:
    found: Dict[str, ast.AST] = {}

    def visit(body: Sequence[ast.stmt], prefix: str) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                cls_name = f"{prefix}.{stmt.name}" if prefix else stmt.name
                found[cls_name] = stmt
                visit(stmt.body, cls_name)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_name = f"{prefix}.{stmt.name}" if prefix else stmt.name
                found[fn_name] = stmt

    visit(tree.body, "")
    return found


def _call_receiver_and_name(func: ast.expr) -> Optional[Tuple[str, str]]:
    if isinstance(func, ast.Name):
        return ("", func.id)
    if isinstance(func, ast.Attribute):
        val = func.value
        if isinstance(val, ast.Name):
            return (val.id, func.attr)
        if (
            isinstance(val, ast.Attribute)
            and isinstance(val.value, ast.Name)
            and val.value.id == "self"
        ):
            return (val.attr, func.attr)
        if isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
            return (f"{val.func.id}()", func.attr)
        return ("<expr>", func.attr)
    return None


def verify_stage_markers(
    srt_root: Optional[Path] = None,
    *,
    markers: Sequence[StageMarkerSpec] = STAGE_MARKERS,
) -> List[str]:
    """Return a list of stale-marker or unattributed-step errors (empty when valid)."""
    root = srt_root if srt_root is not None else _SRT_ROOT
    errors: List[str] = []
    parsed_cache: Dict[Path, Tuple[ast.Module, Dict[str, ast.AST]]] = {}

    for spec in markers:
        file_path = root / spec.rel_path
        if not file_path.is_file():
            errors.append(f"Stage {spec.stage!r}: marker file missing: {spec.rel_path}")
            continue
        if file_path not in parsed_cache:
            tree = ast.parse(
                file_path.read_text(encoding="utf-8"), filename=str(file_path)
            )
            parsed_cache[file_path] = (tree, _collect_qualnames(tree))
        _, defs = parsed_cache[file_path]
        node = defs.get(spec.qualname)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            errors.append(
                f"Stage {spec.stage!r}: marker function {spec.qualname!r} not found in {spec.rel_path}"
            )

    load_utils_path = (
        root / "model_executor/model_runner_components/load_model_utils.py"
    )
    if load_utils_path in parsed_cache:
        _, lu_defs = parsed_cache[load_utils_path]
        lm_fn = lu_defs.get("load_model_with_memory_saver")
        if isinstance(lm_fn, ast.FunctionDef):
            calls = [
                _call_receiver_and_name(n.func)
                for n in ast.walk(lm_fn)
                if isinstance(n, ast.Call)
            ]
            if ("loader", "load_model") not in calls:
                errors.append(
                    "load_model_with_memory_saver no longer calls loader.load_model(...)"
                )

    sched_path = root / "managers/scheduler.py"
    if sched_path in parsed_cache:
        _, sched_defs = parsed_cache[sched_path]
        init_mw = sched_defs.get("Scheduler.init_model_worker")
        if not isinstance(init_mw, ast.FunctionDef):
            errors.append(
                "Scheduler.init_model_worker not found in managers/scheduler.py"
            )
        else:
            errors.extend(_check_init_model_worker_order(init_mw))

    return errors


def _check_init_model_worker_order(fn_node: ast.FunctionDef) -> List[str]:
    errors: List[str] = []
    top_self_calls: List[Tuple[int, str]] = []
    for idx, stmt in enumerate(fn_node.body):
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "self"
        ):
            top_self_calls.append((idx, stmt.value.func.attr))

    # Also count all self.<stage_call>() occurrences anywhere inside init_model_worker
    # (including conditional/loop branches) so nested duplicate stage calls cannot hide.
    all_self_calls: List[str] = []
    for sub in ast.walk(fn_node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "self"
        ):
            all_self_calls.append(sub.func.attr)

    observed_names = [name for _, name in top_self_calls]
    positions: List[int] = []
    for expected in INIT_MODEL_WORKER_ORDERED_CALLS:
        top_count = observed_names.count(expected)
        total_count = all_self_calls.count(expected)
        if top_count == 0:
            errors.append(
                f"Scheduler.init_model_worker no longer calls self.{expected}() at top level"
            )
        elif total_count > 1:
            errors.append(
                f"Scheduler.init_model_worker calls self.{expected}() {total_count} times; expected once"
            )
        else:
            positions.append(observed_names.index(expected))

    if len(positions) == len(INIT_MODEL_WORKER_ORDERED_CALLS) and positions != sorted(
        positions
    ):
        errors.append(
            "Scheduler.init_model_worker stage call order changed: expected "
            f"{INIT_MODEL_WORKER_ORDERED_CALLS}, saw {[observed_names[p] for p in positions]}"
        )

    capture_indices = [
        idx for idx, name in top_self_calls if name == "init_all_cuda_graphs"
    ]
    if capture_indices:
        after_stmts = fn_node.body[capture_indices[-1] + 1 :]
        unattributed: Set[str] = set()
        for stmt in after_stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    pair = _call_receiver_and_name(sub.func)
                    if pair is not None and pair not in POST_CAPTURE_ATTRIBUTED_CALLS:
                        recv, attr = pair
                        unattributed.add(f"{recv}.{attr}" if recv else attr)
        if unattributed:
            errors.append(
                "Unattributed post-capture call(s) in Scheduler.init_model_worker: "
                + ", ".join(sorted(unattributed))
            )

    return errors
