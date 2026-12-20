"""Package boundaries and startup grants, independent of candidate code."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from types import MappingProxyType

from sglang.srt.live_update.recorder import LiveEntry, Stage


class Ownership(str, Enum):
    PARENT_OWNED = "PARENT_OWNED"
    INDEPENDENT = "INDEPENDENT"
    DETOK_PRIVATE = "DETOK_PRIVATE"
    SHARED_MODULE = "SHARED_MODULE"
    WORKER_PRIVATE = "WORKER_PRIVATE"
    DEVELOPMENT = "DEVELOPMENT"
    UNKNOWN = "UNKNOWN"


def _srt(paths):
    return tuple("srt/" + p for p in paths.split())


# Ordered from most specific to least specific. A process import alone is
# insufficient evidence of execution in a worker region.
WORKER_REGIONS = {
    "srt/managers/scheduler.py": ("Scheduler.",),
    "srt/model_executor/model_runner.py": ("ModelRunner.",),
    "srt/model_executor/forward_batch_info.py": ("ForwardBatch.",),
    "srt/layers/sampler.py": ("Sampler.", "top_k_top_p_"),
    "srt/layers/moe/topk.py": (
        "TopKConfig.",
        "TopK.",
        "BypassedTopKOutput.",
        "select_experts_hooks_enabled",
    ),
    "srt/layers/linear.py": ("ColumnParallelLinear.", "RowParallelLinear.", "ReplicatedLinear."),
}
RESTART_POLICY = MappingProxyType(
    {
        Ownership.PARENT_OWNED: (
            "__init__.py",
            "launch_server.py",
            "kernels/ops/mm/",
            "kernels/aot/",
            *_srt("""
        entrypoints/ live_update/ arg_groups/ server_args.py environ.py
        managers/tokenizer_ managers/io_struct.py managers/req_types.py
        managers/template_manager.py managers/multimodal_ managers/mm_utils.py
        managers/multi_tokenizer_mixin.py managers/disagg_service.py
        multimodal/ hf_transformers/ parser/ function_call/ connector/ ray/
        session/session_controller.py models/unlimited_ocr_v2_support/
        utils/auth.py utils/auth_levels.json layers/joint_schema_head.py
        sampling/custom_logit_processor.py sampling/sampling_params.py
        sampling/sampling_mask.py sampling/stop_regex.py mem_cache/hicache_storage.py
        weight_cache/protocol.py disaggregation/encoder/
        """),
        ),
        Ownership.INDEPENDENT: ("multimodal_gen/", "cli/", "rust_server/", "srt/rust_server/"),
        Ownership.DETOK_PRIVATE: ("srt/managers/detokenizer_", "srt/managers/multi_tokenizer_"),
        Ownership.SHARED_MODULE: (
            *WORKER_REGIONS,
            *_srt("utils/ platforms/ constants.py runtime_context.py"),
            "kernels/jit/utils/",
        ),
        Ownership.WORKER_PRIVATE: (
            "kernels/ops/",
            "kernels/jit/",
            "kernels/plugin_kernels/",
            "kernels/spec.py",
            *_srt("""
        models/ layers/ model_executor/ model_loader/ configs/ weight_cache/ lora/
        mem_cache/ distributed/ compilation/ disaggregation/ operations/ batch_overlap/
        speculative/ eplb/ hardware_backend/ kernel_plugins/ beam_search/ rocm_muse_spark/
        constrained/ debug_utils/model_truncator.py session/streaming_session.py state_capturer/
        dllm/ observability/ sampling/ batch_invariant_ops
        managers/schedule managers/tp_worker managers/prefill_delayer.py
        managers/min_free_slots_delayer.py managers/cache_controller.py
        managers/data_parallel_controller.py managers/hisparse_coordinator.py
        managers/lpm_opportunity.py managers/mm_schedule.py managers/overlap_utils.py
        managers/pending_abort_table.py managers/req.py managers/shortest_prefill_load.py
        managers/uniboost_gamma_ada.py managers/utils.py
        """),
        ),
        Ownership.DEVELOPMENT: ("test/", "benchmark/"),
        Ownership.UNKNOWN: (),
    }
)


HTTP_ROOTS = _srt("entrypoints/ managers/tokenizer_ arg_groups/ server_args.py")
STARTUP = (
    "state_policy.py",
    "kv_cache_configurator.py",
    "parallel_state.py",
    "memory_pool.py",
    "process_group.py",
)


@lru_cache(maxsize=4096)
def ownership(path):
    return next((k for k, paths in RESTART_POLICY.items() if path.startswith(paths)), Ownership.UNKNOWN)


def worker_region(path, name):
    return ownership(path) == Ownership.WORKER_PRIVATE or name.startswith(WORKER_REGIONS.get(path, ()))


# Pre-grant recordings can use only declarations shipped with this baseline.
_SERVE = LiveEntry("rank", "serve", "request_local")
_FORWARD = LiveEntry("rank", "forward", "tensor_compute")
_OBSERVED = LiveEntry("rank", "observed", "request_local")
LEGACY_ENTRIES = MappingProxyType(
    {
        "srt/managers/scheduler.py::Scheduler.get_admission_cap": _SERVE,
        "srt/managers/scheduler.py::Scheduler._coalesce_pending_tokens": _OBSERVED,
        "srt/managers/schedule_policies/planner.py::SchedulePlanner.calc_priority": _SERVE,
        "srt/layers/sampler.py::Sampler.forward": _SERVE,
        "srt/layers/sampler.py::Sampler._sample_from_probs": _SERVE,
        "srt/layers/sampler.py::top_k_top_p_min_p_filter_sorted_probs_torch": _OBSERVED,
        "srt/layers/sampler.py::top_k_top_p_min_p_sampling_from_probs_torch": _OBSERVED,
        "srt/layers/moe/topk.py::TopKConfig.num_shared_topk_slots": LiveEntry(
            "rank", "observed", "pure_getter"
        ),
        "srt/layers/linear.py::ColumnParallelLinear.forward": _FORWARD,
        "srt/layers/linear.py::RowParallelLinear.forward": _FORWARD,
        "srt/layers/linear.py::ReplicatedLinear.forward": _FORWARD,
        "srt/model_executor/model_runner.py::ModelRunner.forward": _FORWARD,
        "srt/model_executor/cuda_graph_buffer_registry.py::CudaGraphBufferRegistry.fill_from": _FORWARD,
        "srt/model_executor/forward_batch_info.py::ForwardBatch.prepare_mlp_sync_batch": _SERVE,
        "srt/mem_cache/unified_cache/components/mamba.py::MambaComponent._select_finished_checkpoint": _SERVE,
        "srt/mem_cache/unified_cache/components/mamba.py::MambaComponent.prepare_for_caching_req": _SERVE,
        "srt/mem_cache/unified_cache/components/mamba.py::MambaComponent.cleanup_after_caching_req": _SERVE,
        "srt/mem_cache/unified_cache/unified_cache_linker.py::UnifiedCacheLinkerWrapper._finish_prefetch": _OBSERVED,
    }
)
FORWARD_STAGES = {Stage.BACKENDS, Stage.GRAPHS, Stage.FWD}


def frozen_entries(records, observations=None, paths=None):
    tables = []
    for r in records:
        if r.is_rank:
            files = set(r.loaded_files) | {k.partition("::")[0] for k in r.functions}
            tables.append((files, LEGACY_ENTRIES if r.live_entries is None else r.live_entries))
    declared = {k for _, grants in tables for k in grants}
    result = {}
    for key in declared:
        active = [g.get(key) for files, g in tables if key.partition("::")[0] in files]
        if (
            active
            and (grant := active[0])
            and grant.owner == "rank"
            and grant.mode in ("forward", "serve", "observed")
            and all(g == grant for g in active)
        ):
            result[key] = grant
    result.update(_observed_entries(observations or {}, paths, declared))
    return MappingProxyType(result)


def _observed_entries(observations, paths, declared):
    for key, stages in observations.items():
        path, _, name = key.partition("::")
        if (
            (paths is None or path in paths)
            and key not in declared
            and name
            and "<" not in name
            and stages.keys() & FORWARD_STAGES
            and stages.keys() <= FORWARD_STAGES | {Stage.SERVE}
            and ownership(path) == Ownership.WORKER_PRIVATE
            and not path.startswith("srt/mem_cache/")
        ):
            yield key, LiveEntry("rank", "observed", "tensor_compute")
