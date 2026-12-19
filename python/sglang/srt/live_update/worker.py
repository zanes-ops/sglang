"""Bridge the live update protocol to a single TP scheduler."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any

from sglang.srt.live_update import recorder, stages
from sglang.srt.live_update.kernels import KernelAdapter, TritonKernelAdapter
from sglang.srt.live_update.manager import RankUpdater
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


class SchedulerAdapter:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.closed = False
        self.reenter = False
        self.held = []
        self._refreeze = False

    def filter_requests(self, requests):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        for req in requests:
            if isinstance(req, LiveUpdateWorkerReqInput):
                yield req
            elif self.closed:
                self.held.append(req)
            else:
                if self.held:
                    pending, self.held = self.held, []
                    yield from pending
                yield req

    def is_fully_idle(self):
        return not self.held and self.scheduler.is_fully_idle()

    def set_live_update_gate(self, closed):
        self.closed = closed
        if not closed and self._refreeze:
            gc.freeze()
            self._refreeze = False

    def request_event_loop_reentry(self):
        self.reenter = True

    @property
    def runner(self):
        return self.scheduler.tp_worker.model_runner

    def capture_model_signature(self):
        return stages.capture_module_tree_signature(self.runner.model)

    def verify_model_signature(self, baseline):
        stages.verify_module_tree_signature(self.runner.model, baseline)
        if self._refreeze:
            gc.freeze()
            self._refreeze = False

    def invalidate_cuda_graph_archive(self):
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        if get_foundry_adapter().enabled:
            raise RuntimeError("Cannot invalidate a persistent CUDA graph archive")

    def _reset_glue(self):
        decode = self.runner.decode_cuda_graph_runner
        for attr in ("_metadata_glue", "_glue_graph"):
            glue = getattr(decode, attr, None)
            if glue is not None:
                glue.reset()

    def _live_custom_ar_v2_comms(self) -> list[Any]:
        comms, seen = [], set()
        for attr in ("tp_group", "attn_tp_group"):
            grp = getattr(self.scheduler, attr, None)
            comm = getattr(grp, "ca_comm", None) if grp is not None else None
            if (
                comm is not None
                and id(comm) not in seen
                and callable(getattr(comm, "reset_graph_inputs", None))
                and not getattr(comm, "disabled", False)
            ):
                seen.add(id(comm))
                comms.append(comm)
        return comms

    def release_cuda_graphs(self):
        import torch
        from sglang.srt.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
        from sglang.srt.model_executor.runner import set_global_graph_memory_pool
        from sglang.srt.model_executor.runner_utils.pool import _teardown_borrow_pool

        if gc.get_freeze_count():
            self._refreeze = True
            gc.unfreeze()
        torch.cuda.synchronize()
        for comm in self._live_custom_ar_v2_comms():
            comm.reset_graph_inputs()
        self._reset_glue()
        _teardown_borrow_pool()
        runner = self.runner
        for name in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner"):
            graph = getattr(runner, name)
            if graph is not None and graph is not runner.eager_runner:
                graph.backend.cleanup()
            setattr(runner, name, None)
            del graph
        runner.graph_shared_output = None
        set_global_graph_memory_pool(None)
        set_graph_pool_id(None)
        stages.clear_activation_rounding_tables()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def flush_cache(self):
        if not self.scheduler.flush_cache():
            return False
        self._reset_glue()
        return True

    def init_all_attention_backends(self):
        self.scheduler.init_all_attention_backends()

    def init_all_cuda_graphs(self):
        import torch
        from sglang.srt.model_executor.runner_utils.pool import (
            graph_pool_borrow_enabled,
            prewarm_graph_pool_borrow,
        )

        self.scheduler.init_all_cuda_graphs()
        if graph_pool_borrow_enabled():
            with torch.cuda.stream(self.scheduler.forward_stream):
                prewarm_graph_pool_borrow()
            torch.cuda.synchronize()


def init_rank(scheduler: Scheduler, rank: int) -> tuple[SchedulerAdapter, RankUpdater]:
    from sglang.srt.live_update.host import default_kernel_adapters

    recorder.bind_process(recorder.ProcessRole.RANK, rank)
    adapter = SchedulerAdapter(scheduler)
    updater = RankUpdater(
        rank=rank,
        generation=recorder.generation(),
        scheduler=adapter,
        kernels=default_kernel_adapters(),
        snapshot_fn=recorder.serving_snapshot,
    )
    return adapter, updater


def run_loop(scheduler: Scheduler, dispatch):
    while True:
        try:
            return dispatch(scheduler)
        except LiveUpdateLoopReentry:
            continue


def detokenizer_snapshot(req):
    import msgspec
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    if req.step != "detokenizer_snapshot":
        raise ValueError("Unexpected live update command for detokenizer")
    record = recorder.serving_snapshot()
    return LiveUpdateWorkerReqOutput(
        replies=[{"tx_id": req.tx_id, "record": msgspec.to_builtins(record)}]
    )
