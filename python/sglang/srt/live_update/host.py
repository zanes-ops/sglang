"""Live-update transport and process ownership for the single-node HTTP server."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec

from sglang.srt.live_update import recorder
from sglang.srt.live_update.kernels import KernelAdapter, TritonKernelAdapter
from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateManager,
    Phase,
    RankStep,
    decode_rank_step_replies,
)
from sglang.srt.live_update.recorder import ProcessRole, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
    WeightCacheGenerationTracker,
)

logger = logging.getLogger(__name__)


class Admission:
    """Event-loop-only ownership of HTTP & WebSocket admission."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.active = 0
        self.writer = None

    @property
    def closed(self):
        manager = self.tokenizer.live_update_manager
        if self.writer is not None:
            return True
        if manager is None:
            return False
        if hasattr(manager, "is_unhealthy"):
            return bool(manager.is_unhealthy)
        return manager.status().state == EngineState.UNHEALTHY

    async def execute(self, phase, call):
        from sglang.srt.managers.io_struct import LiveUpdateReqOutput

        if phase not in (Phase.COMMIT, Phase.RESTART, Phase.ROLLBACK):
            return await call()
        if self.writer is not None or self.active or self.tokenizer.rid_to_state:
            return LiveUpdateReqOutput(
                success=False,
                error_code="busy",
                message="Engine is busy; retry when idle",
            )

        def done(task):
            self.writer = None
            if not task.cancelled():
                task.exception()

        self.writer = asyncio.create_task(call())
        self.writer.add_done_callback(done)
        return await asyncio.shield(self.writer)


class LiveUpdateMiddleware:
    """ASGI admission gate covering both HTTP and WebSocket entrypoints."""

    def __init__(self, app, admission):
        self.app = app
        self.admission = admission

    async def __call__(self, scope, receive, send):
        stype = scope["type"]
        if stype not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        root_path = (scope.get("root_path") or "").rstrip("/")
        path = scope.get("path", "")
        rel_path = path[len(root_path) :] if root_path and path.startswith(root_path + "/") else path
        if stype == "http" and rel_path == "/live_update":
            return await self.app(scope, receive, send)
        if self.admission.closed:
            if stype == "websocket":
                await send({"type": "websocket.close", "code": 1013})
                return None
            from starlette.responses import JSONResponse

            response = JSONResponse({"error": "Engine temporarily unavailable"}, status_code=503)
            return await response(scope, receive, send)
        self.admission.active += 1
        try:
            return await self.app(scope, receive, send)
        finally:
            self.admission.active -= 1


class HttpWorkerSupervisor:
    """Synchronous manager calls run off-loop; only the serving loop touches ZMQ."""

    def __init__(self, tokenizer, handles, daemons, coordinator):
        self.tokenizer = tokenizer
        self.handles = handles
        self.daemons = daemons
        self.coordinator = coordinator
        self.daemon_generation = 0
        self._restart_deadline: float | None = None

    def expected_processes(self):
        group = self.handles.scheduler_result
        gen = self.handles.generation
        roster = [(ProcessRole.HTTP, 0, os.getpid(), 0)]
        for role, children, generation in (
            (ProcessRole.RANK, group.scheduler_procs, gen),
            (ProcessRole.DETOKENIZER, group.detokenizer_procs, gen),
            (ProcessRole.WEIGHT_DAEMON, self.daemons, self.daemon_generation),
        ):
            for rank, proc in enumerate(children):
                if not proc.is_alive():
                    raise RuntimeError(f"{role.value}[{rank}] exited before live update")
                roster.append((role, rank, proc.pid, generation))
        return roster

    def _on_loop(self, coroutine, deadline_s):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.tokenizer.event_loop)
        try:
            return future.result(timeout=deadline_s)
        except TimeoutError:
            future.cancel()
            raise TimeoutError("Live update worker RPC timed out") from None

    def _request(self, deadline_s, **kwargs):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        end = time.monotonic() + deadline_s
        request = LiveUpdateWorkerReqInput(**kwargs)
        result = self._on_loop(self.tokenizer.live_update_worker_communicator(request), deadline_s)
        while (
            len(result) == 1
            and result[0].replies
            and any(item.get("tx_id") != request.tx_id for item in result[0].replies)
            and time.monotonic() < end
        ):
            # Discard late reply from a previously timed-out RPC and await the active response
            rem = max(0.1, end - time.monotonic())
            result = self._on_loop(self.tokenizer.live_update_worker_communicator(request), rem)
        if len(result) != 1:
            raise RuntimeError("Missing or duplicate live update worker response")
        if not result[0].replies or any(item.get("tx_id") != request.tx_id for item in result[0].replies):
            raise RuntimeError("Stale live update worker response")
        return result

    def run_rank_step(
        self,
        tx_id,
        step,
        old_files=None,
        files=None,
        plan=None,
        kernel_builds=(),
        deadline_s=120.0,
        stash_epoch="",
    ):
        outputs = self._request(
            deadline_s,
            tx_id=tx_id,
            step=step.value,
            stash_epoch=stash_epoch,
            old_files=dict(old_files or {}),
            files=dict(files or {}),
            plan_payload=msgspec.to_builtins(plan) if plan is not None else None,
            kernel_builds_payload=msgspec.to_builtins(list(kernel_builds)),
        )
        return decode_rank_step_replies(outputs)

    def collect_records(self, deadline_s: float = 30.0):
        end = time.monotonic() + deadline_s
        records = [recorder.serving_snapshot()]
        ranks = self.run_rank_step(tx_id=uuid.uuid4().hex, step=RankStep.SNAPSHOT, deadline_s=deadline_s)
        for rank in ranks:
            if not rank.ok or rank.step != RankStep.SNAPSHOT or rank.record is None:
                raise RuntimeError(rank.error or "Missing live update rank snapshot")
            records.append(rank.record)
        detok = self._request(
            max(0.5, end - time.monotonic()), tx_id=uuid.uuid4().hex, step="detokenizer_snapshot"
        )
        records.extend(msgspec.convert(item["record"], StageRecord) for item in detok[0].replies)
        if self.daemons:
            folder = Path(os.environ["SGLANG_LIVE_UPDATE_RECORD_DIR"])
            records.extend(
                recorder.load_records([str(folder / f"record-{proc.pid}.json") for proc in self.daemons])
            )
        return records

    async def _warm_workers(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        tm = self.tokenizer
        if tm.is_generation and not tm.server_args.skip_server_warmup:
            req = GenerateReqInput(
                input_ids=[10, 11, 12],
                sampling_params={"max_new_tokens": 2, "temperature": 0},
            )
            async for _ in tm.generate_request(req):
                pass
            if not (await tm.flush_cache()).success:
                raise RuntimeError("Failed to clear the new workers' warmup cache")

    def warm_restart(
        self,
        tree_digest,
        weight_digest,
        forward_digest,
        reload_weights,
        invalidate_graph_archive,
        active_kernels=(),
        deadline_s=120.0,
    ):
        end = time.monotonic() + deadline_s
        self._restart_deadline = end
        try:
            self.coordinator.warm_restart(
                tree_digest=tree_digest,
                weight_digest=weight_digest,
                forward_digest=forward_digest,
                reload_weights=reload_weights,
                invalidate_graph_archive=invalidate_graph_archive,
                deadline=end,
            )
            rem = end - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Warm restart exceeded deadline before warmup")
            self._on_loop(self._warm_workers(), rem)
            rem = end - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Warm restart exceeded deadline before worker check")
            self.check_workers(rem)
            if time.monotonic() > end:
                raise TimeoutError("Warm restart exceeded deadline after worker check")
        finally:
            self._restart_deadline = None

    def check_workers(self, deadline_s):
        expected = self.expected_processes()
        records = self.collect_records(deadline_s=deadline_s)
        got = [(r.role, r.rank, r.pid, r.generation) for r in records]
        if len(got) != len(expected) or set(got) != set(expected):
            raise RuntimeError(f"Worker readiness mismatch: {got} != {expected}")
        for r in records:
            if not r.coverage_complete:
                raise RuntimeError(
                    f"Incomplete live update coverage for {r.role.value}[{r.rank}] "
                    f"(missing={r.missing}, gap={r.coverage_gap})"
                )


def prepare_source_tree():
    """Overlap the ~2.5s regex import scan with loading weights in child processes."""

    def scan():
        tree = SourceTree(os.environ["SGLANG_LIVE_UPDATE_PKG_ROOT"])
        tree.base_importers()
        tree.weight_producer_digest()
        tree.forward_digest()
        return tree

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-update-index")
    try:
        return executor.submit(scan)
    finally:
        executor.shutdown(wait=False)


def default_kernel_adapters(artifact_root: Path | None = None) -> tuple[KernelAdapter, ...]:
    adapters: list[KernelAdapter] = [TritonKernelAdapter()]
    try:
        from sglang.srt.live_update.cuda_jit_adapter import CudaJitKernelAdapter

        adapters.append(
            CudaJitKernelAdapter(artifact_root=artifact_root) if artifact_root is not None else CudaJitKernelAdapter()
        )
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.live_update.cuda_jit_adapter":
            raise
    return tuple(adapters)


def wire_http_server(
    *,
    tree,
    app,
    server_args,
    tokenizer,
    template,
    ports,
    group,
    watchdog,
    daemons,
    scheduler_target,
    detokenizer_target,
    publish_info,
    launch_callback,
):
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.tokenizer_manager import ServerStatus
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_model, get_observability
    from sglang.srt.utils.foundry_adapter import get_foundry_adapter
    from sglang.srt.utils.watchdog import SubprocessWatchdog

    if get_foundry_adapter().enabled:
        raise ValueError("--enable-live-update does not support persistent Foundry CUDA graph archives")

    recorder.bind_process(ProcessRole.HTTP)
    mode = get_model().weight_cache_mode
    is_daemon = mode == "daemon"
    handles = WarmRestartHandles(
        server_args=server_args,
        init_tokenizer_manager_fn=lambda *_: (tokenizer, template),
        run_scheduler_process_fn=scheduler_target,
        run_detokenizer_process_fn=detokenizer_target,
        scheduler_result=group,
        watchdog=watchdog,
        weight_tracker=WeightCacheGenerationTracker(
            active_weight_digest=tree.weight_producer_digest() if is_daemon else "",
            enabled=is_daemon,
        ),
    )

    def refresh_daemons(_digest, _generation):
        Engine._terminate_weight_cache_daemons(daemons)
        rem_timeout = (
            max(0.0, supervisor._restart_deadline - time.monotonic())
            if supervisor._restart_deadline is not None
            else None
        )
        daemons[:] = Engine._launch_weight_cache_daemons(server_args, timeout_s=rem_timeout)
        supervisor.daemon_generation = handles.generation + 1

    def child(pid):
        cur = handles.scheduler_result
        return next(p for p in (*cur.scheduler_procs, *cur.detokenizer_procs) if p.pid == pid)

    def stop_worker(pid, sig):
        w = child(pid)
        if w.is_alive():
            os.kill(pid, sig)

    def reap_worker(pid):
        w = child(pid)
        wait_s = 10.0
        if supervisor._restart_deadline is not None:
            wait_s = max(5.0, min(wait_s, supervisor._restart_deadline - time.monotonic()))
        w.join(timeout=wait_s)
        if w.is_alive():
            raise RuntimeError(f"Old worker pid={pid} remained alive after teardown")

    def set_teardown_state(active: bool) -> None:
        if active:
            tokenizer._live_update_teardown_active = True
            return
        loop = getattr(tokenizer, "event_loop", None)
        if loop is not None and loop.is_running():
            async def _drain() -> None:
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                tokenizer._live_update_teardown_active = False

            asyncio.run_coroutine_threadsafe(_drain(), loop).result(timeout=10.0)
        else:
            tokenizer._live_update_teardown_active = False

    coordinator = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: ports,
        launch_schedulers_fn=Engine._launch_scheduler_processes,
        launch_detokenizers_fn=Engine._launch_detokenizer_subprocesses,
        watchdog_factory=SubprocessWatchdog,
        set_global_state_fn=lambda _tm, _tpl, info: publish_info(info),
        server_up_status=ServerStatus.Up,
        refresh_weight_daemon_fn=refresh_daemons if mode == "daemon" else None,
        kill_fn=stop_worker,
        reap_fn=reap_worker,
        on_teardown_state_fn=set_teardown_state,
    )
    supervisor = HttpWorkerSupervisor(tokenizer, handles, daemons, coordinator)
    graph = get_exec().graph.cuda_graph_config
    can_rebuild = (
        graph is not None
        and graph.decode.backend in (Backend.FULL, Backend.DISABLED)
        and graph.prefill.backend in (Backend.BREAKABLE, Backend.DISABLED)
        and not bool(get_observability().forward_hooks)
    )
    manager = LiveUpdateManager(
        source_tree=tree,
        supervisor=supervisor,
        kernels=default_kernel_adapters(Path(tree.root).parent / "cuda_jit_artifacts"),
        allow_live_runtime=True,
        require_state_guard=True,
        backend_certified=can_rebuild,
    )
    tokenizer.live_update_admission = Admission(tokenizer)
    app.add_middleware(LiveUpdateMiddleware, admission=tokenizer.live_update_admission)

    def after_warmup():
        try:
            recorder.finish_warmup()
            supervisor.check_workers(120.0)
        except Exception as exc:
            tokenizer.live_update_startup_error = str(exc)
            logger.exception("Live update initialization failed")
            raise
        tokenizer.live_update_manager = manager
        logger.info("Live update ready; tree=%s, graph rebuild=%s", tree.digest(), can_rebuild)
        if launch_callback is not None:
            launch_callback()

    return after_warmup
