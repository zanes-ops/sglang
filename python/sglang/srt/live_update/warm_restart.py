"""Surviving-HTTP Warm Restart coordinator and WeightCacheDaemon generation guard."""

from __future__ import annotations

import os
import signal
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Sequence


@dataclass
class WeightCacheGenerationTracker:
    """Tracks WeightCacheDaemon producer-digest compatibility across warm restarts."""

    active_weight_digest: str
    generation: int = 0
    available: bool = True
    enabled: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.enabled is None:
            self.enabled = bool(self.active_weight_digest)

    def decide_reuse(self, *, candidate_weight_digest: str, reload_weights: bool) -> tuple[bool, int]:
        if not self.enabled:
            return (False, 0)
        if not self.available or reload_weights or candidate_weight_digest != self.active_weight_digest:
            self.generation += 1
            self.active_weight_digest = candidate_weight_digest
            self.available = True
            return (False, self.generation)
        return (True, self.generation)


@dataclass
class WarmRestartHandles:
    server_args: Any
    init_tokenizer_manager_fn: Callable[..., tuple[Any, Any]]
    run_scheduler_process_fn: Callable[..., Any]
    run_detokenizer_process_fn: Callable[..., Any]
    scheduler_result: Any
    watchdog: Optional[Any] = None
    generation: int = 0
    weight_tracker: WeightCacheGenerationTracker = field(
        default_factory=lambda: WeightCacheGenerationTracker(active_weight_digest="", enabled=False)
    )


def terminate_worker_group_simultaneously(
    pids: Sequence[int],
    *,
    kill_fn: Callable[[int, int], None] = os.kill,
    reap_fn: Optional[Callable[[int], None]] = None,
) -> list[int]:
    """Send SIGKILL to every old worker PID before reaping so no peer triggers SIGQUIT."""
    unique_pids = list(dict.fromkeys(pid for pid in pids if pid > 0))
    for pid in unique_pids:
        try:
            kill_fn(pid, signal.SIGKILL)
        except OSError:
            pass
    if reap_fn is not None:
        for pid in unique_pids:
            try:
                reap_fn(pid)
            except (ChildProcessError, ProcessLookupError):
                pass
    return unique_pids


class WarmRestartCoordinator:
    """Executes surviving-HTTP worker respawn and ServerStatus.Up swapover."""

    def __init__(
        self,
        handles: WarmRestartHandles,
        *,
        port_args_factory: Callable[[Any], Any],
        launch_schedulers_fn: Callable[[Any, Any, Callable[..., Any]], tuple[Any, Sequence[Any]]],
        launch_detokenizers_fn: Callable[..., tuple[Sequence[Any], Sequence[str]]],
        watchdog_factory: Callable[[Sequence[Any], Sequence[str]], Any],
        set_global_state_fn: Callable[[Any, Any, dict[str, Any]], None],
        server_up_status: Any,
        refresh_weight_daemon_fn: Optional[Callable[[str, int], None]] = None,
        rebuild_http_handlers_fn: Optional[Callable[[Any, Any], None]] = None,
        kill_fn: Callable[[int, int], None] = os.kill,
        reap_fn: Optional[Callable[[int], None]] = None,
        on_teardown_state_fn: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._handles = handles
        self._port_args_factory = port_args_factory
        self._launch_schedulers_fn = launch_schedulers_fn
        self._launch_detokenizers_fn = launch_detokenizers_fn
        self._watchdog_factory = watchdog_factory
        self._set_global_state_fn = set_global_state_fn
        self._server_up_status = server_up_status
        self._refresh_weight_daemon_fn = refresh_weight_daemon_fn
        self._rebuild_http_handlers_fn = rebuild_http_handlers_fn
        self._kill_fn = kill_fn
        self._reap_fn = reap_fn
        self._on_teardown_state_fn = on_teardown_state_fn

    @property
    def generation(self) -> int:
        return self._handles.generation

    @staticmethod
    def _pids_from_result(sched_res: Any) -> list[int]:
        pids = list(getattr(sched_res, "all_child_pids", []) or [])
        for proc in [*(getattr(sched_res, "scheduler_procs", []) or []), *(getattr(sched_res, "detokenizer_procs", []) or [])]:
            proc_pid = getattr(proc, "pid", 0) or 0
            if proc_pid > 0 and proc_pid not in pids:
                pids.append(proc_pid)
        return pids

    def collect_old_worker_pids(self) -> list[int]:
        return self._pids_from_result(self._handles.scheduler_result)

    def warm_restart(
        self,
        *,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        deadline: Optional[float] = None,
    ) -> dict[str, Any]:
        tracker = self._handles.weight_tracker
        reuse_wc, wc_gen = replace(tracker).decide_reuse(
            candidate_weight_digest=weight_digest,
            reload_weights=reload_weights,
        )
        refresh = self._refresh_weight_daemon_fn
        if tracker.enabled and not reuse_wc and refresh is None:
            err = RuntimeError("WeightCacheDaemon refresh requires refresh_weight_daemon_fn")
            err.preflight_only = True  # type: ignore[attr-defined]
            raise err

        if self._handles.watchdog is not None:
            self._handles.watchdog.stop()

        # Keep SIGQUIT guard active across BOTH old worker teardown AND new worker startup/readiness
        if self._on_teardown_state_fn is not None:
            self._on_teardown_state_fn(True)
        sched_res = None
        try:
            killed_pids = terminate_worker_group_simultaneously(
                self.collect_old_worker_pids(), kill_fn=self._kill_fn, reap_fn=self._reap_fn
            )

            next_gen = self._handles.generation + 1
            os.environ["SGLANG_LIVE_UPDATE_GEN"] = str(next_gen)
            os.environ["SGLANG_LIVE_UPDATE_WEIGHT_DIGEST"] = weight_digest if tracker.enabled else ""
            os.environ["SGLANG_LIVE_UPDATE_WEIGHT_GEN"] = f"daemon:{wc_gen}" if tracker.enabled else ""
            if tracker.enabled and not reuse_wc:
                tracker.available = False
                tracker.active_weight_digest = ""
                assert refresh is not None
                refresh(weight_digest, wc_gen)
                tracker.active_weight_digest = weight_digest
                tracker.generation = wc_gen
                tracker.available = True

            sargs = self._handles.server_args
            new_port_args = self._port_args_factory(sargs)
            sched_res, sched_procs = self._launch_schedulers_fn(
                sargs, new_port_args, self._handles.run_scheduler_process_fn
            )
            self._handles.scheduler_result = sched_res
            self._handles.generation = next_gen

            detok_procs, detok_names = self._launch_detokenizers_fn(
                server_args=sargs,
                port_args=new_port_args,
                run_detokenizer_process_func=self._handles.run_detokenizer_process_fn,
            )
            sched_res.detokenizer_procs = list(detok_procs)
            for dp in detok_procs:
                dp_pid = getattr(dp, "pid", 0) or 0
                if dp_pid > 0:
                    sched_res.all_child_pids.append(dp_pid)

            new_tm, new_tpl = self._handles.init_tokenizer_manager_fn(sargs, new_port_args)
            if deadline is not None:
                sched_res.wait_for_ready(deadline=deadline)
            else:
                sched_res.wait_for_ready()
        except BaseException:
            if sched_res is not None:
                terminate_worker_group_simultaneously(
                    self._pids_from_result(sched_res), kill_fn=self._kill_fn, reap_fn=self._reap_fn
                )
            raise
        finally:
            if self._on_teardown_state_fn is not None:
                self._on_teardown_state_fn(False)

        sched_info = sched_res.scheduler_infos[0]
        if "max_req_len" in sched_info:
            new_tm.max_req_len = sched_info["max_req_len"]
        new_tm.max_req_input_len = sched_info["max_req_input_len"]

        all_procs = [*sched_procs, *detok_procs]
        all_names = [*(f"scheduler_{i}" for i in range(len(sched_procs))), *detok_names]
        new_wd = self._watchdog_factory(all_procs, all_names)
        new_wd.start()
        new_tm._subprocess_watchdog = new_wd
        self._handles.watchdog = new_wd

        if self._rebuild_http_handlers_fn is not None:
            self._rebuild_http_handlers_fn(new_tm, new_tpl)

        new_tm.server_status = self._server_up_status
        self._set_global_state_fn(new_tm, new_tpl, sched_info)
        return {
            "generation": self._handles.generation,
            "tree_digest": tree_digest,
            "weight_digest": weight_digest,
            "forward_digest": forward_digest,
            "reused_weight_cache": reuse_wc,
            "weight_cache_generation": wc_gen,
            "invalidated_graph_archive": False,
            "killed_pids": killed_pids,
        }
