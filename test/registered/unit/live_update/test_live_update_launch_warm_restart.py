"""Unit tests for PR-4: Bootstrap NFS avoidance, HTTP/WS Admission, and WarmRestartCoordinator."""

from __future__ import annotations

import asyncio
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.live_update import bootstrap
from sglang.srt.live_update.host import Admission, LiveUpdateMiddleware
from sglang.srt.live_update.manager import EngineState, Phase
from sglang.srt.live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
    WeightCacheGenerationTracker,
    terminate_worker_group_simultaneously,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestLiveUpdateLaunchAndWarmRestart(CustomTestCase):
    def test_simultaneous_sigkill_before_reap_and_weight_cache_reuse(self):
        events: list[tuple[str, int]] = []
        killed = terminate_worker_group_simultaneously(
            [101, 102, 101],
            kill_fn=lambda pid, sig: events.append((f"kill:{sig == signal.SIGKILL}", pid)),
            reap_fn=lambda pid: events.append(("reap", pid)),
        )
        self.assertEqual(killed, [101, 102])
        # Every SIGKILL must fire BEFORE any reap!
        self.assertEqual(
            events,
            [("kill:True", 101), ("kill:True", 102), ("reap", 101), ("reap", 102)],
        )

        # WeightCacheGenerationTracker reuses snapshot when reload_weights=False and digest matches
        tm = SimpleNamespace(max_req_len=0, max_req_input_len=0, server_status="Init", _subprocess_watchdog=None)
        old_wd = SimpleNamespace(stopped=False, stop=lambda: setattr(old_wd, "stopped", True))
        new_wd = SimpleNamespace(started=False, start=lambda: setattr(new_wd, "started", True), stop=lambda: None)
        refreshes: list[tuple[str, int]] = []

        def launch_sched(sargs, pargs, fn):
            res = SimpleNamespace(
                all_child_pids=[201, 202],
                scheduler_procs=[SimpleNamespace(pid=201), SimpleNamespace(pid=202)],
                detokenizer_procs=[],
                scheduler_infos=[{"max_req_len": 4096, "max_req_input_len": 4095}],
                wait_for_ready=lambda deadline=None: None,
            )
            return res, res.scheduler_procs

        handles = WarmRestartHandles(
            server_args=SimpleNamespace(),
            init_tokenizer_manager_fn=lambda *_: (tm, "tpl"),
            run_scheduler_process_fn=lambda *_: None,
            run_detokenizer_process_fn=lambda *_: None,
            scheduler_result=SimpleNamespace(all_child_pids=[101, 102], scheduler_procs=[]),
            watchdog=old_wd,
            weight_tracker=WeightCacheGenerationTracker(active_weight_digest="w0"),
        )
        coord = WarmRestartCoordinator(
            handles,
            port_args_factory=lambda _: "ports",
            launch_schedulers_fn=launch_sched,
            launch_detokenizers_fn=lambda **_: ([SimpleNamespace(pid=203)], ["detok_0"]),
            watchdog_factory=lambda procs, names: new_wd,
            set_global_state_fn=lambda *_: None,
            server_up_status="Up",
            refresh_weight_daemon_fn=lambda d, g: refreshes.append((d, g)),
            kill_fn=lambda *_: None,
            reap_fn=lambda *_: None,
        )
        r1 = coord.warm_restart(
            tree_digest="t1", weight_digest="w0", forward_digest="f1",
            reload_weights=False, invalidate_graph_archive=True,
        )
        self.assertTrue(r1["reused_weight_cache"])
        self.assertEqual(len(refreshes), 0)
        self.assertTrue(old_wd.stopped and new_wd.started)
        self.assertEqual(tm.server_status, "Up")

        r2 = coord.warm_restart(
            tree_digest="t2", weight_digest="w1", forward_digest="f2",
            reload_weights=True, invalidate_graph_archive=True,
        )
        self.assertFalse(r2["reused_weight_cache"])
        self.assertEqual(refreshes, [("w1", 1)])

        # weight_cache_mode="off" (enabled=False) never requires refresh_weight_daemon_fn across restarts!
        handles_off = WarmRestartHandles(
            server_args=SimpleNamespace(),
            init_tokenizer_manager_fn=lambda *_: (tm, "tpl"),
            run_scheduler_process_fn=lambda *_: None,
            run_detokenizer_process_fn=lambda *_: None,
            scheduler_result=SimpleNamespace(all_child_pids=[201, 202], scheduler_procs=[]),
            watchdog=new_wd,
            weight_tracker=WeightCacheGenerationTracker(active_weight_digest="", enabled=False),
        )
        coord_off = WarmRestartCoordinator(
            handles_off,
            port_args_factory=lambda _: "ports",
            launch_schedulers_fn=launch_sched,
            launch_detokenizers_fn=lambda **_: ([SimpleNamespace(pid=303)], ["detok_0"]),
            watchdog_factory=lambda procs, names: new_wd,
            set_global_state_fn=lambda *_: None,
            server_up_status="Up",
            refresh_weight_daemon_fn=None,
            kill_fn=lambda *_: None,
            reap_fn=lambda *_: None,
        )
        coord_off.warm_restart(tree_digest="t3", weight_digest="w0", forward_digest="f3", reload_weights=False, invalidate_graph_archive=True)
        coord_off.warm_restart(tree_digest="t4", weight_digest="w2", forward_digest="f4", reload_weights=True, invalidate_graph_archive=True)

    def test_admin_force_precedes_health_exemptions_under_root_path(self):
        from sglang.srt.utils.auth import AuthLevel, _strip_root_path, decide_request_auth

        for rp in ("/ready", "/metrics-svc", "/health"):
            stripped = _strip_root_path({"path": f"{rp}/live_update", "root_path": rp})
            self.assertEqual(stripped, "/live_update")
            dec_no_hdr = decide_request_auth(
                method="POST",
                path=f"{rp}/live_update",
                authorization_header=None,
                api_key="user-k",
                admin_api_key="admin-k",
                auth_level=AuthLevel.ADMIN_FORCE,
            )
            self.assertFalse(dec_no_hdr.allowed)
            dec_ok = decide_request_auth(
                method="POST",
                path=stripped,
                authorization_header="Bearer admin-k",
                api_key="user-k",
                admin_api_key="admin-k",
                auth_level=AuthLevel.ADMIN_FORCE,
            )
            self.assertTrue(dec_ok.allowed)

    def test_asgi_middleware_blocks_both_http_and_websocket_when_closed(self):
        async def _app(scope, receive, send):
            await send({"type": "ok", "scope": scope["type"]})

        mgr = SimpleNamespace(status=lambda: SimpleNamespace(state=EngineState.UNHEALTHY))
        tok = SimpleNamespace(live_update_manager=mgr, rid_to_state={})
        adm = Admission(tok)
        mw = LiveUpdateMiddleware(_app, adm)

        async def _run():
            ws_msgs = []
            await mw({"type": "websocket", "path": "/ws"}, None, lambda m: ws_msgs.append(m) or asyncio.sleep(0))
            self.assertEqual(ws_msgs, [{"type": "websocket.close", "code": 1013}])

            lu_msgs = []
            await mw({"type": "http", "path": "/live_update"}, None, lambda m: lu_msgs.append(m) or asyncio.sleep(0))
            self.assertEqual(lu_msgs, [{"type": "ok", "scope": "http"}])

        asyncio.run(_run())

    def test_bootstrap_mounts_detection_avoids_nfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            mounts = Path(tmp) / "mounts"
            mounts.write_text(
                "server:/export / nfs4 rw 0 0\n"
                "tmpfs /tmp tmpfs rw 0 0\n",
                encoding="utf-8",
            )
            self.assertEqual(bootstrap._fs_type_for_path(Path("/scratch/foo"), str(mounts)), "nfs4")
            self.assertEqual(bootstrap._fs_type_for_path(Path("/tmp/bar"), str(mounts)), "tmpfs")


if __name__ == "__main__":
    unittest.main()
