"""Unit tests for PR-3: Unified LiveUpdateManager, RankUpdater, TP2 quorum, and P0 safety."""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateManager,
    Phase,
    Plan,
    RankStep,
    RankStepReply,
    RankUpdater,
    decode_rank_step_replies,
)
from sglang.srt.live_update.recorder import LiveEntry, ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.stages import (
    WeightCorruptedError,
    capture_module_tree_signature,
    verify_module_tree_signature,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _FakeRankScheduler:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.idle = True
        self.gate_closed = False
        self.flushed = 0
        self.released = 0
        self.recaptured = 0
        self.reentered = 0
        self.fail_flush = False
        self.fail_rebuild: Optional[Exception] = None
        self.mutate_weight_on_rebuild = False

    def is_fully_idle(self) -> bool:
        return self.idle

    def set_live_update_gate(self, closed: bool) -> None:
        self.gate_closed = closed

    def flush_cache(self) -> bool:
        if self.fail_flush:
            return False
        self.flushed += 1
        return True

    def init_all_attention_backends(self) -> None:
        return None

    def init_all_cuda_graphs(self) -> None:
        if self.mutate_weight_on_rebuild:
            with torch.no_grad():
                for p in self.model.parameters():
                    p.view(-1)[0] += 3.0
                    break
        if self.fail_rebuild is not None:
            raise self.fail_rebuild
        self.recaptured += 1

    def invalidate_cuda_graph_archive(self) -> None:
        return None

    def release_cuda_graphs(self) -> None:
        self.released += 1

    def capture_model_signature(self) -> bytes:
        return capture_module_tree_signature(self.model)

    def verify_model_signature(self, baseline: bytes) -> None:
        verify_module_tree_signature(self.model, baseline)

    def request_event_loop_reentry(self) -> None:
        self.reentered += 1


class _FakeSupervisor:
    def __init__(
        self,
        tree: SourceTree,
        updaters: list[RankUpdater],
        rank_mods: list[dict[str, types.ModuleType]],
        http_rec: StageRecord,
        rank_recs: list[StageRecord],
    ):
        self.tree = tree
        self.updaters = updaters
        self.rank_mods = rank_mods
        self.http_rec = http_rec
        self.rank_recs = rank_recs
        self.generation = 0
        self.restarts: list[dict[str, Any]] = []
        self.fail_restart = False
        self.fail_abort = False

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        return [
            (ProcessRole.HTTP, 0, 900, 0),
            *((ProcessRole.RANK, i, 1000 + i, self.generation) for i in range(len(self.updaters))),
        ]

    def collect_records(self, deadline_s: float = 30.0) -> list[StageRecord]:
        return [self.http_rec, *self.rank_recs]

    def run_rank_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> list[RankStepReply]:
        if step == RankStep.ABORT and self.fail_abort:
            raise TimeoutError("Simulated ABORT timeout")
        return [
            u.handle_step(tx_id=tx_id, step=step, old_files=old_files, files=files, plan=plan, kernel_builds=kernel_builds)
            for u in self.updaters
        ]

    def warm_restart(
        self,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        active_kernels: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> None:
        if self.fail_restart:
            raise RuntimeError("Simulated warm_restart failure")
        self.generation += 1
        self.restarts.append({
            "tree_digest": tree_digest,
            "weight_digest": weight_digest,
            "reload_weights": reload_weights,
            "generation": self.generation,
        })
        new_recs = []
        for idx, u in enumerate(self.updaters):
            for rel, mod in self.rank_mods[idx].items():
                mname = mod.__name__
                src = self.tree.read(rel)
                mod.__dict__.clear()
                mod.__name__ = mname
                mod.__file__ = str(Path(self.tree.root) / rel)
                exec(compile(src, mod.__file__, "exec", dont_inherit=True), mod.__dict__)
            u._tx = None
            u._generation = self.generation
            u._scheduler.set_live_update_gate(False)
            r = self.rank_recs[idx]
            new_recs.append(
                StageRecord(
                    pid=1000 + idx,
                    role=ProcessRole.RANK,
                    rank=idx,
                    generation=self.generation,
                    coverage_complete=True,
                    functions=r.functions,
                    loaded_files=r.loaded_files,
                    live_entries=r.live_entries,
                )
            )
            u._snapshot_fn = lambda rec=new_recs[-1]: rec
        self.rank_recs = new_recs


class TestLiveUpdateManager(CustomTestCase):
    def _build_env(self, tmp: str):
        pkg = Path(tmp) / "sglang"
        rel = "srt/layers/sampler.py"
        mod_rel = "srt/models/qwen3.py"
        auth_rel = "srt/utils/auth.py"
        src0 = "class Sampler:\n    def forward(self, x):\n        return x + 1\n"
        msrc0 = "class Qwen3:\n    def load_weights(self): return 1\n    def forward(self, x): return x + 10\n"
        asrc0 = "def check(): return True\n"
        for p, s in ((rel, src0), (mod_rel, msrc0), (auth_rel, asrc0)):
            fp = pkg / p
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(s, encoding="utf-8")
        tree = SourceTree(str(pkg))

        http_rec = StageRecord(pid=900, role=ProcessRole.HTTP, coverage_complete=True, loaded_files=(auth_rel,))
        entries = {
            f"{rel}::Sampler.forward": LiveEntry("rank", "serve", "request_local"),
            f"{mod_rel}::Qwen3.forward": LiveEntry("rank", "forward", "tensor_compute"),
        }
        rank_recs = []
        scheds = []
        updaters = []
        rank_mods: list[dict[str, types.ModuleType]] = []
        for r_idx in (0, 1):
            rmods: dict[str, types.ModuleType] = {}
            for p_rel, s in ((rel, src0), (mod_rel, msrc0)):
                m = types.ModuleType(f"sglang.{p_rel[:-3].replace('/', '.')}")
                m.__file__ = str(pkg / p_rel)
                exec(compile(s, m.__file__, "exec", dont_inherit=True), m.__dict__)
                rmods[p_rel] = m
            rank_mods.append(rmods)
            rec = StageRecord(
                pid=1000 + r_idx,
                role=ProcessRole.RANK,
                rank=r_idx,
                generation=0,
                coverage_complete=True,
                functions={
                    f"{rel}::Sampler.forward": {Stage.SERVE: ()},
                    f"{mod_rel}::Qwen3.load_weights": {Stage.WEIGHTS: ()},
                    f"{mod_rel}::Qwen3.forward": {Stage.GRAPHS: ()},
                },
                loaded_files=(rel, mod_rel),
                live_entries=entries,
            )
            rank_recs.append(rec)
            sc = _FakeRankScheduler(torch.nn.Linear(2, 2))
            scheds.append(sc)
            updaters.append(
                RankUpdater(
                    rank=r_idx,
                    pid=1000 + r_idx,
                    scheduler=sc,
                    generation=0,
                    snapshot_fn=lambda rc=rec: rc,
                    module_resolver=lambda rpath, d=rmods: d.get(rpath),
                )
            )
        sup = _FakeSupervisor(tree, updaters, rank_mods, http_rec, rank_recs)
        mgr = LiveUpdateManager(tree, sup, backend_certified=True, allow_live_runtime=True)
        return tree, rank_mods, scheds, sup, mgr

    def test_capabilities_prepare_commit_and_1step_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, rank_mods, scheds, _, mgr = self._build_env(tmp)
            inst0 = rank_mods[0]["srt/layers/sampler.py"].Sampler()
            inst1 = rank_mods[1]["srt/layers/sampler.py"].Sampler()
            self.assertEqual(inst0.forward(5), 6)
            self.assertEqual(inst1.forward(5), 6)

            cap_rep = mgr.execute(Phase.CAPABILITIES)
            self.assertTrue(cap_rep.success)
            self.assertTrue(cap_rep.capabilities["ready"])
            self.assertGreaterEqual(len(cap_rep.capabilities["live_entries"]), 2)

            d0 = tree.digest()
            src1 = "class Sampler:\n    def forward(self, x):\n        return x + 100\n"
            prep = mgr.prepare({"srt/layers/sampler.py": src1}, base_digest=d0)
            self.assertTrue(prep.success)
            self.assertTrue(prep.tx_id)

            com = mgr.commit(base_digest=d0, tx_id=prep.tx_id)
            self.assertTrue(com.success, com.message)
            self.assertEqual(inst0.forward(5), 105)
            self.assertEqual(inst1.forward(5), 105)
            self.assertEqual(mgr.status().updates, 1)
            self.assertEqual(mgr.status().rollback_depth, 1)
            self.assertTrue(all(s.reentered == 1 and not s.gate_closed for s in scheds))

            # 1-step rollback restores original behavior on BOTH ranks; 2nd rollback fails cleanly
            rb1 = mgr.rollback()
            self.assertTrue(rb1.success, rb1.message)
            self.assertEqual(inst0.forward(5), 6)
            self.assertEqual(inst1.forward(5), 6)
            self.assertEqual(mgr.status().rollback_depth, 0)

            rb2 = mgr.rollback()
            self.assertFalse(rb2.success)
            self.assertEqual(rb2.error_code, "no_rollback_history")

    def test_pre_destructive_abort_vs_post_destructive_warm_restart_and_weight_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, rank_mods, scheds, sup, mgr = self._build_env(tmp)
            inst0 = rank_mods[0]["srt/layers/sampler.py"].Sampler()

            # 1. Pre-destructive failure on Rank 1 during RUNTIME -> ABORT in-memory, 0 restarts!
            scheds[1].fail_flush = True
            d0 = tree.digest()
            src1 = "class Sampler:\n    def forward(self, x):\n        return x + 50\n"
            fail_rt = mgr.commit(base_digest=d0, files={"srt/layers/sampler.py": src1})
            self.assertFalse(fail_rt.success)
            self.assertEqual(fail_rt.error_code, "swap_failed")
            self.assertEqual(len(sup.restarts), 0)
            self.assertEqual(inst0.forward(5), 6)
            self.assertEqual(tree.digest(), d0)
            scheds[1].fail_flush = False

            # 2. Post-destructive failure with intact weights -> warm_restart(reload_weights=False)
            scheds[1].fail_rebuild = RuntimeError("CUDA capture OOM")
            msrc1 = "class Qwen3:\n    def load_weights(self): return 1\n    def forward(self, x): return x + 20\n"
            fail_fwd = mgr.commit(base_digest=d0, files={"srt/models/qwen3.py": msrc1})
            self.assertFalse(fail_fwd.success)
            self.assertEqual(fail_fwd.error_code, "recovered_via_warm_restart")
            self.assertEqual(len(sup.restarts), 1)
            self.assertFalse(sup.restarts[-1]["reload_weights"])
            self.assertEqual(tree.digest(), d0)
            self.assertTrue(mgr.status().ready)

            # 3. Post-destructive failure AFTER mutating weights + throwing RuntimeError -> reload_weights=True!
            scheds[1].mutate_weight_on_rebuild = True
            scheds[1].fail_rebuild = RuntimeError("CUDA capture crashed mid-mutation")
            fail_wc = mgr.commit(base_digest=d0, files={"srt/models/qwen3.py": msrc1})
            self.assertFalse(fail_wc.success)
            self.assertTrue(sup.restarts[-1]["reload_weights"])
            scheds[1].mutate_weight_on_rebuild = False
            scheds[1].fail_rebuild = None

    def test_allow_fallback_restart_guards_abort_unhealthy_and_strict_wire(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, _, scheds, sup, mgr = self._build_env(tmp)
            d0 = tree.digest()
            msrc_struct = (
                "def _fwd_helper(x): return x + 99\n"
                "class Qwen3:\n    def load_weights(self): return 1\n    def forward(self, x): return _fwd_helper(x)\n"
            )
            # Default allow_fallback=False -> refuses with diagnostics, does NOT restart
            ref = mgr.commit(base_digest=d0, files={"srt/models/qwen3.py": msrc_struct}, allow_fallback=False)
            self.assertFalse(ref.success)
            self.assertEqual(len(sup.restarts), 0)
            self.assertFalse(ref.plan.reload_weights)

            # Explicit restart(files=...) on PARENT_OWNED file MUST be refused!
            full_ref = mgr.restart(base_digest=d0, files={"srt/utils/auth.py": "def check(): return False\n"})
            self.assertFalse(full_ref.success)
            self.assertEqual(full_ref.error_code, "external_cold_start")
            self.assertEqual(len(sup.restarts), 0)

            # Explicit allow_fallback=True -> executes warm_restart with reload_weights=False!
            fb = mgr.commit(base_digest=d0, files={"srt/models/qwen3.py": msrc_struct}, allow_fallback=True)
            self.assertTrue(fb.success)
            self.assertEqual(len(sup.restarts), 1)
            self.assertFalse(sup.restarts[-1]["reload_weights"])

            # Strict HTTP JSON object decoder accepts JSON objects and rejects non-bool allow_fallback & unknown fields
            from sglang.srt.managers.io_struct import parse_live_update_http_json

            ok_req = parse_live_update_http_json(b'{"phase":"status","allow_fallback":true}')
            self.assertEqual(ok_req.phase, "status")
            self.assertIs(ok_req.allow_fallback, True)
            for bad_json in (b'{"allow_fallback":"yes"}', b'{"allow_fallback":1}', b'{"unknown_field":1}'):
                with self.assertRaises(Exception):
                    parse_live_update_http_json(bad_json)

            # Strict RPC wire rejects string ok="false", missing ok, and string rank!
            for bad_payload in (
                {"rank": 0, "pid": 1000, "generation": 0, "tx_id": "t1", "step": "quiesce", "ok": "false"},
                {"rank": 0, "pid": 1000, "generation": 0, "tx_id": "t1", "step": "quiesce"},
                {"rank": "0", "pid": 1000, "generation": 0, "tx_id": "t1", "step": "quiesce", "ok": True},
                {"rank": 0, "pid": 1000, "generation": 0, "tx_id": "t1", "step": "quiesce", "ok": True, "busy": True},
            ):
                with self.assertRaises(RuntimeError):
                    decode_rank_step_replies([SimpleNamespace(replies=[bad_payload])])

            # Failed ABORT transitions to UNHEALTHY (ready=False), never leaving gates silently closed!
            sup.fail_abort = True
            scheds[0].idle = False
            bad_ab = mgr.commit(base_digest=fb.tree_digest, files={"srt/layers/sampler.py": "class Sampler:\n    def forward(self, x):\n        return x + 2\n"})
            self.assertFalse(bad_ab.success)
            self.assertEqual(mgr.status().state, EngineState.UNHEALTHY)
            self.assertFalse(mgr.status().ready)
            self.assertTrue(mgr.is_unhealthy)


if __name__ == "__main__":
    unittest.main()
