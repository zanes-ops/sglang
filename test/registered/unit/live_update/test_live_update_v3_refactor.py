from __future__ import annotations

import enum
from pathlib import Path
import sys
import tempfile
import types

import pytest

from sglang.srt.live_update import kernels, plan, recorder, swap
from sglang.srt.live_update.plan import FileChange, Level
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree


def test_monitoring_gap_latched_on_disarm_and_enforced_by_plan() -> None:
    prev = recorder._STATE
    try:
        recorder._STATE = None
        with tempfile.TemporaryDirectory() as td:
            recorder.arm(td)
            st = recorder._STATE
            assert st is not None and st.monitoring_gap is False
            recorder.disarm()
            assert st.monitoring_gap is True
            # Re-arming does NOT clear monitoring_gap!
            recorder.arm(td)
            assert st.monitoring_gap is True
            rec = st.to_record()
            assert rec.monitoring_gap is True
            recorder.disarm()
    finally:
        recorder._STATE = prev

    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel = "srt/layers/sampler.py"
        s1 = "def sample(x): return x + 1\n"
        s2 = "def sample(x): return x + 2\n"
        (pkg / rel).write_text(s1)
        st_tree = SourceTree(str(pkg))
        chg = [FileChange(path=rel, old=s1, new=s2)]

        # Rank monitoring_gap -> WARM_RESTART
        r_gap = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            monitoring_gap=True,
            functions={f"{rel}::sample": {Stage.SERVE: ()}},
            loaded_files=(rel,),
        )
        p_rank = plan.plan(changes=chg, records=[r_gap], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert p_rank.level == Level.WARM_RESTART
        assert any("monitoring_gap:rank" in s for s in p_rank.stale)

        # HTTP monitoring_gap -> FULL_RESTART
        h_gap = StageRecord(pid=1, role=ProcessRole.HTTP, rank=0, coverage_complete=True, monitoring_gap=True)
        r_ok = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel}::sample": {Stage.SERVE: ()}},
            loaded_files=(rel,),
        )
        p_http = plan.plan(changes=chg, records=[h_gap, r_ok], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert p_http.level == Level.FULL_RESTART

        # WeightDaemon monitoring_gap -> WEIGHT + reload_weights=True
        wd_gap = StageRecord(pid=3, role=ProcessRole.WEIGHT_DAEMON, rank=0, coverage_complete=True, monitoring_gap=True)
        p_wd = plan.plan(changes=chg, records=[wd_gap, r_ok], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert p_wd.level == Level.WEIGHT and p_wd.reload_weights is True


def test_code_as_data_raw_byte_invalidation_before_ast_noop() -> None:
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel = "srt/layers/data_mod.py"
        s1 = "def f():\n    # comment v1\n    return 1\n"
        s2 = "def f():\n    # comment v2\n    return 1\n"
        (pkg / rel).write_text(s1)
        st_tree = SourceTree(str(pkg))
        r_cad = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel}::f": {Stage.FWD: ()}},
            code_as_data=(rel,),
            loaded_files=(rel,),
        )
        pl = plan.plan(changes=[FileChange(path=rel, old=s1, new=s2)], records=[r_cad], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert pl.level == Level.WARM_RESTART
        assert any("code_as_data_changed" in r for r in pl.refused)


def test_swap_live_mutable_defaults_closures_and_targeted_verify() -> None:
    class Mode(enum.Enum):
        FAST = 1

    # 1. Mutable default constructed via helper (`make_cache()`) is caught live by swap.apply()!
    s1 = "def make_cache(): return {}\ndef f(x, cache=make_cache()):\n    return x + 1\n"
    s2 = s1.replace("x + 1", "x + 2")
    m = types.ModuleType("_ut_v3_mutdef")
    m.__file__ = "<v3_mutdef>"
    exec(compile(s1, "<v3_mutdef>", "exec", dont_inherit=True), m.__dict__)
    with pytest.raises(swap.Refused, match="mutable_default_state"):
        swap.apply(module=m, old_src=s1, new_src=s2)

    # 2. Immutable defaults (object sentinel, Enum) and super() __class__ closure ARE allowed!
    s_ok1 = (
        "SENT = object()\n"
        "class Base:\n"
        "    def run(self, x, s=SENT, m=Mode.FAST):\n"
        "        return x + 1\n"
        "class Sub(Base):\n"
        "    def run(self, x, s=SENT, m=Mode.FAST):\n"
        "        return super().run(x, s, m) + 10\n"
    )
    s_ok2 = s_ok1.replace("+ 10", "+ 20")
    m2 = types.ModuleType("_ut_v3_super")
    m2.__file__ = "<v3_super>"
    m2.__dict__["Mode"] = Mode
    exec(compile(s_ok1, "<v3_super>", "exec", dont_inherit=True), m2.__dict__)
    sub = m2.Sub()
    assert sub.run(5) == 16
    rep = swap.apply(module=m2, old_src=s_ok1, new_src=s_ok2)
    assert sub.run(5) == 26
    swap.verify(module=m2, expected_src=s_ok2, targets=["Sub.run"])
    swap.rollback(rep)
    assert sub.run(5) == 16


def test_triton_runtime_provenance_helper_bfs_and_direct_plan() -> None:
    """Verify _record_triton_launch records both kernel and cross-file helper under enclosing stages,
    allowing plan.plan() to approve MODEL_FORWARD directly without static AST alias guessing!"""
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "kernels" / "ops").mkdir(parents=True)
        rel_h = "kernels/ops/helper_k.py"
        rel_c = "kernels/ops/caller_k.py"
        h1 = "import triton\n@triton.jit\ndef dev_h(x): return x + 1\n"
        h2 = h1.replace("x + 1", "x + 2")
        (pkg / rel_h).write_text(h1)
        (pkg / rel_c).write_text("import triton\n@triton.jit\ndef caller_k(x): return x\n")

        # Build lightweight mock JITFunction objects carrying real compiled code from pkg/kernels/ops/
        class FakeJIT:
            def __init__(self, fn):
                self.fn = fn

        ns_h: dict = {}
        exec(compile("def dev_h(x): return x + 1\n", str(pkg / rel_h), "exec"), ns_h)
        jit_h = FakeJIT(ns_h["dev_h"])
        ns_cold: dict = {}
        exec(compile("def cold_sibling(x): return x + 9\n", str(pkg / rel_c), "exec"), ns_cold)
        jit_cold = FakeJIT(ns_cold["cold_sibling"])
        ns_attr: dict = {}
        exec(compile("def sum(x): return x\n", str(pkg / rel_c), "exec"), ns_attr)
        jit_attr = FakeJIT(ns_attr["sum"])
        ns_c: dict = {"dev_h": jit_h, "cold_sibling": jit_cold, "sum": jit_attr}
        exec(compile("def caller_k(x, tl): return tl.sum(dev_h(x))\n", str(pkg / rel_c), "exec"), ns_c)
        jit_c = FakeJIT(ns_c["caller_k"])

        st = recorder._RecorderState(td, str(pkg))
        st.general_armed = True
        st.thread_stack().append(Stage.FWD)
        recorder._record_triton_launch(st, jit_c)

        assert f"{rel_c}::caller_k" in st.functions and Stage.FWD in st.functions[f"{rel_c}::caller_k"]
        assert f"{rel_h}::dev_h" in st.functions and Stage.FWD in st.functions[f"{rel_h}::dev_h"]
        assert f"{rel_h}::dev_h" in st.loaded_kernels
        # Unrelated sibling kernel AND attribute-only name (`tl.sum`) must NOT be marked observed!
        assert f"{rel_c}::cold_sibling" not in st.functions
        assert f"{rel_c}::sum" not in st.functions

        # In-place swap changes `jit_c.fn.__code__` while preserving `id(jit_c)`: new helper MUST be recorded!
        ns_h2: dict = {}
        exec(compile("def dev_h2(x): return x + 3\n", str(pkg / rel_h), "exec"), ns_h2)
        ns_c["dev_h2"] = FakeJIT(ns_h2["dev_h2"])
        exec(compile("def caller_k(x, tl): return tl.sum(dev_h2(x))\n", str(pkg / rel_c), "exec"), ns_c)
        jit_c.fn = ns_c["caller_k"]
        recorder._record_triton_launch(st, jit_c)
        assert f"{rel_h}::dev_h2" in st.functions and f"{rel_h}::dev_h2" in st.loaded_kernels

        # Now plan() approves MODEL_FORWARD for editing helper_k.py purely from runtime provenance!
        r_rank = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions=st.functions,
            loaded_kernels=tuple(sorted(st.loaded_kernels)),
            loaded_files=(rel_h, rel_c),
        )
        pl = plan.plan(
            changes=[FileChange(path=rel_h, old=h1, new=h2)],
            records=[r_rank],
            source_tree=SourceTree(str(pkg)),
            kernels=(kernels.TritonKernelAdapter(),),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl.level == Level.MODEL_FORWARD and not pl.reload_weights


def test_v3_final_audit_fixes_backends_cad_and_added_helper_defaults() -> None:
    from sglang.srt.live_update import differ

    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "kernels" / "ops").mkdir(parents=True)
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel_k = "kernels/ops/be_kern.py"
        k1 = "import triton\n@triton.jit\ndef bk(x): return x + 1\n"
        k2 = k1.replace("x + 1", "x + 2")
        (pkg / rel_k).write_text(k1)

        # 1. Kernel observed in Stage.BACKENDS must schedule Stage.BACKENDS + Stage.GRAPHS!
        r_be = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel_k}::bk": {Stage.BACKENDS: ()}},
            loaded_kernels=(f"{rel_k}::bk",),
            loaded_files=(rel_k,),
        )
        pl_be = plan.plan(
            changes=[FileChange(path=rel_k, old=k1, new=k2)],
            records=[r_be],
            source_tree=SourceTree(str(pkg)),
            kernels=(kernels.TritonKernelAdapter(),),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_be.level == Level.MODEL_FORWARD
        assert Stage.BACKENDS in pl_be.rerun and Stage.GRAPHS in pl_be.rerun

        # 2. Rank code_as_data must NOT mask HTTP FULL_RESTART or weight reload obligations!
        rel_sh = "srt/layers/shared_cad.py"
        s1 = "def f(): return 1\n"
        s2 = "def f(): return 2\n"
        (pkg / rel_sh).write_text(s1)
        r_rank = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel_sh}::f": {Stage.WEIGHTS: ()}},
            code_as_data=(rel_sh,),
            loaded_files=(rel_sh,),
        )
        r_http = StageRecord(
            pid=1,
            role=ProcessRole.HTTP,
            rank=0,
            coverage_complete=True,
            functions={f"{rel_sh}::f": {Stage.SERVE: ()}},
            loaded_files=(rel_sh,),
        )
        pl_cad = plan.plan(
            changes=[FileChange(path=rel_sh, old=s1, new=s2)],
            records=[r_http, r_rank],
            source_tree=SourceTree(str(pkg)),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_cad.level == Level.FULL_RESTART and pl_cad.reload_weights is True

        # 2b. Non-Python asset registered in HTTP/WD code_as_data escalates monotonically!
        rel_json = "srt/layers/table.json"
        (pkg / rel_json).write_text('{"v": 1}\n')
        r_http_json = StageRecord(pid=1, role=ProcessRole.HTTP, rank=0, coverage_complete=True, code_as_data=(rel_json,))
        r_wd_json = StageRecord(pid=3, role=ProcessRole.WEIGHT_DAEMON, rank=0, coverage_complete=True, code_as_data=(rel_json,))
        pl_json = plan.plan(
            changes=[FileChange(path=rel_json, old='{"v": 1}\n', new='{"v": 2}\n')],
            records=[r_http_json, r_wd_json, r_rank],
            source_tree=SourceTree(str(pkg)),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_json.level == Level.FULL_RESTART and pl_json.reload_weights is True

    # 3. Added helper with non-literal default must be refused in differ.py (matching swap.py)!
    d1 = "def run(x): return x + 1\n"
    d2 = "def _helper(x, dt=torch.bfloat16): return x\ndef run(x): return _helper(x)\n"
    fd = differ.diff_source(d1, d2)
    assert not fd.added and any("_helper" in r for r in fd.refused)

