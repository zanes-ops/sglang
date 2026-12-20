"""Exercise commit, inverse publication and recovery with two independent interpreters' namespaces."""

import asyncio
import hashlib
import sys
from types import ModuleType, SimpleNamespace

import msgspec
import pytest
import torch
from sglang.srt.live_update import cuda_jit_adapter as cuda
from sglang.srt.live_update import recorder, stages, swap
from sglang.srt.live_update.host import Admission, LiveUpdateMiddleware
from sglang.srt.live_update.kernels import KernelBuild, TritonKernelAdapter
from sglang.srt.live_update.manager import (
    LiveUpdateManager,
    Phase,
    RankStep,
    RankUpdater,
    decode_rank_step_replies,
    format_live_update_reply,
)
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.managers.io_struct import parse_live_update_http_json
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

MODEL = "srt/models/example.py"
SAMPLER = "srt/layers/sampler.py"
OLD = "class Model:\n    def forward(self, x): return x+1\n"
SAMPLE = OLD.replace("Model", "Sampler")
FLAGS = {"allow_live_runtime": True, "backend_certified": True}


def _module(name, src, file):
    mod = ModuleType(name)
    mod.__file__ = str(file)
    exec(compile(src, mod.__file__, "exec", dont_inherit=True), vars(mod))  # noqa: S102 - fixed fixture
    return mod


class Rank:
    def __init__(self, tree, rank):
        self.record = StageRecord(
            role=ProcessRole.RANK,
            rank=rank,
            pid=rank + 100,
            coverage_complete=True,
            functions={
                MODEL + "::Model.forward": {Stage.GRAPHS: ()},
                SAMPLER + "::Sampler.forward": {Stage.SERVE: ()},
            },
            loaded_files=(MODEL, SAMPLER),
        )
        self.modules = {
            path: _module(path, tree.read(path), tree.root + "/" + path)
            for path in (MODEL, SAMPLER)
        }
        self.updater = RankUpdater(
            rank,
            self,
            pid=self.record.pid,
            module_resolver=self.modules.get,
            snapshot_fn=lambda: self.record,
        )
        self.model = torch.nn.Linear(3, 4)
        self.epoch = self.stashed_graph_epoch = ""
        self.closed = self.fail = self.damage = self.busy = False
        self.captures = self.flushes = self.reentries = 0

    def is_fully_idle(self):
        return not self.busy

    def set_live_update_gate(self, closed):
        self.closed = closed

    def request_event_loop_reentry(self):
        self.reentries += 1

    def flush_cache(self):
        self.flushes += 1
        return True

    def can_stash_cuda_graphs(self):
        return True

    def stash_cuda_graphs(self, epoch, baseline):
        self.stashed_graph_epoch = epoch
        self.sig = baseline

    def restore_stashed_cuda_graphs(self, epoch):
        assert epoch and epoch == self.stashed_graph_epoch
        self.stashed_graph_epoch = ""
        return self.sig

    def release_cuda_graphs(self, evict_stash=True):
        if evict_stash:
            self.stashed_graph_epoch = ""

    def capture_model_signature(self):
        return stages.capture_module_tree_signature(self.model)

    def verify_model_signature(self, sig):
        stages.verify_module_tree_signature(self.model, sig)

    def invalidate_cuda_graph_archive(self):
        pass

    def init_all_cuda_graphs(self):
        self.captures += 1
        if self.damage:
            self.model.weight.data[1, 2] += 1
        if self.fail:
            raise RuntimeError("capture failed")


class Group:
    def __init__(self, tree):
        self.ranks = [Rank(tree, i) for i in range(2)]
        self.steps = []
        self.restarts = []
        self.abort_error = False

    def expected_processes(self):
        return [(ProcessRole.RANK, i, 100 + i, 0) for i in range(2)]

    def collect_records(self, deadline_s):
        return [r.record for r in self.ranks]

    def run_rank_step(self, tx_id, step, deadline_s, **kw):
        self.steps.append(step)
        if self.abort_error and step == RankStep.ABORT:
            raise TimeoutError()
        replies = [r.updater.handle_step(tx_id, step, **kw) for r in self.ranks]
        wire = msgspec.json.decode(msgspec.json.encode(replies))
        return decode_rank_step_replies([SimpleNamespace(replies=wire)])

    def warm_restart(self, **payload):
        self.restarts.append(payload)


@pytest.fixture
def engine(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: OLD, SAMPLER: SAMPLE})
    group = Group(tree)
    return tree, group, LiveUpdateManager(tree, group, **FLAGS)


@pytest.mark.parametrize("evict", [True, False])
def test_fast_undo_votes_before_any_rank_rebuilds(engine, evict, monkeypatch):
    tree, group, mgr = engine
    digest = tree.digest()
    bound = [r.modules[MODEL].Model().forward for r in group.ranks]
    prep = mgr.prepare({MODEL: OLD.replace("+1", "*3")}, digest)
    assert prep.success and [f(3) for f in bound] == [4, 4]
    commit = mgr.commit(digest, tx_id=prep.tx_id)
    assert commit.success and commit.graph_action == "recapture"
    assert [f(3) for f in bound] == [9, 9]
    if evict:
        group.ranks[1].stashed_graph_epoch = ""
    group.steps.clear()
    monkeypatch.setattr(
        "sglang.srt.live_update.manager.make_plan",
        lambda *a, **k: pytest.fail("replanned"),
    )
    undo = mgr.rollback()
    assert undo.success and undo.tree_digest == digest
    assert undo.graph_action == ("recapture" if evict else "restore")
    assert [f(3) for f in bound] == [4, 4]
    assert [r.captures for r in group.ranks] == [1 + evict] * 2
    assert group.steps.count(RankStep.UNDO) == 1
    assert (RankStep.REBUILD_AND_VERIFY in group.steps) == evict
    assert mgr.rollback().error_code == "no_rollback_history"


def test_noop_and_runtime_inverse_preserve_identity(engine, monkeypatch):
    tree, group, mgr = engine
    d = tree.digest()
    assert mgr.commit(d, files={MODEL: OLD + "# comment"}).success
    assert mgr.rollback().graph_action == "noop"
    monkeypatch.setattr(
        stages,
        "clear_sglang_lru_caches",
        lambda: pytest.fail("dropped graph references"),
    )
    new = "import math\ndef _twice(x): return math.floor(x)*2\n" + SAMPLE.replace(
        "x+1", "_twice(x)"
    )
    old = group.ranks[0].modules[SAMPLER].Sampler().forward
    assert mgr.commit(d, files={SAMPLER: new}).success
    assert old(3.1) == 6
    assert mgr.rollback().graph_action == "undo"
    assert old(3) == 4 and not hasattr(group.ranks[0].modules[SAMPLER], "_twice")
    assert all(
        r.flushes == 2 and r.reentries == 2 and r.captures == 0 for r in group.ranks
    )


@pytest.mark.parametrize("damage", [False, True])
def test_post_capture_failure_verifies_weights_before_reuse(engine, damage):
    tree, group, mgr = engine
    group.ranks[1].damage = damage
    group.ranks[1].fail = True
    result = mgr.commit(tree.digest(), files={MODEL: OLD.replace("1", "3")})
    assert result.error_code == "recovered_via_warm_restart"
    assert tree.read(MODEL) == OLD
    assert group.restarts[-1]["reload_weights"] is damage


def test_strict_control_plane_and_failed_abort(engine):
    tree, group, mgr = engine
    d = tree.digest()
    assert mgr.execute(Phase.CAPABILITIES).capabilities["ready"]
    helper = "def _h(x):return x*2\n" + OLD.replace("x+1", "_h(x)")
    refused = mgr.commit(d, files={MODEL: helper})
    assert not refused.success and format_live_update_reply(refused).diagnostics
    assert (
        mgr.commit(d, files={MODEL: "def broken("}, allow_fallback=True).error_code
        == "fix_source"
    )
    assert (
        mgr.restart(d, files={"srt/server_args.py": "x=3"}).error_code
        == "external_cold_start"
    )
    assert not group.steps and not group.restarts
    group.abort_error = group.ranks[0].busy = True
    assert not mgr.commit(d, files={MODEL: helper}, allow_fallback=True).success
    assert mgr.is_unhealthy and not mgr.status().ready and not group.restarts


def test_swap_checks_live_identity_and_local_and_dotted_imports():
    import xml.etree.ElementTree

    src = "def run(): return None"
    for imp, expected in (
        ("import xml.etree.ElementTree", xml),
        ("import xml.etree.ElementTree as xml", xml.etree.ElementTree),
    ):
        m = _module("m", src, "m.py")
        updated = imp + "\ndef run(): return xml"
        report = swap.apply(m, src, updated)
        assert m.run() is expected
        swap.rollback(report)
        assert m.run() is None and not hasattr(m, "xml")
    bad = "def run():\n    from math import absent_binding\n    return absent_binding"
    with pytest.raises(swap.Refused):
        swap.apply(m, src, bad)
    m.run.__code__ = compile("def run(): return 55", "m.py", "exec").co_consts[0]
    with pytest.raises(swap.Refused, match="fingerprint"):
        swap.apply(m, src, "def run(): return 2")


def test_content_and_real_graph_key_checks():
    model = torch.nn.Module()
    model.register_buffer("buf", torch.arange(20000).view(100, 200).t())
    sig = stages.capture_module_tree_signature(model)
    model.buf[91, 27] += 1
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, sig)
    sig = stages.capture_module_tree_signature(model)
    model.buf = model.buf.clone()
    with pytest.raises(stages.WeightCorruptedError):
        stages.verify_module_tree_signature(model, sig)
    graph = SimpleNamespace(
        capture_bs=[1, 4, 8], backend=SimpleNamespace(_graphs={1: 1, 4: 1, 8: 1})
    )
    runner = SimpleNamespace(
        decode_cuda_graph_runner=graph,
        prefill_cuda_graph_runner=None,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(1)),
        token_to_kv_pool=None,
        token_to_kv_pool_allocator=object(),
    )
    sched = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
    before = stages.capture_scheduler_invariants(sched)
    del graph.backend._graphs[4]
    with pytest.raises(RuntimeError, match="coverage"):
        stages.verify_scheduler_invariants(
            before, stages.capture_scheduler_invariants(sched), graph_changed=True
        )
    graph.backend._graphs[4] = 1
    runner.req_to_token_pool.req_to_token = torch.ones(1)
    with pytest.raises(RuntimeError, match="pool"):
        stages.verify_scheduler_invariants(
            before, stages.capture_scheduler_invariants(sched), graph_changed=False
        )


def test_triton_does_not_execute_module_and_activation_is_atomic(tmp_path, monkeypatch):
    class JITFunction:
        def __init__(self, fn):
            self.fn = fn
            self.cache = {}

    tree = SourceTree(str(tmp_path))
    files = {f"srt/layers/k{i}.py": "@jit\ndef op(x): return x+1\n" for i in range(2)}
    tree.write(files)
    modules = []
    for path, src in files.items():
        name = "sglang." + path[:-3].replace("/", ".")
        mod = ModuleType(name)
        mod.__file__ = str(tmp_path / path)
        mod.jit = JITFunction
        exec(compile(src, mod.__file__, "exec", dont_inherit=True), vars(mod))  # noqa: S102 - fixed fixture
        modules.append(mod)
        monkeypatch.setitem(sys.modules, name, mod)
    files = {
        k: v.replace("+1", "+9") + "raise AssertionError('do not execute')\n"
        for k, v in files.items()
    }
    tree.write(files)
    adapter = TritonKernelAdapter()
    builds = [
        KernelBuild(
            name=k,
            path=k,
            digest=hashlib.sha256(v.encode()).hexdigest(),
            family=adapter.family,
            symbols=("op",),
        )
        for k, v in files.items()
    ]
    with pytest.raises(RuntimeError):
        adapter.activate([builds[0], msgspec.structs.replace(builds[1], digest="bad")])
    assert modules[0].op.fn(2) == 3
    undo = adapter.activate(builds)
    assert modules[0].op.fn(2) == 11
    adapter.activate(undo)
    assert modules[0].op.fn(2) == 3


def test_cached_cuda_export_follows_verified_binding_and_manifest(
    tmp_path, monkeypatch
):
    runtime = cuda._Bindings()
    monkeypatch.setattr(cuda, "_RUNTIME", runtime)
    history = []
    monkeypatch.setattr(
        recorder, "replace_cuda_jit_spec", lambda sid, token: history.append(token)
    )

    def build(i):
        f = tmp_path / f"kernel{i}.so"
        f.write_bytes(bytes([i]))
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        return cuda.JitManifest(
            spec_id="k",
            spec_json="{}",
            deps=(("test.cuh", "s"),),
            digest=f"build:deps:{sha}",
            so_path=str(f),
            binary_sha256=sha,
            exports=("run",),
        )

    old, new = build(1), build(2)
    previous = cuda._write_manifest(tmp_path / "original.json", old)
    b = cuda._ActiveBinding(
        build=old.build(True),
        manifest=old,
        manifest_path=str(previous),
        module=SimpleNamespace(run=lambda: 1),
    )
    runtime.active["k"] = runtime.resident["k", old.digest] = b
    adapter = cuda.CudaJitKernelAdapter(
        module_loader=lambda _: SimpleNamespace(run=lambda: 2)
    )
    fn = cuda._LiveJitModuleProxy("k").run
    sidecar = cuda._sidecar_path(tmp_path / "kernel2.so")
    cuda._write_manifest(
        sidecar, msgspec.structs.replace(new, binary_sha256="tampered")
    )
    with pytest.raises(RuntimeError):
        adapter.activate([new.build()])
    assert fn() == 1
    cuda._write_manifest(sidecar, new)
    undo = adapter.activate([new.build()])
    assert fn() == 2
    adapter.activate(undo)
    assert fn() == 1 and history[-1] == cuda.make_manifest_token("k", previous)


def test_http_object_and_websocket_root_path():
    assert (
        parse_live_update_http_json(
            b'{"phase":"commit","allow_fallback":true}'
        ).allow_fallback
        is True
    )
    for body in (
        b"[]",
        b'{"allow_fallback":1}',
        b'{"allow_fallback":"yes"}',
        b'{"unknown":true}',
    ):
        with pytest.raises((ValueError, msgspec.DecodeError)):
            parse_live_update_http_json(body)

    async def run():
        sent = []

        async def send(msg):
            sent.append(msg)

        async def app(scope, receive, send):
            await send("passed")

        tm = SimpleNamespace(live_update_manager=SimpleNamespace(is_unhealthy=True))
        middleware = LiveUpdateMiddleware(app, Admission(tm))
        await middleware({"type": "websocket", "path": "/ws"}, None, send)
        await middleware(
            {"type": "http", "root_path": "/metrics", "path": "/metrics/live_update"},
            None,
            send,
        )
        assert sent == [{"type": "websocket.close", "code": 1013}, "passed"]

    asyncio.run(run())


def test_prepare_rechecks_the_plan_and_undo_does_not_snapshot(engine, monkeypatch):
    tree, group, mgr = engine
    base = tree.digest()
    prep = mgr.prepare({MODEL: OLD.replace("1", "2")}, base)
    assert prep.success
    group.ranks[1].record = msgspec.structs.replace(
        group.ranks[1].record,
        functions={MODEL + "::Model.forward": {Stage.WEIGHTS: ()}},
    )
    failed = mgr.commit(base, tx_id=prep.tx_id)
    assert not failed.success and tree.digest() == base
    assert all(not r.closed for r in group.ranks)
    assert mgr.commit(base, files={SAMPLER: SAMPLE.replace("+1", "+9")}).success
    monkeypatch.setattr(
        group,
        "collect_records",
        lambda **kw: pytest.fail("FAST_UNDO took a second snapshot"),
    )
    assert mgr.rollback().success


def test_explicit_weight_fallback_rechecks_identical_obligations(engine):
    tree, group, mgr = engine
    updated = OLD + "    def load_weights(self): return 1\n"
    result = mgr.commit(tree.digest(), files={MODEL: updated}, allow_fallback=True)
    assert (
        result.success
        and result.plan.reload_weights
        and group.restarts[-1]["reload_weights"]
    )
    assert group.steps == [RankStep.QUIESCE]


@pytest.mark.parametrize("root", ["/ready", "/metrics-ns", "/health"])
def test_actual_asgi_route_and_admin_enforcement(engine, monkeypatch, root):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sglang.srt.entrypoints import http_server
    from sglang.srt.managers import tokenizer_control_mixin as mixin
    from sglang.srt.utils.auth import add_api_key_middleware

    tree, _, mgr = engine
    tm = mixin.TokenizerControlMixin()
    tm.rid_to_state = {}
    tm.auto_create_handle_loop = lambda: None
    tm.live_update_manager = mgr
    tm.live_update_admission = Admission(tm)
    monkeypatch.setattr(
        http_server, "_global_state", SimpleNamespace(tokenizer_manager=tm)
    )
    monkeypatch.setattr(
        mixin,
        "get_exec",
        lambda: SimpleNamespace(features=SimpleNamespace(enable_live_update=True)),
    )
    app = FastAPI()
    app.post("/live_update")(http_server.live_update)
    app.add_middleware(LiveUpdateMiddleware, admission=tm.live_update_admission)
    add_api_key_middleware(app, get_keys=lambda: ("user", "secret"))
    with TestClient(app, root_path=root) as client:
        url = root + "/live_update"
        assert client.post(url, json={"phase": "status"}).status_code == 401
        client.headers["authorization"] = "Bearer user"
        assert client.post(url, json={"phase": "commit"}).status_code == 401
        client.headers["authorization"] = "Bearer secret"
        assert (
            client.post(
                url, json={"phase": "commit", "allow_fallback": "yes"}
            ).status_code
            == 400
        )
        info = client.post(url, json={"phase": "capabilities"}).json()
        assert "supported_kernel_families" in info["capabilities"]
        result = client.post(
            url,
            json={
                "phase": "commit",
                "base_digest": tree.digest(),
                "files": {SAMPLER: SAMPLE.replace("+1", "+4")},
            },
        ).json()
        assert result["success"] and result["level"] == "Runtime"
        assert (
            client.post(url, json={"phase": "rollback"}).json()["graph_action"]
            == "undo"
        )


def test_request_id_isolates_late_rank_replies():
    from sglang.srt.live_update.host import HttpWorkerSupervisor

    async def run():
        async def send(req):
            host.receive(SimpleNamespace(rid="stale"))
            host.receive(SimpleNamespace(rid=req.rid))

        tm = SimpleNamespace(_async_dispatch_to_scheduler=send)
        host = HttpWorkerSupervisor(tm, None, [])
        assert (await host._exchange(SimpleNamespace(rid="fresh"))).rid == "fresh"
        assert not host.waiters

    asyncio.run(run())


def test_metadata_capture_receives_key_and_reset_recovers(monkeypatch):
    from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph

    glue = MetadataGlueGraph("cpu")
    glue.disabled = True
    glue.reset()
    assert not glue.disabled
    keys = []
    monkeypatch.setattr(
        glue, "_capture", lambda backend, batch, state, key: keys.append(key)
    )
    backend = SimpleNamespace(
        attn_backend_list=None, requires_eager_metadata_for=lambda mode: False
    )
    glue._states["key"] = {"graph": None, "warmups": glue.NUM_WARMUP}
    glue.run(backend, SimpleNamespace(forward_mode=None), "key")
    assert keys == ["key"]


def test_peer_pointer_rows_and_managers_recycle(monkeypatch):
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar

    class Handle:
        def __init__(self, **kw):
            self.closed = False

        def close(self):
            assert not self.closed
            self.closed = True

        destroy = close

    monkeypatch.setattr(ar, "IPCManager", Handle)
    monkeypatch.setattr(ar, "VmmGraphInputManager", Handle)
    monkeypatch.setattr(ar, "_MAX_GRAPH_INPUTS", 8)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    comm = object.__new__(ar.CustomAllReduceV2)
    comm.disabled = False
    comm._supports_graph_inputs = True
    comm._in_capture = False
    comm._stashed_graph_slot = None
    comm._pending_graph_inputs = []
    comm.rank, comm.world_size, comm.group, comm.device = 0, 2, None, "cpu"
    comm._peer_ptr_table = torch.zeros((8, 2), dtype=torch.uint64)
    comm._new_graph_inputs(0, False)
    try:
        data = torch.zeros(4)
        row = comm._allocate_graph_row(data, 16)
        comm.register_peer_mapped_inputs([[11, 12]])
        baseline = comm._ipc_manager
        for i in range(5):
            comm.stash_graph_inputs()
            assert comm._row_base == 4
            tmp = comm._allocate_graph_row(data, 16)
            assert tmp.data_ptr() != row.data_ptr()
            comm.register_peer_mapped_inputs([[33, 34]])
            candidate = comm._ipc_manager
            comm.reset_graph_inputs()
            assert candidate.closed and not baseline.closed
            comm.restore_stashed_graph_inputs()
            assert comm._row_base == 0 and comm._num_registered_rows == 1
            assert row.tolist() == [11, 12]
        comm.stash_graph_inputs()
        comm.evict_stashed_graph_inputs()
        assert baseline.closed
    finally:
        comm.disabled = True


@pytest.mark.parametrize("slot", [None, 0])
def test_stash_round_trip_keeps_stream_pool_buffers_and_pins(monkeypatch, slot):
    from sglang.srt.live_update import worker

    events = []
    old_pool = object()
    old_stream = SimpleNamespace(device="cuda", cuda_stream=7)
    registry = SimpleNamespace(
        graph_memory_pool=old_pool,
        graph_pool_borrow=None,
        stream=old_stream,
        graph_tms_slot=slot,
    )
    graph = SimpleNamespace(
        backend=SimpleNamespace(cleanup=lambda: events.append("baseline freed"))
    )
    runner = SimpleNamespace(
        model=torch.nn.Linear(3, 2),
        decode_cuda_graph_runner=graph,
        prefill_cuda_graph_runner=None,
        eager_runner=object(),
        attn_backend=object(),
        graph_shared_output=object(),
    )
    saver = SimpleNamespace(
        pause=lambda tag: events.append(("pause", tag)),
        resume=lambda tag: events.append(("resume", tag)),
    )
    adapter = worker.SchedulerAdapter(
        SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner), memory_saver_adapter=saver
        )
    )
    tables = {0: torch.ones(2)}
    old_table = tables[0]
    compiled = object()
    monkeypatch.setattr(worker, "snapshot_triton_compiled_kernels", lambda: [compiled])
    monkeypatch.setattr(worker, "_drain", lambda: None)
    monkeypatch.setattr(worker, "get_resources", lambda: registry)
    monkeypatch.setattr(worker, "get_stream", lambda name: registry.stream)
    monkeypatch.setattr(
        worker, "set_stream", lambda name, v: setattr(registry, "stream", v)
    )
    monkeypatch.setattr(
        worker,
        "_bind_pool",
        lambda value, borrow=None: setattr(registry, "graph_memory_pool", value),
    )
    monkeypatch.setattr(worker.pool, "get_resources", lambda: registry)
    monkeypatch.setattr(worker.pool, "_teardown_borrow_pool", lambda: None)
    monkeypatch.setattr(worker.pool, "graph_pool_borrow_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda **kw: SimpleNamespace(cuda_stream=9)
    )
    monkeypatch.setattr(stages, "named_buffers_signature", lambda: {"buf": (8, 4)})
    monkeypatch.setattr(stages, "rounding_tables", lambda: tables)
    monkeypatch.setattr(stages, "clear_sglang_lru_caches", lambda **kw: None)
    sig = adapter.capture_model_signature()
    adapter.stash_cuda_graphs("old", sig)
    assert (
        registry.stream is not old_stream
        and not tables
        and registry.graph_memory_pool is None
    )
    assert registry.graph_tms_slot == (None if slot is None else 1)
    runner.decode_cuda_graph_runner = SimpleNamespace(
        backend=SimpleNamespace(cleanup=lambda: events.append("candidate freed"))
    )
    adapter.release_cuda_graphs(evict_stash=False)
    assert adapter.restore_stashed_cuda_graphs("old") == sig
    assert tables[0] is old_table and compiled in adapter._pins
    assert registry.stream is old_stream and registry.graph_memory_pool is old_pool
    assert runner.decode_cuda_graph_runner is graph and not adapter.stashed_graph_epoch
    assert "candidate freed" in events and "baseline freed" not in events
    if slot is not None:
        assert events == [
            ("pause", "cuda_graph_slot_0"),
            "candidate freed",
            ("resume", "cuda_graph_slot_0"),
        ]


def test_stash_vote_and_serving_headroom_include_real_reserves(monkeypatch):
    from sglang.srt.environ import envs
    from sglang.srt.live_update import worker
    from sglang.srt.mem_cache import host_memory

    mib = 1 << 20
    runner = SimpleNamespace(
        sampling_prewarm_result=SimpleNamespace(sampling_headroom_bytes=60 * mib),
        post_capture_transient_bytes=20 * mib,
        eager_runner=None,
        decode_cuda_graph_runner=object(),
    )
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=runner),
        tp_group=SimpleNamespace(world_size=2),
        memory_saver_adapter=SimpleNamespace(enabled=True),
    )
    adapter = worker.SchedulerAdapter(scheduler)
    res = SimpleNamespace(graph_tms_slot=None, graph_memory_pool=object())
    monkeypatch.setattr(worker, "get_resources", lambda: res)
    monkeypatch.setattr(worker.pool, "get_resources", lambda: res)
    monkeypatch.setattr(worker.pool, "estimate_graph_pool_bytes", lambda _: 100 * mib)
    monkeypatch.setattr(worker.pool, "graph_pool_borrow_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (50 * mib, 1000 * mib))
    with (
        envs.SGLANG_LIVE_UPDATE_CAPTURE_MIB.override(80),
        envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.override(10),
    ):
        assert not adapter.can_stash_cuda_graphs()
        with pytest.raises(RuntimeError, match="headroom"):
            stages.verify_serving_headroom(scheduler)
        res.graph_tms_slot = 1
        monkeypatch.setattr(host_memory, "host_memory_headroom_bytes", lambda: 10 << 30)
        assert adapter.can_stash_cuda_graphs()
        monkeypatch.setattr(host_memory, "host_memory_headroom_bytes", lambda: 1)
        assert not adapter.can_stash_cuda_graphs()
        monkeypatch.setattr(worker.pool, "graph_pool_borrow_enabled", lambda: True)
        assert stages.serving_reserve(runner) == 20 * mib
        with envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.override(100):
            assert stages.serving_reserve(runner) == 100 * mib


@pytest.mark.parametrize("enabled", [False, True])
def test_worker_generation_reuses_only_verified_daemon(enabled):
    from sglang.srt.environ import envs
    from sglang.srt.live_update.warm_restart import (
        WarmRestartCoordinator,
        WarmRestartHandles,
        WeightCacheGenerationTracker,
    )

    events = []
    tm = SimpleNamespace()

    def spawn(*args):
        group = SimpleNamespace(
            scheduler_procs=[],
            all_child_pids=[1, 2],
            scheduler_infos=[{"max_req_input_len": 500}],
            wait_for_ready=lambda: events.append("ready"),
        )
        return group, []

    handles = WarmRestartHandles(
        None,
        lambda *_: (tm, None),
        None,
        None,
        spawn()[0],
        weight_tracker=WeightCacheGenerationTracker("weights", enabled=enabled),
    )
    host = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: None,
        launch_schedulers_fn=spawn,
        launch_detokenizers_fn=lambda **kw: ([], []),
        watchdog_factory=lambda *a: SimpleNamespace(
            start=lambda: None, stop=lambda: None
        ),
        set_global_state_fn=lambda *a: None,
        server_up_status="up",
        refresh_weight_daemon_fn=lambda key, gen: events.append((key, gen)),
        on_teardown_state_fn=lambda active: events.append(active),
        kill_fn=lambda pid, sig: events.append(("kill", pid)),
        reap_fn=lambda pid: events.append(("join", pid)),
    )

    def restart(weights, reload):
        return host.warm_restart(
            tree_digest="new",
            weight_digest=weights,
            forward_digest="f",
            reload_weights=reload,
            invalidate_graph_archive=True,
            ready=lambda: events.append("verified"),
        )

    with (
        envs.SGLANG_LIVE_UPDATE_GEN.override(0),
        envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.override(""),
    ):
        assert restart("weights", False)["reused_weight_cache"] is enabled
        assert events == [
            True,
            ("kill", 1),
            ("kill", 2),
            ("join", 1),
            ("join", 2),
            "ready",
            "verified",
            False,
        ]
        assert not restart("new", False)["reused_weight_cache"]
        assert not restart("new", True)["reused_weight_cache"]
        assert envs.SGLANG_LIVE_UPDATE_GEN.get() == 3
        assert envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.get() == (
            "daemon:2" if enabled else ""
        )
        assert (("new", 1) in events and ("new", 2) in events) is enabled


def test_locked_status_and_unhealthy_read_never_wait_for_writer(engine):
    _, _, manager = engine
    admission = Admission(SimpleNamespace(live_update_manager=manager))
    with manager.lock:
        assert not admission.closed
        assert manager.execute("status").status.ready
        assert manager.execute("prepare").error_code == "busy"


def test_admin_startup_exclusions_are_validated_at_launch(monkeypatch):
    from collections import defaultdict

    from sglang.srt.arg_groups import validation_hook as vh
    from sglang.srt.environ import envs

    class Config(defaultdict):
        __getattr__ = defaultdict.__getitem__

    cfg = Config(
        lambda: None,
        enable_live_update=True,
        device="cuda",
        admin_api_key="admin",
        disaggregation_mode="null",
        nnodes=1,
        pp_size=1,
        dcp_size=1,
        dp_size=1,
        tokenizer_worker_num=1,
        detokenizer_worker_num=1,
    )
    monkeypatch.setattr(vh, "resolving_view", lambda raw: raw)
    monkeypatch.setattr(
        vh, "get_platform", lambda: SimpleNamespace(is_cuda=True, is_hip=False)
    )
    monkeypatch.setattr(vh, "attn_dp_enabled_of", lambda raw: False)
    with envs.SGLANG_RUST_SERVER.override(False):
        for mode in ("daemon", "off"):
            cfg["weight_cache_mode"] = mode
            vh.validate_live_update(cfg)
        for key, value in {
            "weight_cache_mode": "client",
            "skip_tokenizer_init": True,
            "cuda_graph_persistence": "save",
            "cuda_graph_persistence_config": {},
        }.items():
            before = cfg[key]
            cfg[key] = value
            with pytest.raises(ValueError, match="enable-live-update"):
                vh.validate_live_update(cfg)
            cfg[key] = before
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        pytest.raises(ValueError, match="RUST_SERVER"),
    ):
        vh.validate_live_update(cfg)


def test_rank_wire_rejects_missing_outcome_and_out_of_order_finalize(engine):
    from sglang.srt.live_update.manager import handle_scheduler_live_update_step
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

    _, group, _ = engine
    updater = group.ranks[0].updater

    def rpc(step, tx="tx"):
        request = LiveUpdateWorkerReqInput(rid="rid", tx_id=tx, step=step.value)
        return handle_scheduler_live_update_step(updater, request)

    output = rpc(RankStep.QUIESCE)
    assert decode_rank_step_replies([output])[0].ok
    del output.replies[0]["ok"]
    with pytest.raises(RuntimeError):
        decode_rank_step_replies([output])
    assert not decode_rank_step_replies([rpc(RankStep.FINALIZE)])[0].ok
    assert not decode_rank_step_replies([rpc(RankStep.ABORT, "stale")])[0].ok
    assert group.ranks[0].closed
    assert decode_rank_step_replies([rpc(RankStep.ABORT)])[0].ok
    assert not group.ranks[0].closed


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
