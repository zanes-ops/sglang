"""Offline checks on real function bodies and pinned planner. No server or accelerator."""

import argparse
import ast
import json
import math
import sys
import tarfile
import tempfile
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS

from runner import scenario as sc
from runner.witness import require
from verify_release import RELEASE, release_archive


def isolated_method(text, cls, symbol, **env):
    module = ast.parse("from __future__ import annotations")
    body = next(
        n.body
        for n in ast.parse(text).body
        if isinstance(n, ast.ClassDef) and n.name == cls
    )
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == symbol)
    module.body.append(node)
    exec(compile(module, cls, "exec"), env)
    return type(cls, (), {symbol: env[symbol]})()


def ranking(snapshots):
    count = 0
    for index in (0, 1):
        obj = isolated_method(
            snapshots[index][sc.TOK], "TokenizerManager", "add_logprob_to_meta_info"
        )
        for finished in (False, True):
            for values in [[], [-1.0], [-0.3, -2.2, -0.5], [-1e-4] * 100]:
                state = NS(
                    input_token_logprobs_val=[],
                    input_token_logprobs=[],
                    output_token_logprobs_val=values,
                    output_token_logprobs=[(v, i, None) for i, v in enumerate(values)],
                )
                m = {}
                obj.add_logprob_to_meta_info(m, state, 0, None, False, finished)
                require(
                    m["output_token_logprobs_length"] == len(values), "changed count"
                )
                if index and finished and values:
                    require(
                        math.isclose(m[sc.MEAN], math.fsum(values) / len(values)),
                        "incorrect mean",
                    )
                else:
                    require(sc.MEAN not in m, "leaked score")
                count += 1
    return count


def forward(snapshots):
    import torch

    torch.set_num_threads(1)
    objs = [
        isolated_method(
            snapshots[i][sc.MODEL_FILE], "Qwen3ForCausalLM", "forward", torch=torch
        )
        for i in (1, 2)
    ]
    count = 0
    for dtype in (torch.float32, torch.bfloat16):
        for rows in (1, 2, 8):
            for width in (1024, 151936):
                inputs = (
                    torch.linspace(-4, 1, width, dtype=dtype).expand(rows, -1).clone()
                )
                if width > max(sc.MARKERS):
                    inputs[0, sc.MARKERS[0]] = 7
                    if rows > 1:
                        inputs[1, sc.MARKERS[1]] = 8
                outputs = []
                for model in objs:
                    model.model = lambda *a, **kw: inputs
                    model.capture_aux_hidden_states = False
                    model.pp_group = NS(is_last_rank=True)
                    model.lm_head = None
                    model.logits_processor = lambda *a: NS(
                        next_token_logits=inputs.clone()
                    )
                    model.pooler = lambda hidden, batch: hidden
                    outputs.append(model.forward(None, None, None).next_token_logits)
                    require(
                        model.forward(None, None, None, get_embedding=True) is inputs,
                        "embedding branch changed",
                    )
                expected = inputs.clone()
                if width > max(sc.MARKERS):
                    expected[:, list(sc.MARKERS)] = torch.finfo(dtype).min
                    require(
                        not set(outputs[1].argmax(1).tolist()).intersection(sc.MARKERS),
                        "marker still emitted",
                    )
                require(
                    torch.equal(outputs[0], inputs)
                    and torch.equal(outputs[1], expected),
                    "unrelated score changed",
                )
                count += 1
    return count


def planning(pkg, snapshots):
    # Isolate the original planner from the optional top-level sglang dependency graph.
    for name, path in [("sglang", pkg), ("sglang.srt", pkg / "srt")]:
        module = ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module
    from sglang.srt.live_update import plan as planner
    from sglang.srt.live_update.cuda_jit_adapter import CudaJitKernelAdapter

    http = planner.StageRecord(
        role=planner.ProcessRole.HTTP,
        pid=31,
        coverage_complete=True,
        loaded_files=(sc.TOK,),
        functions={
            sc.TOK + "::TokenizerManager.add_logprob_to_meta_info": {
                planner.Stage.SERVE: ()
            }
        },
    )
    ranks = [
        planner.StageRecord(
            role=planner.ProcessRole.RANK,
            pid=40 + i,
            rank=i,
            coverage_complete=True,
            loaded_files=(sc.MODEL_FILE,),
            functions={
                sc.MODEL_FILE + "::Qwen3ForCausalLM.forward": {
                    planner.Stage.GRAPHS: (),
                    planner.Stage.FWD: (),
                }
            },
        )
        for i in range(2)
    ]
    levels = []
    for old, new in zip(snapshots, snapshots[1:]):
        for key, value in old.items():
            (pkg / key).write_text(value)
        result = planner.plan(
            [
                planner.FileChange(path=f, old=old[f], new=t)
                for f, t in sc.changes(old, new).items()
            ],
            [http, *ranks],
            source_tree=planner.SourceTree(str(pkg)),
            backend_certified=True,
            allow_live_runtime=True,
            text_only=True,
            kernels=(CudaJitKernelAdapter(),),
        )
        levels.append(result.level.value)
        require(result.live_eligible and not result.diagnostics, str(result))
    require(levels == ["Runtime"] + ["Model Forward"] * 3, levels)
    return levels


def run(source, model):
    result = dict(
        release=RELEASE, scope="isolated CPU functions and assumed stage records only"
    )
    with tempfile.TemporaryDirectory() as root:
        pkg = Path(root) / "python/sglang"
        with tarfile.open(release_archive(source), "r:gz") as t:
            members = [m for m in t if m.name.startswith("python/sglang/")]
            t.extractall(root, members=members, filter="data")
            result["package_objects"] = sum(m.isfile() or m.issym() for m in members)
            require(result["package_objects"] == 8431, "incomplete package")
        snapshots = sc.versions(pkg)
        result["revisions"] = [sc.fingerprint(files) for files in snapshots]
        result["ranking_examples"] = ranking(snapshots)
        result["forward_examples"] = forward(snapshots)
        result["conditional_plans_for_direct_diffs"] = planning(pkg, snapshots)
    if model:
        result["markers"] = sc.check_checkpoint(model)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--published", type=Path, required=True)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.published, args.model), indent=2))
