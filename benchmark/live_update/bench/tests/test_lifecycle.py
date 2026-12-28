"""End-to-end harness test with an isolated HTTP double. No service measurements."""

import gzip
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import score
from runner import scenario as sc


class Lifecycle(unittest.TestCase):
    def test_all_lanes_and_rollback(self):
        with (
            tempfile.TemporaryDirectory() as base,
            patch.dict(os.environ, MODEL="/tmp", LANE="cold", BENCH_RUN_ID="fixture"),
        ):
            from runner import run

            e = run.e
            root = Path(base)
            pkg = root / "python/sglang"
            result = root / "results/fixture"
            result.mkdir(parents=True)
            (result / "hardware.csv").write_text("uuid\n0\n1\n")
            (root / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "added_tokens_decoder": {
                            "151667": {"content": "<think>"},
                            "151668": {"content": "</think>"},
                        }
                    }
                )
            )
            revisions = []
            for i in [0, 1, 2, 3, 2]:
                revisions.append(
                    {
                        sc.TOK: "score" if i >= 1 else "original",
                        sc.MODEL_FILE: "masked" if i >= 2 else "raw",
                        sc.ARGMAX: "256" if i == 3 else "512",
                    }
                )
            spec = dict(
                base=score.BASE,
                release=score.RELEASE,
                archive=score.TARBALL,
                scenario=sc.config_hash(),
                steps=[
                    dict(tag=t, kind=k, revision=sc.fingerprint(files))
                    for (t, k, _), files in zip(sc.STEPS, revisions)
                ],
            )
            (result / "spec.json").write_text(json.dumps(spec))

            class Transport(e.Service):
                def __init__(self):
                    super().__init__()
                    self.s.close()
                    self.s = NS(post=self.http, close=lambda: None)
                    self.url = ""
                    self.num = 0
                    self.rank = 20
                    self.updates = 0
                    self.proc = None

                def boot(self):
                    self.num += 1
                    self.files = e.read(pkg, sc.TARGETS)
                    self.token = e.digest(self.files)

                def stop(self):
                    pass

                def flush(self):
                    self.count = 0

                def evidence(self, files):
                    return dict(
                        source=e.digest(self.files),
                        expected=e.digest(files),
                        bad_files=[],
                        digest=self.token,
                        http_pid=self.num,
                        procs={
                            "rank": [self.rank, self.rank + 1],
                            "weight_daemon": [89, 90]
                            if e.LANE in ("both", "warm")
                            else [],
                        },
                    )

                def http(self, path, json=None, timeout=None):
                    req = json
                    if path == "/start_profile":
                        self.trace = Path(req["output_dir"])
                    if path == "/stop_profile":
                        for rank in [0, 1]:
                            event = dict(
                                cat="kernel",
                                name="sglang::argmax_kernel<float>",
                                args={"block": [int(self.files[sc.ARGMAX]), 1, 1]},
                            )
                            (self.trace / f"TP-{rank}.trace.json.gz").write_bytes(
                                gzip.compress(
                                    __import__("json")
                                    .dumps({"traceEvents": [event] * 8})
                                    .encode()
                                )
                            )
                    data = {}
                    if path == "/live_update":
                        delta = req.get("files", {})
                        phase = req["phase"]
                        error = None
                        if phase == "rollback":
                            self.files = self.prev
                        elif phase == "prepare":
                            error = "fix_source"
                        elif not sc.changes(self.files, delta):
                            error = "no_changes"
                        else:
                            self.prev = self.files
                            self.files = self.files | delta
                            self.updates += 1
                        if phase == "restart":
                            self.rank += 2
                        data = dict(
                            success=not error,
                            tree_digest=e.digest(self.files),
                            error_code=error,
                            graph_action="restart"
                            if phase == "restart"
                            else "restore"
                            if phase == "rollback"
                            else "recapture",
                            level="Runtime" if sc.TOK in delta else "Model Forward",
                        )
                    return NS(ok=True, status_code=200, text="", json=lambda: data)

                def post(self, path, body=None, timeout=None):
                    if path == "/live_update":
                        return dict(
                            success=True,
                            tree_digest=self.token,
                            status={
                                "ready": True,
                                "rollback_depth": 1,
                                "updates": self.updates,
                            },
                        )
                    self.count += 1
                    masked = self.files[sc.MODEL_FILE] == "masked"
                    selected = -1.0 - math.log1p(-2 * math.exp(-4)) if masked else -1.0
                    ctrl = selected - 5
                    marker = -1e30 if masked else -4.0
                    meta = dict(
                        cached_tokens=15 if self.count == 2 else 0,
                        prompt_tokens=18,
                        output_token_logprobs=[[selected, 4, None]] * sc.N,
                        output_token_ids_logprobs=[
                            [
                                [marker, 151667, None],
                                [marker, 151668, None],
                                [ctrl, 198, None],
                            ]
                        ]
                        * sc.N,
                    )
                    if body["return_logprob"] and self.files[sc.TOK] == "score":
                        meta[sc.MEAN] = selected
                    return dict(meta_info=meta, output_ids=[4] * sc.N, text="answer")

            import contextlib
            import io

            with (
                patch.object(run, "__file__", str(result / "runner/run.py")),
                patch.object(sc, "versions", return_value=revisions),
                patch.multiple(e, PKG=pkg, MODEL=str(root), Service=Transport),
            ):
                for lane in score.LANES:
                    (result / lane).mkdir()
                    os.environ["ARTIFACTS"] = str(result / lane)
                    with (
                        patch.multiple(e, LANE=lane, LIVE=lane != "cold"),
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        e.install(revisions[0])
                        self.assertEqual(run.main(), 0)
                _, table = score.score_run(result)
                self.assertEqual(len(table), 20)
                self.assertTrue(
                    all(r["valid"] for r in table), [r for r in table if not r["valid"]]
                )
                self.assertTrue(all(r["complete"] for r in score.summarize(table)))
