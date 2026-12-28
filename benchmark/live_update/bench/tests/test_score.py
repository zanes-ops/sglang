"""Synthetic adverse events for the scorer, never benchmark measurements."""

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

import score
from runner import scenario as sc
from runner import witness


def response(i, cached=0):
    shift = -math.log1p(-2 * math.exp(-4)) if i >= 2 else 0.0
    score_value = -1.0 + shift
    marker = -1e30 if i >= 2 else -4.0
    return dict(
        ids=[4] * sc.N,
        text="answer",
        hits=cached,
        prompt=32,
        mean=score_value if i else None,
        present=i != 0,
        lp=[score_value] * sc.N,
        requested=[[marker, marker, -6.0 + shift] for _ in range(sc.N)],
    )


def fake_run(dest):
    spec = dict(
        base=score.BASE,
        release=score.RELEASE,
        archive=score.TARBALL,
        scenario=sc.config_hash(),
        steps=[
            dict(tag=t, kind=k, revision=str(i if i != 4 else 2))
            for i, (t, k, _) in enumerate(sc.STEPS)
        ],
    )
    (dest / "hardware.csv").write_text(
        "uuid,name,driver,memory\nu1,fixture,0,0\nu2,fixture,0,0\n"
    )
    (dest / "spec.json").write_text(json.dumps(spec))
    for lane in score.LANES:
        d = dest / lane
        d.mkdir()
        hot = lane in ("live", "both")
        daemon = lane in ("warm", "both")
        args = ["--tp-size", "2"]
        if lane != "cold":
            args += ["--enable-live-update"]
        args += (
            ["--weight-cache-mode", "daemon", "--weight-cache-transport", "vmm_fd"]
            if daemon
            else ["--weight-cache-mode", "off"]
        )
        records = [
            dict(
                event="start",
                run="unit",
                args=args,
                markers=["<think>", "</think>"],
                scenario=spec["scenario"],
                release=spec["release"],
                archive=spec["archive"],
            )
        ]
        for i, item in enumerate(spec["steps"]):
            tag = item["tag"]
            rev = item["revision"]
            records.append(dict(event="begin", **item))
            trace = []
            if tag in sc.PROFILED:
                (d / tag).mkdir()
                event = dict(
                    cat="kernel",
                    name="void sglang::argmax_kernel<float, int, false>()",
                    args={"block": [sc.PROFILED[tag], 1, 1]},
                )
                for rank in (0, 1):
                    (d / tag / f"unit-TP-{rank}.trace.json.gz").write_bytes(
                        gzip.compress(
                            json.dumps(dict(traceEvents=[event] * 8)).encode()
                        )
                    )
                trace = witness.traces(d / tag)
            roster = dict(rank=[11 + 2 * i, 12 + 2 * i] if not hot else [11, 12])
            if daemon:
                roster["weight_daemon"] = [101, 102]
            ev = dict(
                procs=roster,
                digest=rev,
                source=rev,
                expected=rev,
                bad_files=[],
                http_pid=100 + i if lane == "cold" else 100,
            )
            action = (
                "initial"
                if not i
                else "cold_restart"
                if lane == "cold"
                else "restart"
                if lane == "warm"
                else "rollback"
                if i == 4
                else "commit"
            )
            tx = (
                None
                if lane == "cold" or not i
                else dict(
                    success=True,
                    http=200,
                    base=str(i - 1),
                    tree_digest=rev,
                    phase=action,
                    graph_action="restart"
                    if not hot
                    else "restore"
                    if i == 4
                    else "recapture"
                    if i >= 2
                    else "none",
                    level="Runtime" if i == 1 else "Model Forward",
                )
            )
            plain = dict(
                ids=[4] * sc.N, text="plain", hits=0, prompt=9, present=False, mean=None
            )
            records.append(
                dict(
                    event="step",
                    action=action,
                    tx=tx,
                    evidence=ev,
                    problems=[],
                    traces=trace,
                    **item,
                    batch=[response(i), response(i, 31), response(i)],
                    plain=plain,
                    profile=plain if trace else None,
                    apply_s=0.5,
                    test_s=1.0,
                    verified_s=2.0,
                )
            )
            if tag == "S3" and hot:
                records.append(
                    dict(
                        event="controls",
                        tag=tag,
                        ok=True,
                        seconds=1.5,
                        depth=1,
                        before="3",
                        after="3",
                        unchanged=dict(success=False, error_code="no_changes"),
                        invalid=dict(success=False, error_code="fix_source"),
                    )
                )
        records.append(dict(event="end", steps=5, failed=False))
        (d / "events.jsonl").write_text(
            "".join(json.dumps(dict(r, lane=lane)) + "\n" for r in records)
        )


class ScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "results/unit"
        self.root.mkdir(parents=True)
        fake_run(self.root)

    def results(self, lane="live"):
        _, rows = score.score_run(self.root)
        return [r for r in rows if r["lane"] == lane], next(
            s for s in score.summarize(rows) if s["lane"] == lane
        )

    def change(self, lane, tag, fn, event="step"):
        f = self.root / lane / "events.jsonl"
        records = score.read_events(f.parent)
        fn(next(r for r in records if r.get("tag") == tag and r["event"] == event))
        f.write_text("".join(json.dumps(r) + "\n" for r in records))

    def test_split_startup_edits_rollback_controls_and_proof(self):
        r, s = self.results()
        self.assertTrue(s["complete"])
        self.assertEqual(s["live_hits"], 3)
        self.assertEqual(s["edits_test_s"], 3)
        self.assertEqual(s["rollback_test_s"], 1)
        self.assertEqual(s["steady_until_valid_test_s"], 4)
        self.assertEqual(s["steady_until_proof_s"], 9.5)
        self.assertEqual(s["overall_until_proof_s"], 11.5)
        self.assertEqual(self.results("warm")[1]["explicit_worker_restarts"], 4)
        self.assertEqual(self.results("warm")[1]["live_hits"], 0)
        self.assertEqual(self.results("both")[1]["live_hits"], 3)

    def test_cross_state_warning_requires_matching_reuse_in_all_lanes(self):
        import cache_audit

        def drift(row):
            row["batch"][1]["ids"][-1] = 55
            row["batch"][1]["text"] = "alternate"
            row["problems"] = ["prefix reuse changed the completion"]

        for lane in score.LANES:
            for tag, _, _ in sc.STEPS:
                self.change(lane, tag, drift)
            self.change(lane, None, lambda r: r.update(failed=True), event="end")
        rows, summary = self.results()
        self.assertTrue(summary["complete"])
        self.assertTrue(all(r["cross_state_changed"] for r in rows))
        self.assertEqual(rows[0]["first_difference"], sc.N)
        _, entries = score.score_run(self.root)
        contrast, paired = cache_audit.audit(self.root, score.LANES, entries, score.TOL)
        self.assertTrue(all(not r["same_tokens"] for r in contrast))
        self.assertEqual(len(paired), 69)
        self.assertTrue(all(r["matched"] for r in paired))
        self.change("live", "S3", lambda x: x["batch"][1].update(ids=[17] * sc.N))
        self.assertFalse(self.results()[0][3]["valid"])

    def test_extra_error_never_becomes_a_warning(self):
        def broken(row):
            row["batch"][1]["ids"][-1] = 4
            row["problems"] = ["prefix reuse changed the completion", "unexpected flag"]

        self.change("live", "S1", broken)
        self.assertFalse(self.results()[0][1]["valid"])

    def test_miss_is_not_a_hit(self):
        self.change("live", "S0", lambda x: x["batch"][1].update(hits=0))
        self.assertFalse(self.results()[0][0]["valid"])

    def test_cold_transcript_corrupted(self):
        self.change("cold", "S1", lambda x: x["batch"][0].update(ids=[9] * sc.N))
        r, summary = self.results()
        self.assertFalse(self.results("cold")[0][1]["valid"])
        self.assertFalse(r[1]["valid"])
        self.assertIn("oracle", r[1]["reason"])
        self.assertIsNone(summary["steady_speedup"])

    def test_cross_lane_missing_version(self):
        log = self.root / "warm/events.jsonl"
        seq = [r for r in score.read_events(log.parent) if not r.get("tag") == "S2"]
        log.write_text("".join(json.dumps(x) + "\n" for x in seq))
        rows, summary = self.results("warm")
        self.assertFalse(rows[2]["attempted"])
        self.assertFalse(rows[2]["valid"])
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["expected_edits"], 3)

    def test_cross_lane_bad_revision(self):
        self.change("live", "S2", lambda x: x.update(revision="unexpected"))
        rows, summary = self.results()
        self.assertFalse(rows[2]["valid"])
        self.assertFalse(summary["complete"])

    def test_mixed_kernel_launch_on_one_rank(self):
        folder = self.root / "live/S3"
        f = folder / "unit-TP-0.trace.json.gz"
        body = json.loads(gzip.decompress(f.read_bytes()))
        body["traceEvents"][-1]["args"]["block"] = [512, 1, 1]
        f.write_bytes(gzip.compress(json.dumps(body).encode()))
        self.change("live", "S3", lambda x: x.update(traces=witness.traces(folder)))
        rows, summary = self.results()
        self.assertFalse(rows[3]["live_hit"])
        self.assertFalse(summary["complete"])
        self.assertIn("wrong argmax launch", rows[3]["reason"])

    def test_changed_nonmarker_logprob(self):
        self.change(
            "both", "S1", lambda x: x["batch"][2]["requested"][3].__setitem__(2, -5.0)
        )
        rows, summary = self.results("both")
        self.assertFalse(rows[1]["valid"])
        self.assertFalse(summary["complete"])

    def test_end_missing_after_last_response(self):
        log = self.root / "live/events.jsonl"
        events = score.read_events(log.parent)
        log.write_text("".join(json.dumps(x) + "\n" for x in events[:-1]))
        rows, summary = self.results()
        self.assertTrue(all(r["valid"] for r in rows))
        self.assertFalse(summary["raw_complete"])
        self.assertFalse(summary["aligned_valid"])
        self.assertIsNone(summary["steady_speedup"])

    def test_unexplained_failure_at_end(self):
        self.change("both", None, lambda e: e.update(failed=True), event="end")
        _, summary = self.results("both")
        self.assertTrue(summary["raw_complete"])
        self.assertTrue(summary["raw_failed"])
        self.assertFalse(summary["aligned_valid"])
        self.assertIsNone(summary["proof_speedup"])

    def test_missing_begin_disqualifies_route(self):
        log = self.root / "warm/events.jsonl"
        events = score.read_events(log.parent)
        events = [x for x in events if not (x["event"] == "begin" and x["tag"] == "S4")]
        log.write_text("".join(json.dumps(x) + "\n" for x in events))
        _, summary = self.results("warm")
        self.assertFalse(summary["raw_complete"])
        self.assertFalse(summary["aligned_valid"])
        self.assertIsNone(summary["overall_speedup"])

    def test_slurm_output_can_recover_cost_but_not_success(self):
        log = self.root / "live/events.jsonl"
        events = score.read_events(log.parent)
        i = next(
            i
            for i, r in enumerate(events)
            if r.get("event") == "step" and r["tag"] == "S2"
        )
        log.write_text("".join(json.dumps(x) + "\n" for x in events[:i]))
        external = self.root.parent.parent / "slurm-unit.out"
        err = dict(
            lane="live", event="failure", tag="S2", reason="disk quota", elapsed=50.5
        )
        external.write_text(
            "BENCH " + json.dumps(events[i]) + "\nBENCH " + json.dumps(err) + "\n"
        )
        rows, summary = self.results()
        self.assertEqual(rows[2]["observed_failure_s"], 50.5)
        self.assertEqual(rows[2]["failure_source"], "Slurm stdout")
        self.assertFalse(rows[2]["valid"])
        self.assertFalse(summary["aligned_valid"])

    def test_criticized_terminal_not_silent(self):
        self.change("both", "S3", lambda x: x.update(ok=False), event="controls")
        self.change("both", None, lambda x: x.update(failed=True), event="end")
        _, summary = self.results("both")
        self.assertFalse(summary["aligned_valid"])
        self.assertIn("invalid refusal", summary["terminal_issue"])
        self.assertIsNone(summary["overall_speedup"])

    def test_wrong_rejection_reason(self):
        self.change(
            "both",
            "S3",
            lambda x: x["invalid"].update(error_code="busy"),
            event="controls",
        )
        _, summary = self.results("both")
        self.assertFalse(summary["controls_ok"])
        self.assertFalse(summary["aligned_valid"])

    def test_duplicate_begin(self):
        log = self.root / "live/events.jsonl"
        events = score.read_events(log.parent)
        events.insert(1, events[1])
        log.write_text("".join(json.dumps(x) + "\n" for x in events))
        _, summary = self.results()
        self.assertFalse(summary["raw_complete"])
        self.assertFalse(summary["aligned_valid"])

    def test_finalize_kernel_is_not_selection(self):
        folder = self.root / "live/S3"
        f = folder / "unit-TP-0.trace.json.gz"
        data = json.loads(gzip.decompress(f.read_bytes()))
        for event in data["traceEvents"]:
            event["name"] = "void sglang::argmax_finalize_kernel<float, true>()"
        f.write_bytes(gzip.compress(json.dumps(data).encode()))
        with self.assertRaises(ValueError):
            witness.check_launch(witness.traces(folder), 256)

    def test_missing_raw_trace(self):
        (self.root / "live/S3/unit-TP-0.trace.json.gz").unlink()
        r, s = self.results()
        self.assertFalse(r[3]["valid"])
        self.assertIsNone(s["overall_speedup"])
        self.assertIsNone(r[-1]["verified_cumulative_s"])

    def test_wrong_kernel_shape_with_correct_tokens(self):
        r = witness.traces(self.root / "live/S3")
        with self.assertRaises(ValueError):
            witness.check_launch(r, 512)
        r[0].update(count=0, blocks=[])
        with self.assertRaises(ValueError):
            witness.check_launch(r, 256)

    def test_wrong_source(self):
        self.change("live", "S1", lambda x: x["evidence"].update(source="stale"))
        self.assertFalse(self.results()[0][1]["valid"])

    def test_cache_mismatch(self):
        self.change("live", "S1", lambda x: x["batch"][1].update(hits=4))
        self.assertFalse(self.results()[0][1]["valid"])

    def test_nonfinite_null_and_wrong_marker_scores(self):
        for wrong in [None, float("nan"), float("-inf"), -1.1]:
            self.change(
                "live",
                "S2",
                lambda x: x["batch"][0]["requested"][0].__setitem__(0, wrong),
            )
            self.assertFalse(self.results()[0][2]["valid"])

    def test_mask_normalization(self):
        a = {"batch": [response(1)] * 3}
        b = {"batch": [response(2)] * 3}
        self.assertLess(score.check_normalization(a, b), 1e-7)
        b["batch"][0]["requested"][0][2] += 0.01
        with self.assertRaises(ValueError):
            score.check_normalization(a, b)

    def test_no_changes_and_rollback_depth(self):
        self.change("live", "S2", lambda x: x["tx"].update(error_code="no_changes"))
        self.change("live", "S3", lambda x: x.update(depth=0), "controls")
        r, s = self.results()
        self.assertFalse(r[2]["valid"])
        self.assertFalse(s["rollback_ok"])
        self.assertFalse(s["complete"])

    def test_implicit_worker_fallback(self):
        self.change(
            "live",
            "S2",
            lambda x: (
                x["evidence"]["procs"].update(rank=[51, 52]),
                x["tx"].update(graph_action="restart"),
            ),
        )
        r, s = self.results()
        self.assertTrue(r[2]["valid"])
        self.assertFalse(r[2]["live_hit"])
        self.assertEqual(r[2]["route"], "fallback_worker")

    def test_explicit_fallback_is_charged(self):
        self.change(
            "live",
            "S2",
            lambda x: (
                x.update(action="fallback_cold", apply_s=33, test_s=34, verified_s=35),
                x["evidence"].update(http_pid=300),
                x["tx"].update(success=False, error_code="full_restart"),
            ),
        )
        r, s = self.results()
        self.assertTrue(r[2]["valid"])
        self.assertFalse(r[2]["live_hit"])
        self.assertEqual(s["cold_fallbacks"], 1)
        self.assertEqual(s["steady_observed_test_s"], 37.0)

    def test_cold_does_not_reuse_process(self):
        self.change("cold", "S1", lambda x: x["evidence"].update(http_pid=100))
        self.assertFalse(self.results()[0][1]["valid"])

    def test_no_credit_after_incomplete_attempt(self):
        f = self.root / "live/events.jsonl"
        all_rows = score.read_events(f.parent)
        rows = all_rows[
            : next(
                i
                for i, r in enumerate(all_rows)
                if r.get("tag") == "S2" and r["event"] == "step"
            )
        ]
        rows.append(
            dict(
                event="failure", lane="live", tag="S2", elapsed=66.0, reason="deadline"
            )
        )
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        r, s = self.results()
        self.assertEqual(s["measured"], 3)
        self.assertEqual(s["expected_edits"], 3)
        self.assertEqual(s["observed_partial_s"], 70)
        self.assertEqual(s["valid_edits"], 1)
        self.assertFalse(r[3]["attempted"])
        self.assertIsNone(s["steady_speedup"])


if __name__ == "__main__":
    unittest.main()
