"""Execute exactly one lane inside the disposable benchmark container."""

import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import engine as e
from runner import scenario as sc
from runner import witness as w


def query(s, text, scores):
    payload = dict(
        text=text,
        return_logprob=scores,
        sampling_params=dict(temperature=0, max_new_tokens=sc.N, ignore_eos=True),
    )
    if scores:
        payload.update(
            logprob_start_len=-1, token_ids_logprob=[*sc.MARKERS, sc.CONTROL]
        )
    return w.normalize(s.post("/generate", payload), scores)


def observe(s, tag):
    s.flush()
    batch = [query(s, p, True) for p in sc.PROMPTS]
    plain = query(s, sc.PLAIN, False)
    return batch, plain


def profile(s, tag):
    path = Path(os.environ["ARTIFACTS"]) / tag
    path.mkdir()
    req = dict(
        output_dir=str(path),
        activities=["CPU", "GPU"],
        with_stack=False,
        record_shapes=False,
        profile_id=tag,
        merge_profiles=False,
    )
    r = s.s.post(s.url + "/start_profile", json=req, timeout=45)
    e.need(r.ok, ("profile start", r.status_code, r.text[:120]))
    try:
        sample = query(s, sc.PLAIN, False)
    finally:
        r = s.s.post(s.url + "/stop_profile", timeout=90)
        e.need(r.ok, ("profile stop", r.status_code, r.text[:120]))
    return sample, w.traces(path)


def controls(s, current):
    previous = s.post("/live_update", {"phase": "status"})["status"]
    before = s.token
    t = e.CLOCK()
    unchanged = s.transact(
        "commit", {sc.ARGMAX: current[sc.ARGMAX]}, allow_fallback=False
    )
    invalid = s.transact(
        "prepare",
        {sc.MODEL_FILE: current[sc.MODEL_FILE] + "\nif (\n"},
        allow_fallback=False,
    )
    after = s.post("/live_update", {"phase": "status"})["status"]
    ok = (
        not unchanged["success"]
        and unchanged["error_code"] == "no_changes"
        and not invalid["success"]
        and s.status() == before
        and after.get("rollback_depth") == previous.get("rollback_depth") == 1
        and after.get("updates") == previous.get("updates")
    )
    e.emit(
        "controls",
        tag="S3",
        ok=ok,
        seconds=e.stamp(t),
        unchanged=unchanged,
        invalid=invalid,
        before=before,
        after=s.token,
        depth=after.get("rollback_depth"),
    )
    return ok


def transition(s, tag, files, patch, undo_ready):
    if tag == "S0":
        s.boot()
        return "initial", None
    if not e.LIVE:
        s.stop()
        e.install(files)
        s.boot()
        return "cold_restart", None
    if e.LANE == "warm":
        tx = s.transact("restart", patch)
    elif tag == "S4" and undo_ready:
        tx = s.transact("rollback")
    else:
        tx = s.transact("commit", patch, allow_fallback=True)
    if tx["success"]:
        return tx["phase"], tx
    if tx["error_code"] == "no_changes":
        return "no_changes", tx
    # A refusal is never a live success. Rebuild only this disposable service.
    s.stop()
    e.install(files)
    s.boot()
    return "fallback_cold", tx


def main():
    spec = json.loads((Path(__file__).resolve().parents[1] / "spec.json").read_text())
    snapshots = sc.versions(e.PKG)
    markers = sc.check_checkpoint(e.MODEL)
    e.need(e.TP == 2 and spec["scenario"] == sc.config_hash(), "workload mismatch")
    e.emit(
        "start",
        run=os.environ["BENCH_RUN_ID"],
        release=spec["release"],
        archive=spec["archive"],
        scenario=sc.config_hash(),
        markers=markers,
        args=e.flags(),
    )
    undo_ready = False
    failed = False
    with e.Service() as s:
        for n, (tag, kind, goal) in enumerate(sc.STEPS):
            files = snapshots[n]
            patch = sc.changes(snapshots[n - 1], files) if n else {}
            revision = sc.fingerprint(files)
            e.need(revision == spec["steps"][n]["revision"], "revision mismatch")
            e.emit("begin", tag=tag, kind=kind, revision=revision)
            t = e.CLOCK()
            try:
                action, tx = transition(s, tag, files, patch, undo_ready)
                apply_s = e.stamp(t)
                batch, plain = observe(s, tag)
                test_s = e.stamp(t)
                evidence = s.evidence(files)
                problems = []
                warnings = []
                try:
                    if w.check_batch(tag, batch, plain):
                        warnings.append("prefix reuse changed the completion")
                    e.need(
                        not evidence["bad_files"],
                        "installed files differ from selected checkout",
                    )
                    e.need(action != "no_changes", "no transition")
                except Exception as ex:
                    problems.append(str(ex))
                trace = []
                profile_output = None
                if tag in sc.PROFILED:
                    try:
                        profile_output, trace = profile(s, tag)
                        w.check_launch(trace, sc.PROFILED[tag])
                        e.need(
                            profile_output["ids"] == plain["ids"],
                            "profile replay changed output",
                        )
                    except Exception as ex:
                        problems.append("profile: " + str(ex)[:360])
                verified_s = e.stamp(t)
                e.emit(
                    "step",
                    tag=tag,
                    kind=kind,
                    revision=revision,
                    action=action,
                    tx=tx,
                    evidence=evidence,
                    batch=batch,
                    plain=plain,
                    profile=profile_output,
                    traces=trace,
                    problems=problems,
                    warnings=warnings,
                    apply_s=apply_s,
                    test_s=test_s,
                    verified_s=verified_s,
                )
                failed |= bool(problems)
                if tag == "S3" and e.LANE in ("live", "both") and action == "commit":
                    undo_ready = controls(s, files)
                    failed |= not undo_ready
            except Exception as ex:
                e.emit(
                    "failure",
                    tag=tag,
                    elapsed=e.stamp(t),
                    reason=str(ex)[:600],
                    traceback=traceback.format_exc()[-1200:],
                )
                raise
    e.emit("end", steps=len(snapshots), failed=failed)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
