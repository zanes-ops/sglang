"""Fail-closed, offline scoring for the four-lane Qwen3 development pilot."""

import argparse
import csv
import json
import math
from pathlib import Path

import cache_audit
import evidence
from runner import scenario as sc
from runner import witness
from stage import BASE, RELEASE, TARBALL

LANES = ("cold", "warm", "live", "both")
NAMES = {
    "cold": "逐版冷启",
    "warm": "权重缓存暖重启",
    "live": "Live Update",
    "both": "Live Update 与权重缓存",
}
TOL = 1e-6
MASK_TOL = 2e-5
require = witness.require


def read_events(folder):
    f = folder / "events.jsonl"
    if not f.is_file():
        return []
    records = []
    for index, line in enumerate(f.read_text().splitlines()):
        try:
            records.append(json.loads(line))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{f}:{index + 1}") from exc
    return records


def external_failures(root):
    """Retain failed writes from Slurm stdout. Never infer a success from this log."""
    path = root.parent.parent / f"slurm-{root.name}.out"
    failures = {}
    if not path.exists():
        return failures
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("BENCH ") or '"failure"' not in line:
            continue
        try:
            row = json.loads(line[6:])
        except ValueError:
            continue
        if row.get("event") == "failure" and row.get("lane") in LANES:
            failures[row["lane"], row["tag"]] = row
    return failures


def verify_artifacts(root, spec):
    require(
        spec["base"] == BASE
        and spec["release"] == RELEASE
        and spec["archive"] == TARBALL,
        "unexpected source",
    )
    require(spec["scenario"] == sc.config_hash(), "workload drift")
    require(
        [(s["tag"], s["kind"]) for s in spec["steps"]] == [s[:2] for s in sc.STEPS],
        "wrong task list",
    )
    require(
        spec["steps"][2]["revision"] == spec["steps"][4]["revision"],
        "wrong rollback target",
    )
    require(len({s["revision"] for s in spec["steps"]}) == 4, "duplicate revisions")
    stage = root.parent.parent
    if (stage / "SHA256SUMS").is_file():
        require(
            (root / "spec.json").read_bytes() == (stage / "spec.json").read_bytes(),
            "copied spec differs",
        )
        for line in (stage / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            path = (stage / name).resolve()
            require(path.is_relative_to(stage.resolve()), "unsafe manifest path")
            require(
                sc.hash_bytes(path.read_bytes()) == sha, f"changed stage file {name}"
            )
        require(
            sc.hash_bytes((stage / "SHA256SUMS").read_bytes())
            in (root / "inputs.sha256").read_text(),
            "manifest differs from job",
        )
    hardware = (root / "hardware.csv").read_text().splitlines()
    require(
        len(hardware) == 3 and len({row.split(",")[0] for row in hardware[1:]}) == 2,
        "expected two devices",
    )


def compare(a, b, scores=True):
    """Return worst absolute logprob difference with exact token, text and cache alignment."""
    for key in ("ids", "text", "hits", "prompt", "present"):
        require(a[key] == b[key], f"{key} differs from cold reference")
    if not scores:
        return 0.0

    def values(row):
        return (
            row["lp"]
            + [v for rr in row["requested"] for v in rr]
            + ([row["mean"]] if row["present"] else [])
        )

    x, y = values(a), values(b)
    require(len(x) == len(y), "number of scores differs")
    require(all(math.isfinite(v) for v in x + y), "non-finite or absent score")
    error = max(abs(i - j) for i, j in zip(x, y))
    require(error <= TOL, f"max |Δ logprob|={error:.6g}")
    return error


def parity(row, ref, *, same_revision=True):
    if same_revision:
        require(row["revision"] == ref["revision"], "source differs")
    require(len(row["batch"]) == len(ref["batch"]) == len(sc.PROMPTS), "request count")
    compare(row["plain"], ref["plain"], False)
    if row["tag"] in sc.PROFILED:
        compare(row["profile"], ref["profile"], False)
    return max(compare(i, j) for i, j in zip(row["batch"], ref["batch"]))


def check_normalization(before, after):
    """Renormalization after excluding two tokens, up to the first divergent generation."""
    checks = []
    for a, b in zip(before["batch"], after["batch"]):
        require(
            (a["hits"], a["prompt"]) == (b["hits"], b["prompt"]),
            "different prefix state",
        )
        for i, (prev, cur) in enumerate(zip(a["requested"], b["requested"])):
            left, right, control = prev
            retained = 1 - math.exp(left) - math.exp(right)
            require(0 < retained <= 1, "bad retained probability mass")
            correction = -math.log(retained)
            checks.append(abs(cur[2] - control - correction))
            if a["ids"][i] != b["ids"][i]:
                require(a["ids"][i] in sc.MARKERS, "unexpected first diverging token")
                break
            checks.append(abs(b["lp"][i] - a["lp"][i] - correction))
    require(
        len(checks) >= len(sc.PROMPTS) and max(checks) <= MASK_TOL,
        f"incorrect normalization: {max(checks, default=None)}",
    )
    return max(checks)


def observed_action(lane, row, prev):
    tag = row["tag"]
    ev = row["evidence"]
    require(
        isinstance(ev["http_pid"], int) and ev["http_pid"] > 0,
        "missing service identity",
    )
    if lane != "cold":
        require(len(set(ev["procs"].get("rank", []))) == 2, "missing rank identity")
        require(
            len(set(ev["procs"].get("weight_daemon", [])))
            == (2 if lane in ("warm", "both") else 0),
            "daemon roster",
        )
        require(bool(ev["digest"]), "missing active digest")
    if tag == "S0":
        require(row["action"] == "initial", "missing initial start")
        return "startup"
    previous = prev["evidence"]
    replaced = previous["http_pid"] != ev["http_pid"]
    if lane == "cold":
        require(
            replaced and row["action"] == "cold_restart", "oracle server was reused"
        )
        return "cold_restart"
    tx = row["tx"] or {}
    if row["action"] == "no_changes" or tx.get("error_code") == "no_changes":
        raise ValueError("no_changes")
    if replaced:
        require(
            row["action"] == "fallback_cold" and tx.get("success") is False,
            "unexplained service restart",
        )
        return "fallback_cold"
    require(
        tx.get("success") is True and tx.get("http") == 200, "unsuccessful transaction"
    )
    require(
        tx.get("base") == previous["digest"] and tx.get("tree_digest") == ev["digest"],
        "digest chain",
    )
    require(tx["base"] != tx["tree_digest"], "no revision change")
    rank_before = set(previous["procs"]["rank"])
    rank_after = set(ev["procs"]["rank"])
    daemon_changed = previous["procs"].get("weight_daemon") != ev["procs"].get(
        "weight_daemon"
    )
    if rank_before != rank_after:
        require(not rank_before.intersection(rank_after), "partial worker replacement")
        require(tx.get("graph_action") == "restart", "unexpected worker change")
        if daemon_changed:
            return "worker_and_weight_restart"
        return "warm_restart" if lane == "warm" else "fallback_worker"
    require(
        not daemon_changed and lane in ("live", "both"),
        "unexpected reuse or daemon change",
    )
    require(tx["graph_action"] != "restart", "reported restart without replacement")
    if tag == "S4":
        return "rollback" if tx["phase"] == "rollback" else "reapply"
    require(tx["phase"] == "commit", "not a commit")
    return "in_process"


def validate_step(folder, row, revision):
    tag = row["tag"]
    require(
        row["revision"] == revision["revision"] and row["kind"] == revision["kind"],
        "wrong input revision",
    )
    ev = row["evidence"]
    require(
        ev["source"] == ev["expected"] == row["revision"] and not ev["bad_files"],
        "source not installed",
    )
    require(
        0 <= row["apply_s"] <= row["test_s"] <= row["verified_s"]
        and math.isfinite(row["verified_s"]),
        "invalid timing",
    )
    cross_state_mismatch = witness.check_batch(tag, row["batch"], row["plain"])
    if tag in sc.PROFILED:
        traces = witness.traces(folder / tag)
        require(traces == row["traces"], "raw trace and report disagree")
        witness.check_launch(traces, sc.PROFILED[tag])
        require(
            row["profile"]["ids"] == row["plain"]["ids"], "profiled request mismatch"
        )
    # Earlier collectors recorded cross-state drift as an error. Reclassify only
    # that precise event when both actual samples independently confirm it.
    if row["problems"]:
        require(
            cross_state_mismatch
            and row["problems"] == ["prefix reuse changed the completion"],
            " / ".join(row["problems"]),
        )


def controls_ok(control):
    if not control:
        return False
    u = control.get("unchanged") or {}
    v = control.get("invalid") or {}
    return bool(
        control.get("ok") is True
        and control.get("depth") == 1
        and control.get("before")
        and control.get("before") == control.get("after")
        and u.get("success") is False
        and u.get("error_code") == "no_changes"
        and v.get("success") is False
        and v.get("error_code") == "fix_source"
    )


PREFIX_WARNING = "prefix reuse changed the completion"


def lifecycle(events, lane, steps):
    """Preserve collector errors. Only observed cross-cache drift can explain a failed end."""
    expected = [tag for tag, _, _ in sc.STEPS]
    order = [(kind, tag) for tag in expected for kind in ("begin", "step")]
    stream = [
        (r["event"], r.get("tag")) for r in events if r["event"] in ("begin", "step")
    ]
    end = [r for r in events if r["event"] == "end"]
    errors = []
    if stream != order:
        errors.append("missing, repeated or unordered begin/step")
    for r in events:
        if r["event"] == "begin" and r.get("tag") in steps:
            result = steps[r["tag"]]
            if any(r.get(k) != result.get(k) for k in ("kind", "revision")):
                errors.append("begin metadata differs from step")
        if r["event"] == "failure":
            errors.append("failure event")
    if (
        not events
        or events[0]["event"] != "start"
        or sum(e["event"] == "start" for e in events) != 1
    ):
        errors.append("missing or duplicate start")
    if (
        len(end) != 1
        or events[-1]["event"] != "end"
        or end[0].get("steps") != len(expected)
        or type(end[0].get("failed")) is not bool
    ):
        errors.append("missing, malformed or misplaced end")
    terminal = end[0].get("failed") if len(end) == 1 else None
    raw_complete = not errors
    controls = [r for r in events if r["event"] == "controls"]
    s3 = steps.get("S3", {})
    want_control = lane in ("live", "both") and s3.get("action") == "commit"
    if len(controls) != int(want_control):
        errors.append("missing or surplus refusal checks")
    elif want_control:
        ctrl = controls[0]
        completed = [
            r.get("tag")
            for r in events[: events.index(ctrl)]
            if r["event"] in ("begin", "step")
        ]
        if (
            completed != [t for _, t in order[:8]]
            or ctrl.get("tag") != "S3"
            or not controls_ok(ctrl)
            or ctrl.get("before") != s3.get("evidence", {}).get("digest")
        ):
            errors.append("invalid refusal checks")
    verified_warnings = 0
    warning_events = 0
    for r in steps.values():
        samples = r.get("batch", [])
        drift = (
            len(samples) >= 2
            and samples[0].get("ids") != samples[1].get("ids")
            and samples[0].get("hits") == 0
            and (samples[1].get("hits") or 0) > 0
        )
        if r.get("problems"):
            if r["problems"] == [PREFIX_WARNING] and drift:
                verified_warnings += 1
            else:
                errors.append("other collector error")
        if r.get("warnings"):
            if not drift or r["warnings"] != [PREFIX_WARNING]:
                errors.append("unknown or unconfirmed warning")
            else:
                warning_events += 1
    if terminal is True and not verified_warnings:
        errors.append("unexplained failed end")
    if terminal is False and any(r.get("problems") for r in steps.values()):
        errors.append("end contradicts collector problems")
    return dict(
        raw_complete=raw_complete,
        raw_failed=terminal,
        raw_pass=raw_complete and terminal is False and not errors,
        raw_warning_steps=verified_warnings + warning_events,
        reclassified_steps=verified_warnings,
        terminal_issue=" / ".join(dict.fromkeys(errors)),
    )


def row_template(lane, tag, kind):
    return dict(
        lane=lane,
        tag=tag,
        kind=kind,
        attempted=False,
        valid=False,
        live_hit=False,
        route="missing",
        level="",
        graph="",
        error_code="",
        reason="",
        source="",
        apply_s=None,
        test_s=None,
        verified_s=None,
        overhead_s=None,
        control_s=0,
        observed_failure_s=None,
        failure_source="",
        steady_cumulative_s=None,
        verified_cumulative_s=None,
        max_logprob_error=None,
        normalization_error=None,
        prefix_hits=None,
        http_pid=None,
        rank_pids="",
        daemon_pids="",
        kernel_blocks="",
        kernel_calls="",
        controls_preserved=None,
        raw_problems=None,
        raw_warnings=None,
        cross_state_changed=None,
        first_difference=None,
    )


def score_run(root):
    root = Path(root)
    spec = json.loads((root / "spec.json").read_bytes())
    verify_artifacts(root, spec)
    table = []
    external = external_failures(root)
    reference = {}
    config = None
    for lane in LANES:
        folder = root / lane
        events = read_events(folder)
        for (failed_lane, tag), failed in external.items():
            if failed_lane == lane and not any(
                e.get("event") == "failure" and e.get("tag") == tag for e in events
            ):
                events.append({**failed, "failure_source": "Slurm stdout"})
        steps = {r["tag"]: r for r in events if r.get("event") == "step"}
        failures = {r["tag"]: r for r in events if r.get("event") == "failure"}
        begun = [r["tag"] for r in events if r.get("event") == "begin"]
        starts = [r for r in events if r.get("event") == "start"]
        ctrl = next((r for r in events if r.get("event") == "controls"), None)
        lane_status = lifecycle(events, lane, steps)
        issues = []
        if events:
            try:
                require(
                    len(starts) == 1 and all(r["lane"] == lane for r in events),
                    "inconsistent lane",
                )
                start = starts[0]
                require(
                    (start["scenario"], start["release"], start["archive"])
                    == (spec["scenario"], RELEASE, TARBALL),
                    "not pinned",
                )
                require(
                    start["markers"] == ["<think>", "</think>"], "unexpected tokenizer"
                )
                args = start["args"]
                need_live = lane != "cold"
                require(
                    ("--enable-live-update" in args) == need_live,
                    "wrong Live Update setting",
                )
                expected = (
                    [
                        "--weight-cache-mode",
                        "daemon",
                        "--weight-cache-transport",
                        "vmm_fd",
                    ]
                    if lane in ("warm", "both")
                    else ["--weight-cache-mode", "off"]
                )
                suffix = (["--enable-live-update"] if need_live else []) + expected
                require(args[-len(suffix) :] == suffix, "wrong weight cache mode")
                common = args[: -len(suffix)]
                require(common[common.index("--tp-size") + 1] == "2", "not TP2")
                if lane == "cold":
                    config = (start["run"], common)
                require(
                    config == (start["run"], common), "different reference job or flags"
                )
                ordered = [x[0] for x in sc.STEPS]
                require(
                    begun == ordered[: len(begun)]
                    and list(steps) == ordered[: len(steps)],
                    "nonsequential revisions",
                )
                require(
                    len(steps) == sum(r["event"] == "step" for r in events),
                    "duplicate results",
                )
            except (ValueError, KeyError, TypeError, IndexError) as ex:
                issues.append(str(ex))
        cumulative = checked = 0.0
        chain = True
        for n, meta in enumerate(spec["steps"]):
            tag = meta["tag"]
            data = row_template(lane, tag, meta["kind"])
            table.append(data)
            data.update(attempted=tag in begun, **lane_status)
            row = steps.get(tag)
            if row is None:
                failed = failures.get(tag, {})
                data.update(
                    reason=failed.get("reason", "not run or incomplete"),
                    observed_failure_s=failed.get("elapsed"),
                    failure_source=failed.get(
                        "failure_source", "events.jsonl" if failed else ""
                    ),
                )
                chain = False
                continue
            tx = row.get("tx") or {}
            ev = row["evidence"]
            ids = ev["procs"]
            data.update(
                route="unverified",
                level=tx.get("level"),
                graph=tx.get("graph_action"),
                error_code=tx.get("error_code"),
                apply_s=row["apply_s"],
                test_s=row["test_s"],
                verified_s=row["verified_s"],
                overhead_s=round(row["verified_s"] - row["test_s"], 5),
                source=row["revision"],
                prefix_hits=[r["hits"] for r in row["batch"]],
                http_pid=ev["http_pid"],
                rank_pids=ids.get("rank", []),
                daemon_pids=ids.get("weight_daemon", []),
                kernel_blocks=[r["blocks"][:1] for r in row["traces"]],
                kernel_calls=[r["count"] for r in row["traces"]],
            )
            data["raw_problems"] = row["problems"]
            data["raw_warnings"] = row.get("warnings", [])
            if len(row["batch"]) >= 2:
                first, repeat = row["batch"][:2]
                data["cross_state_changed"] = first["ids"] != repeat["ids"]
                data["first_difference"] = next(
                    (
                        j + 1
                        for j, (x, y) in enumerate(zip(first["ids"], repeat["ids"]))
                        if x != y
                    ),
                    None,
                )
            if tag == "S3" and lane in ("live", "both"):
                data.update(
                    control_s=ctrl["seconds"] if ctrl else 0,
                    controls_preserved=controls_ok(ctrl),
                )
            try:
                require(not issues, " / ".join(issues))
                prev = steps[sc.STEPS[n - 1][0]] if n else None
                data["route"] = observed_action(lane, row, prev)
                validate_step(folder, row, meta)
                if tag == "S1":
                    for a, b in zip(steps["S0"]["batch"], row["batch"]):
                        require(
                            a["ids"] == b["ids"]
                            and a["hits"] == b["hits"]
                            and a["text"] == b["text"],
                            "ranking changed generation",
                        )
                        require(
                            max(abs(x - y) for x, y in zip(a["lp"], b["lp"])) <= TOL,
                            "ranking changed logprobs",
                        )
                if tag == "S2":
                    data["normalization_error"] = check_normalization(prev, row)
                if tag in ("S3", "S4"):
                    parity(row, steps["S2"], same_revision=False)
                if tag == "S4" and data["route"] == "rollback":
                    require(
                        controls_ok(ctrl)
                        and ev["digest"] == steps["S2"]["evidence"]["digest"],
                        "undo slot changed or wrong target",
                    )
                if lane == "cold":
                    reference[tag] = row
                else:
                    require(tag in reference, "missing independently verified oracle")
                    data["max_logprob_error"] = parity(row, reference[tag])
                data["valid"] = True
                data["live_hit"] = data["route"] == "in_process" and (
                    tag == "S1"
                    and tx.get("level") == "Runtime"
                    or tag in ("S2", "S3")
                    and tx.get("level") == "Model Forward"
                    and tx.get("graph_action") == "recapture"
                )
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                OverflowError,
                OSError,
                EOFError,
            ) as ex:
                data["reason"] = str(ex)[:300]
                chain = False
            if n:
                cumulative += row["test_s"]
                checked += row["verified_s"]
            if chain:
                data.update(
                    steady_cumulative_s=round(cumulative, 5),
                    verified_cumulative_s=round(checked, 5),
                )
    return spec, table


def summarize(table):
    summary = []
    for lane in LANES:
        rows = [r for r in table if r["lane"] == lane]
        initial, *rest = rows
        edits = rest[:3]
        rollback = rest[-1]
        controls = edits[-1]
        verified = all(r["valid"] for r in rows)
        undo_ok = (
            rollback["valid"] and rollback["route"] == "rollback"
            if lane in ("live", "both")
            else None
        )
        complete = (
            verified
            and undo_ok is not False
            and initial["raw_complete"]
            and not initial["terminal_issue"]
        )

        def duration(seq, key):
            return (
                round(sum(r[key] for r in seq), 5)
                if all(r[key] is not None for r in seq)
                else None
            )

        raw = duration(rest, "test_s")
        all_checks = duration(rest, "verified_s")
        until = round(all_checks + controls["control_s"], 5) if complete else None
        item = dict(
            lane=lane,
            measured=sum(r["attempted"] for r in rows),
            expected_edits=len(edits),
            valid_edits=sum(r["valid"] for r in edits),
            live_hits=sum(r["live_hit"] for r in edits),
            cold_fallbacks=sum(r["route"] == "fallback_cold" for r in rest),
            worker_fallbacks=sum(r["route"] == "fallback_worker" for r in rest),
            explicit_worker_restarts=sum(r["route"] == "warm_restart" for r in rest),
            daemon_restarts=sum(
                r["route"] == "worker_and_weight_restart" for r in rest
            ),
            controls_ok=controls["controls_preserved"],
            rollback_ok=undo_ok,
            raw_complete=initial["raw_complete"],
            raw_failed=initial["raw_failed"],
            raw_pass=initial["raw_pass"],
            raw_warning_steps=initial["raw_warning_steps"],
            reclassified_steps=initial["reclassified_steps"],
            terminal_issue=initial["terminal_issue"],
            aligned_valid=complete,
            complete=complete,
            startup_ready_s=initial["apply_s"],
            startup_test_s=initial["test_s"],
            startup_verified_s=initial["verified_s"],
            edits_test_s=duration(edits, "test_s"),
            edits_verified_s=duration(edits, "verified_s"),
            rollback_test_s=rollback["test_s"],
            controls_s=controls["control_s"],
            steady_observed_test_s=raw,
            steady_until_valid_test_s=raw if complete else None,
            startup_verification_s=initial["overhead_s"],
            steady_verification_s=duration(rest, "overhead_s"),
            all_verification_s=duration(rows, "overhead_s"),
            steady_until_proof_s=until,
            overall_until_proof_s=round(initial["verified_s"] + until, 5)
            if complete
            else None,
            observed_partial_s=round(
                sum(
                    (r["verified_s"] or r["observed_failure_s"] or 0) + r["control_s"]
                    for r in rows
                ),
                5,
            ),
        )
        summary.append(item)
    ref = summary[0]
    for item in summary:
        for key, label in (
            ("steady_until_valid_test_s", "steady"),
            ("steady_until_proof_s", "proof"),
            ("overall_until_proof_s", "overall"),
        ):
            elapsed = item[key]
            item[label + "_saved_s"] = (
                round(ref[key] - elapsed, 5) if elapsed and ref[key] else None
            )
            item[label + "_speedup"] = (
                round(ref[key] / elapsed, 5) if elapsed and ref[key] else None
            )
    return summary


def csv_write(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def metadata(root):
    starts = []
    for lane in LANES:
        starts.extend(e for e in read_events(root / lane) if e.get("event") == "start")
    order = [e["lane"] for e in sorted(starts, key=lambda r: r["ts"])]
    return dict(
        job=starts[0]["run"] if starts else root.name,
        order=order,
        devices=(root / "hardware.csv").read_text().splitlines()[1:],
        inputs=(root / "inputs.sha256").read_text().splitlines(),
        dependencies_sha256=sc.hash_bytes((root / "dependencies.txt").read_bytes()),
    )


def report(spec, table, summary, run):
    out = [
        "# 本轮试点 · Qwen3 双卡连续开发",
        "",
        f"作业 {run['job']}。本轮实际执行顺序为 {' → '.join(NAMES[lane] for lane in run['order'])}。结果只覆盖以下试点，历史 36 条轨迹另列。",
        "",
        f"发布版 `{spec['release'][:12]}`。四条路线使用相同的本地 Qwen3-0.6B 模型和两张卡。每条路线从独立的空应用编译缓存起步，路线内连续运行。",
        "",
        "每次操作从提交或停止旧服务开始计时，直到三次打分请求和一次普通生成完成。三个改动与一次撤销合计为开发等待。全程额外验证包括各版本读取已安装源码、核对进程、抓取内核记录和验证请求的开销，含首次启动后的核验。拒绝检查单列。计时单位为秒。",
        "",
        "| 路线 | 首启至首测 | 三次改动 | 撤销 | 开发等待 | 全程额外验证 | 拒绝检查 | 含首启和验证的总等待 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        out.append(
            "| "
            + NAMES[s["lane"]]
            + " | "
            + " | ".join(
                fmt(s[k])
                for k in (
                    "startup_test_s",
                    "edits_test_s",
                    "rollback_test_s",
                    "steady_until_valid_test_s",
                    "all_verification_s",
                    "controls_s",
                    "overall_until_proof_s",
                )
            )
            + " |"
        )
    out += [
        "",
        "## 本轮试点的运行终态",
        "",
        "原始完成表示事件从 start 到 end 完整、有序，每个 begin 都有唯一对应的 step。原始失败保留运行器的 failed 标志。仅当两次实际请求的缓存状态不同且输出确有分歧时，跨状态告警可以解释该标志。缺少终态、控制失败或其他异常均不得计算整条路线的加速。",
        "",
        "| 路线 | 原始完成 | 原始失败 | 原始通过 | 已证实跨状态告警 | 同状态验收通过 | 终态异常 |",
        "|---|---|---|---|---:|---|---|",
    ]
    for s in summary:
        show = lambda v: "—" if v is None else "是" if v else "否"
        out.append(
            f"| {NAMES[s['lane']]} | {show(s['raw_complete'])} | {show(s['raw_failed'])} | {show(s['raw_pass'])} | {s['raw_warning_steps']} | {show(s['aligned_valid'])} | {s['terminal_issue'] or '—'} |"
        )
    out += [
        "",
        "## 有效测试与节省时间",
        "",
        "| 路线 | 三步有效 | 原进程命中 | 降级整服重启 | 降级重建工作进程 | 开发节省秒数 | 含首启和验证节省秒数 | 开发加速比 | 全程加速比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        hits = s["live_hits"] if s["lane"] in ("live", "both") else "—"
        out.append(
            f"| {NAMES[s['lane']]} | {s['valid_edits']}/3 | {hits} | {s['cold_fallbacks']} | {s['worker_fallbacks']} | {fmt(s['steady_saved_s'])} | {fmt(s['overall_saved_s'])} | {fmt(s['steady_speedup'])} | {fmt(s['overall_speedup'])} |"
        )
    out += [
        "",
        "加速比用同作业逐版冷启时间除以对应路线的时间。开发口径包括三次改动和一次撤销，全程口径还包括首启、额外核验和拒绝检查。",
        "",
        "冷启每一步都用独立进程，关闭两项功能，提供该版请求的对照结果。冷启自身只作参考。统计逐位 token、文本、缓存状态、生成分数与指定 token 分数，绝对误差阈值 1e-6。首启与修改都使用同一模型和批次参数。",
        "",
        "首次使用和复用都验证候选评分。屏蔽推理分隔符后，按被移除的概率质量独立核对正常 token 的重新归一化，误差阈值 2e-5。内核步骤和撤销必须在两个 TP 秩的实际记录中看到预期的线程块大小。无变化、语法错误、跳过和未验证情况不计入有效命中。计时只代表本次顺序试验。",
        "",
        "## 每步证据",
        "",
        "评分、分隔符与普通 token 数值见 [分数明细](features.csv)。逐秩核对记录见 [内核启动明细](kernel.csv)。相同源码、错误源码和撤销槽的检查见 [拒绝明细](controls.csv)。",
        "",
        "| 路线 | 步骤 | 实际动作 | 图动作 | 原进程命中 | 通过 | 累计开发等待 | 说明 |",
        "|---|---|---|---|---|---|---:|---|",
    ]
    for row in table:
        hits = "是" if row["live_hit"] else "—"
        ok = "通过" if row["valid"] else "未通过"
        note = (
            str(row["reason"] or row["error_code"] or "")
            .replace("|", "/")
            .replace("\n", " ")
        )
        out.append(
            f"| {NAMES[row['lane']]} | {row['tag']} | {row['route']} | {row['graph'] or '—'} | {hits} | {ok} | {fmt(row['steady_cumulative_s'])} | {note} |"
        )
    out += [
        "",
        "原始计时包括实际回退成本。任一步无法验证时，不给出整条路线的加速比。未完成或失败尝试的耗时见 [步骤记录](steps.csv) 和 [汇总表](lanes.csv)。如果写入证据文件时发生错误，另从该作业标准输出提取失败记录。绝不据此补记成功。",
    ]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require", nargs="+", choices=LANES, default=LANES)
    args = p.parse_args()
    spec, rows = score_run(args.results)
    frozen = Path(__file__).parent / "data/pilot/spec.json"
    if frozen.is_file():
        require(
            spec == json.loads(frozen.read_bytes()),
            "job spec differs from frozen workload",
        )
    run = metadata(args.results)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    kernel, controls, features = evidence.tables(args.results, LANES, read_events)
    csv_write(args.output / "kernel.csv", kernel)
    if features:
        csv_write(args.output / "features.csv", features)
    csv_write(args.output / "controls.csv", controls)
    csv_write(args.output / "steps.csv", rows)
    csv_write(args.output / "lanes.csv", summary)
    within, against = cache_audit.audit(args.results, LANES, rows, TOL)
    if within:
        csv_write(args.output / "cross_prefix.csv", within)
    csv_write(args.output / "matched_prefix.csv", against)
    (args.output / "report.md").write_text(
        report(spec, rows, summary, run) + cache_audit.describe(within, against, NAMES),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(run=run, spec=spec, steps=rows, lanes=summary),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))
    return int(any(not s["complete"] for s in summary if s["lane"] in args.require))


if __name__ == "__main__":
    raise SystemExit(main())
