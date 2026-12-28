"""Check pinned activation/restore against a fresh same-config cold server."""

import argparse
import csv
import hashlib
import json
import math
from itertools import chain
from pathlib import Path
from statistics import median


def need(cond, why):
    if not cond:
        raise ValueError(str(why))


def read_lane(root, lane):
    events = [
        json.loads(line)
        for line in (root / lane / "events.jsonl").read_text().splitlines()
    ]
    need(
        events[0]["event"] == "start_pair" and events[-1]["event"] == "end_pair",
        (lane, "incomplete lane"),
    )
    need(all(v["lane"] == lane for v in events), lane)
    steps = [x for x in events if x["event"] == "pair"]
    expected = (
        [("oracle", 0)]
        if lane == "oracle"
        else [("original", 0)]
        + [(k, i) for i in (1, 2, 3) for k in ("activate", "undo")]
    )
    need(
        [(x["state"], x["cycle"]) for x in steps] == expected,
        (lane, "unexpected sequence"),
    )
    return events[0], steps


def compare_step(actual, expected):
    need(
        actual["active"] == expected["active"]
        and actual["active"] == (actual["state"] in ("oracle", "activate")),
        "wrong version",
    )
    need(
        len(actual["batch"]) == len(expected["batch"]) == 3, "wrong number of requests"
    )
    max_abs = 0
    for i, (a, b) in enumerate(
        zip(
            actual["batch"] + [actual["plain"]],
            expected["batch"] + [expected["plain"]],
            strict=True,
        )
    ):
        for col in ("ids", "text", "hits", "prompt", "present"):
            need(
                a[col] == b[col],
                (col, actual["lane"], actual["state"], actual["cycle"], i),
            )
        need(len(a["ids"]) == 8 and not a["present"], "unexpected result schema")
        if i == 3:
            continue
        for row in (a, b):
            need(
                len(row["lp"]) == len(row["requested"]) == 8
                and all(len(item) == 3 for item in row["requested"]),
                "missing score",
            )
            need(
                all(
                    (x < -10000) == expected["active"]
                    and (y < -10000) == expected["active"]
                    and -10000 < z < 1e-5
                    for x, y, z in row["requested"]
                ),
                "mask control",
            )
            need(
                (row["hits"] > 0) if i == 1 else (row["hits"] == 0 if i == 0 else True),
                "missing prefix control",
            )
        for x, y in zip(
            chain(a["lp"], *a["requested"]),
            chain(b["lp"], *b["requested"]),
            strict=True,
        ):
            need(math.isfinite(x) and math.isfinite(y), "invalid score")
            max_abs = max(max_abs, abs(x - y))
    need(max_abs <= 1e-6, (actual["lane"], actual["state"], actual["cycle"], max_abs))
    return max_abs


def compute(root, output):
    spec = root.parent.parent
    for line in (spec / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        p = (spec / rel).resolve()
        need(
            p.is_relative_to(spec.resolve())
            and sha == hashlib.sha256(p.read_bytes()).hexdigest(),
            rel,
        )
    proof = spec / "SHA256SUMS"
    measured = spec / "MEASURED_SHA256SUMS"
    if measured.exists():

        def entries(path):
            return {
                r[1]: r[0]
                for r in (line.split("  ", 1) for line in path.read_text().splitlines())
            }

        submitted, shared = entries(measured), entries(proof)
        need(
            submitted.keys() == shared.keys()
            and {k for k in shared if shared[k] != submitted[k]} == {"gpu.sh"},
            "unexpected launcher differences",
        )
        proof = measured
    need(
        hashlib.sha256(proof.read_bytes()).hexdigest()
        in (root / "inputs.sha256").read_text(),
        "different manifest",
    )
    digest = hashlib.sha256((spec / "candidate.py").read_bytes()).hexdigest()
    lanes = ["plugin", "live", "oracle"]
    runs = {lane: read_lane(root, lane) for lane in lanes}
    control = runs["plugin"][1][0]
    chosen = runs["oracle"][1][0]
    need(
        "B200" in (root / "hardware.csv").read_text()
        and len((root / "hardware.csv").read_text().splitlines()) == 3,
        "wrong device",
    )
    summary = []
    all_rows = []
    for lane in lanes:
        opt, rows = runs[lane]
        f = opt["flags"]
        need(opt["candidate"] == digest and opt["repetitions"] == 3, "setup")
        need(("--enable-live-update" in f) == (lane == "live"), "flag")
        need(
            [x for x in f if x != "--enable-live-update"] == runs["oracle"][0]["flags"],
            "options",
        )
        need(
            "--disable-prefill-cuda-graph" in f and "--disable-cuda-graph" not in f,
            "scope",
        )
        times = {"activate": [], "undo": []}
        pids = None
        for x in rows:
            name = x["state"]
            extra = x["extra"]
            change = name in times
            action = name
            if lane == "plugin" and change:
                need(
                    extra["active"] == (digest if x["active"] else "original"),
                    "candidate SHA",
                )
                need(
                    len(extra["calls"]) == 2
                    and all(
                        c["capture"] > 0 and not c["eager_fallback"]
                        for c in extra["calls"]
                    ),
                    "TP activation",
                )
                need(bool(extra["decode_bs"]), "no captured decode sizes")
                action = "recapture"
            if lane == "live" and change:
                if pids is None:
                    pids = extra["ranks"]
                need(
                    len(pids) == len(set(pids)) == 2 and extra["ranks"] == pids,
                    "worker identity",
                )
                action = extra["action"]
                need(
                    action == "recapture"
                    if name == "activate"
                    else action in ("recapture", "restore"),
                    "graph action",
                )
            err = compare_step(x, chosen if x["active"] else control)
            all_rows.append(
                dict(
                    route=lane,
                    state=name,
                    cycle=x["cycle"],
                    graph=action,
                    max_logprob_delta=err,
                    seconds=x["wall"],
                    request_s=x["check_s"],
                    token_count=32,
                    selected_logprobs=24,
                    other_scores=72,
                )
            )
            if change:
                times[name].append(x["wall"])
        if lane != "oracle":
            cycles = [
                x + y for x, y in zip(times["activate"], times["undo"], strict=True)
            ]
            summary.append(
                dict(
                    route=lane,
                    median_commit=median(times["activate"]),
                    median_undo=median(times["undo"]),
                    median_cycle=median(cycles),
                    total_updates=sum(cycles),
                    checks=sum(r["check_s"] for r in rows[1:]),
                    total_with_checks=sum(cycles) + sum(r["check_s"] for r in rows[1:]),
                    cycles=3,
                )
            )
    output.mkdir(exist_ok=True, parents=True)
    for name, tab in [("detail", all_rows), ("summary", summary)]:
        with (output / (name + ".csv")).open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(tab[0]))
            w.writeheader()
            w.writerows(tab)
    return summary


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("run", type=Path)
    a.add_argument("out", type=Path)
    opts = a.parse_args()
    print(json.dumps(compute(opts.run, opts.out), indent=2))
