"""Independent acceptance. Re-count from raw events and GPU traces, no planner mocks."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

LANES = ("cold", "warm", "live", "both")
IDS = ["S0", "S1", "S2", "S3", "S4"]
HELD = (0, 192, 0)
TOL = 1e-6
RELEASE = "3d80e49b30d2a4352a0763614b1fc68e310d2dc9"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def dump(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def blocks(folder, expected):
    hits = {}
    for path in sorted(folder.glob("*.trace.json.gz")):
        m = re.search("TP-([0-9]+)", path.name)
        require(m is not None, path)
        rank = int(m.group(1))
        require(rank not in hits, "duplicate rank")
        with gzip.open(path, "rt") as f:
            trace = json.load(f)
        kernels = [
            v
            for v in trace["traceEvents"]
            if v.get("cat") == "kernel"
            and "sglang::argmax_kernel<" in v.get("name", "")
        ]
        require(
            kernels and all(v["args"]["block"] == [expected, 1, 1] for v in kernels),
            (path, expected),
        )
        hits[rank] = len(kernels)
    require(set(hits) == {0, 1}, "missing rank")
    return [hits[i] for i in (0, 1)]


def match(row, reference, scored):
    for k in ["text", "prompt", "ids", "hits", "present"]:
        require(row[k] == reference[k], (k, row[k], reference[k]))
    require(len(row["ids"]) == 8, "short generation")
    if not scored:
        return 0.0

    def values(d):
        require(len(d["lp"]) == len(d["requested"]) == 8, "score length")
        require(
            all(len(tok) == 3 for tok in d["requested"]), "target token scores missing"
        )
        return (
            d["lp"]
            + [x for group in d["requested"] for x in group]
            + ([d["mean"]] if d["present"] else [])
        )

    errors = [abs(a - b) for a, b in zip(values(row), values(reference), strict=True)]
    require(
        all(math.isfinite(x) and x <= TOL for x in errors), "same-input score mismatch"
    )
    return max(errors)


def analyze(root, order):
    records, meas, details = {}, {}, []
    spec = load(root / "spec.json")
    require(spec["release"] == RELEASE, "release")
    require(
        spec["steps"][2]["revision"] == spec["steps"][4]["revision"], "rollback target"
    )
    with (root / "hardware.csv").open() as f:
        hw = list(csv.reader(f))[1:]
    require(
        len(hw) == 2 and hw[0][0] != hw[1][0] and all("B200" in d[1] for d in hw),
        "devices",
    )
    expect = LANES if order == "forward" else tuple(reversed(LANES))
    bounds = []
    for lane in LANES:
        ev = [
            json.loads(line)
            for line in (root / lane / "events.jsonl").read_text().splitlines()
        ]
        require(ev[0]["event"] == "start" and ev[0]["run"] == root.name, "job")
        require(
            ev[-1]["event"] == "end"
            and ev[-1]["steps"] == 5
            and ev[-1]["failed"] is False,
            "incomplete or failed lane",
        )
        require(
            all(v["lane"] == lane and v["event"] != "failure" for v in ev),
            "failed attempt",
        )
        require(
            [v["tag"] for v in ev if v["event"] == "begin"] == IDS, "begun revisions"
        )
        records[lane] = [v for v in ev if v["event"] == "step"]
        rows = records[lane]
        require([v["tag"] for v in rows] == IDS, "missing or duplicate version")
        require(
            ev[0]["scenario"] == spec["scenario"] and ev[0]["release"] == RELEASE,
            "manifest",
        )
        bounds.append((ev[0]["ts"], ev[-1]["ts"], lane))
        if lane in ("live", "both"):
            (ctrl,) = [v for v in ev if v["event"] == "controls"]
            require(
                ctrl["ok"] and ctrl["depth"] == 1 and ctrl["before"] == ctrl["after"],
                "bad rollback depth",
            )
            require(
                ctrl["unchanged"]["error_code"] == "no_changes"
                and not ctrl["invalid"]["success"],
                "negative control",
            )
        else:
            ctrl = {"seconds": 0}
        ref = records["cold"]
        pids = [v["evidence"]["http_pid"] for v in rows]
        require(
            len(set(pids)) == (5 if lane == "cold" else 1),
            "unexpected service lifetime",
        )
        rank_sets = []
        producers = []
        for i, (step, orig, rev) in enumerate(
            zip(rows, ref, spec["steps"], strict=True)
        ):
            evidence = step["evidence"]
            require(
                step["revision"]
                == evidence["source"]
                == evidence["expected"]
                == orig["revision"]
                == rev["revision"],
                "source",
            )
            require(not evidence["bad_files"] and not step["problems"], "runtime check")
            require(
                0 < step["apply_s"] <= step["test_s"] <= step["verified_s"], "timing"
            )
            ranks = tuple(evidence["procs"].get("rank", []))
            if lane != "cold":
                require(len(set(ranks)) == 2, "rank count")
                rank_sets.append(ranks)
            if lane in ("both", "warm"):
                owners = tuple(evidence["procs"]["weight_daemon"])
                require(len(set(owners)) == 2, "weight producer count")
                producers.append(owners)
            if i and lane in ("live", "both"):
                tx = step["tx"]
                require(
                    tx["success"]
                    and tx["phase"] == ("commit" if i < 4 else "rollback"),
                    "transaction",
                )
                require(
                    tx["graph_action"]
                    == ["", "keep", "recapture", "recapture", "restore"][i],
                    "graph path",
                )
                require(
                    tx["base"] == rows[i - 1]["evidence"]["digest"]
                    and tx["tree_digest"] == evidence["digest"],
                    "revision chain",
                )
                if i == 4:
                    require(
                        evidence["digest"] == rows[2]["evidence"]["digest"],
                        "undo revision",
                    )
            if i and lane == "warm":
                require(
                    step["tx"]["success"] and step["tx"]["graph_action"] == "restart",
                    "restart",
                )
            elapsed = step["test_s"]
            batch = step["batch"]
            require(
                tuple(r["hits"] for r in batch) == HELD
                and [r["prompt"] for r in batch] == [232, 232, 22],
                "prefix",
            )
            require(not step["plain"]["present"], "score leaked")
            err = 0
            for r, o in zip(batch, orig["batch"], strict=True):
                err = max(err, match(r, o, True))
                require(r["present"] == bool(i), "unexpected ranking")
                if i:
                    require(
                        abs(r["mean"] - math.fsum(r["lp"]) / 8) < 1e-7, "wrong ranking"
                    )
                require(
                    all(
                        (a < -10000) == (i >= 2)
                        and (b < -10000) == (i >= 2)
                        and -10000 < c <= 0.001
                        for a, b, c in r["requested"]
                    ),
                    "wrong mask",
                )
            match(step["plain"], orig["plain"], False)
            block, counts = None, [None, None]
            if i >= 2:
                block = 256 if i == 3 else 512
                counts = blocks(root / lane / step["tag"], block)
                match(step["profile"], orig["profile"], False)
                require(step["plain"]["ids"] == step["profile"]["ids"], "under profile")
            diff = next(
                (
                    k + 1
                    for k, (a, b) in enumerate(zip(batch[0]["ids"], batch[1]["ids"]))
                    if a != b
                ),
                None,
            )
            details.append(
                dict(
                    order=order,
                    job=root.name,
                    lane=lane,
                    step=step["tag"],
                    action=step["action"],
                    level=(step["tx"] or {}).get("level", ""),
                    graph=(step["tx"] or {}).get("graph_action", ""),
                    request_ready=step["apply_s"],
                    to_test=elapsed,
                    proof_overhead=round(step["verified_s"] - elapsed, 5),
                    cumulative=round(sum(s["test_s"] for s in rows[1 : i + 1]), 5),
                    kernel_block=block,
                    rank0=counts[0],
                    rank1=counts[1],
                    same_state_positions=(40 if i >= 2 else 32)
                    if lane != "cold"
                    else 0,
                    same_state_max_abs=err,
                    prefix_difference_position=diff,
                    prefix_first=batch[0]["ids"][diff - 1] if diff else None,
                    prefix_cached=batch[1]["ids"][diff - 1] if diff else None,
                )
            )
        if lane == "warm":
            require(
                all(set(a).isdisjoint(b) for a, b in zip(rank_sets, rank_sets[1:])),
                "expected replacement",
            )
        if lane in ("both", "live"):
            require(len(set(rank_sets)) == 1, "worker PID drift")
        if producers:
            require(len(set(producers)) == 1, "producer group changed")
        it = sum(r["test_s"] for r in rows[1:])
        total = it + rows[0]["test_s"]
        proof = sum(r["verified_s"] for r in rows) + ctrl["seconds"]
        meas[lane] = dict(
            order=order,
            job=root.name,
            lane=lane,
            boot_test=rows[0]["test_s"],
            edits=sum(r["test_s"] for r in rows[1:4]),
            undo=rows[-1]["test_s"],
            iteration=it,
            including_boot=total,
            checks=proof - total,
            including_all=proof,
            negative_controls=ctrl["seconds"],
            service_restarts=len(set(pids)) - 1,
            worker_restarts=(
                len(set(pids)) - 1
                if lane == "cold"
                else sum(x != y for x, y in zip(rank_sets, rank_sets[1:]))
            ),
            changed_daemon=0 if producers else None,
            cross_state=sum(
                row["prefix_difference_position"] is not None
                for row in details
                if row["lane"] == lane
            ),
        )
    ordered = sorted(bounds)
    require(
        tuple(x[2] for x in ordered) == expect
        and all(x[1] <= y[0] for x, y in zip(ordered, ordered[1:])),
        "lane ordering or overlap",
    )
    for d in meas.values():
        for k in ("iteration", "including_boot", "including_all"):
            d[k + "_speedup"] = meas["cold"][k] / d[k]
    return list(meas.values()), details


def full(forward, reverse, out):
    require(
        (forward / "spec.json").read_bytes() == (reverse / "spec.json").read_bytes(),
        "different manifests",
    )
    require(
        (forward / "inputs.sha256").read_bytes()
        == (reverse / "inputs.sha256").read_bytes(),
        "different workload, model or collector",
    )
    require(
        (forward / "dependencies.txt").read_bytes()
        == (reverse / "dependencies.txt").read_bytes(),
        "different support wheels",
    )
    m, d = [], []
    for root, order in [(forward, "forward"), (reverse, "reverse")]:
        metrics, detail = analyze(root, order)
        m.extend(metrics)
        d.extend(detail)
    totals = []
    for lane in LANES:
        pts = [x for x in m if x["lane"] == lane]
        item = {"lane": lane}
        for name in [
            "boot_test",
            "edits",
            "undo",
            "iteration",
            "including_boot",
            "checks",
            "including_all",
            "negative_controls",
        ]:
            item[name] = sum(v[name] for v in pts) / len(pts)
        totals.append(item)
    for item in totals:
        for k in ("iteration", "including_boot", "including_all"):
            item[k + "_speedup"] = totals[0][k] / item[k]
    out.mkdir(exist_ok=True, parents=True)
    for name, tab in [("paired", m), ("steps", d), ("mean", totals)]:
        dump(out / (name + ".csv"), tab)
    print(
        "matched token positions",
        sum(r["same_state_positions"] for r in d),
        "max abs",
        max(r["same_state_max_abs"] for r in d),
    )
    print("kernel calls", sum((r["rank0"] or 0) + (r["rank1"] or 0) for r in d))
    print(
        "cross-state",
        Counter(
            (r["prefix_difference_position"], r["prefix_first"], r["prefix_cached"])
            for r in d
        ),
    )
    for r in totals:
        print(
            r["lane"],
            *(
                round(r[k], 3)
                for k in (
                    "iteration",
                    "iteration_speedup",
                    "including_boot",
                    "including_all",
                    "including_all_speedup",
                )
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("forward", "reverse", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    full(args.forward, args.reverse, args.output)
