"""Score source replay and request checks separately for a single archived series."""

import argparse
import json
from pathlib import Path

from runner.witness import require
from score import LANES, TOL, csv_write, observed_action, read_events


def aligned(batch, reference):
    require(len(batch) == len(reference) == 4, "incomplete batch")
    for a, b, n in zip(batch, reference, [12, 12, 10, 10]):
        require(len(a["lp"]) == len(b["lp"]) == len(a["ids"]) == n, "missing output")
        for k in ["text", "ids", "hits", "prompt"]:
            require(a[k] == b[k], k + " mismatch")
        require(
            max(abs(x - y) for x, y in zip(a["lp"], b["lp"])) <= TOL, "logprob mismatch"
        )
    require(batch[0]["hits"] == 0 and batch[1]["hits"] > 0, "untested prefix reuse")


def check_transition(spec, tag, prev, current):
    check = spec["checks"].get(tag)
    require(check is not None, "no branch-specific assertion")
    before = prev["assertions"][tag]
    now = current["assertions"][tag]
    require(now.get("present") and now["value"] == check["expected"], "wrong response")
    require(before != now, "predicate already held before change")
    if "previous" in check:
        require(
            before.get("present") and before["value"] == check["previous"],
            "invalid control",
        )


def analyze(folder):
    spec = json.loads((folder / "spec.json").read_text())
    require(spec["mode"] == "historical", "use score.py for the pilot")
    reference = {}
    table = []
    settings = None
    for lane in LANES:
        events = read_events(folder / lane)
        found = {r["tag"]: r for r in events if r["event"] == "history_step"}
        starts = [r for r in events if r["event"] == "history_start"]
        issues = []
        if events:
            try:
                require(
                    len(starts) == 1 and all(e["lane"] == lane for e in events),
                    "inconsistent lane",
                )
                info = starts[0]
                require(
                    info["archive"] == spec["archive"]
                    and info["source"] == spec["source"],
                    "different source",
                )
                args = info["args"]
                flags = args[
                    : min(
                        args.index(k)
                        for k in ("--enable-live-update", "--weight-cache-mode")
                        if k in args
                    )
                ]
                if lane == "cold":
                    settings = (info["run"], flags)
                require(settings == (info["run"], flags), "different job or flags")
                require(
                    ("--enable-live-update" in args) == (lane != "cold"),
                    "wrong live setting",
                )
                require(
                    args[args.index("--weight-cache-mode") + 1]
                    == ("daemon" if lane in ("warm", "both") else "off"),
                    "wrong cache mode",
                )
                expected = [
                    s["tag"] for s in spec["steps"] if s["mode"] != "non_package"
                ]
                require(
                    [r["tag"] for r in events if r["event"] == "history_step"]
                    == expected[: len(found)],
                    "out-of-order steps",
                )
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                issues.append(str(exc))
        prev = None
        prev_smoke = False
        for s in spec["steps"]:
            tag = s["tag"]
            out = dict(
                pr=spec["pr"],
                source=spec["source"],
                anchor=spec["anchor"],
                lane=lane,
                step=tag,
                sha=s["sha"],
                state=s["mode"],
                package_edit=int(s["mode"] not in ("base", "non_package")),
                attempted=False,
                smoke_valid=False,
                validated_change=False,
                route="missing",
                test_s=None,
                verified_s=None,
                failed_s=None,
                reason="",
            )
            table.append(out)
            if s["mode"] == "non_package":
                out.update(route="skip", reason="outside serving package")
                continue
            now = found.get(tag)
            if not now:
                failure = next(
                    (
                        v
                        for v in events
                        if v["event"] == "history_failure" and v["tag"] == tag
                    ),
                    None,
                )
                out.update(
                    reason=failure["reason"] if failure else "not run",
                    attempted=bool(failure),
                    failed_s=failure["elapsed"] if failure else None,
                )
                prev_smoke = False
                continue
            out.update(
                attempted=True, test_s=now["test_s"], verified_s=now["verified_s"]
            )
            try:
                require(not issues, " / ".join(issues))
                require(
                    now["sha"] == s["sha"] and now["revision"] == s["revision"],
                    "wrong transition",
                )
                ev = now["evidence"]
                require(
                    ev["source"] == ev["expected"] == s["revision"]
                    and not ev["bad_files"],
                    "not installed",
                )
                out["route"] = observed_action(lane, now, prev)
                if lane == "cold":
                    aligned(now["batch"], now["batch"])
                    reference[tag] = now
                else:
                    require(tag in reference, "missing cold reference")
                    aligned(now["batch"], reference[tag]["batch"])
                    require(
                        now["assertions"] == reference[tag]["assertions"],
                        "assertions disagree with cold source",
                    )
                out["smoke_valid"] = True
                if tag != "S0":
                    require(prev_smoke and prev is not None, "missing previous control")
                    check_transition(spec, tag, prev, now)
                    out["validated_change"] = True
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                out["reason"] = str(exc)
            prev = now
            prev_smoke = out["smoke_valid"]
    return table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    rows = analyze(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_write(args.output / "history_steps.csv", rows)
    counts = {}
    for lane in LANES:
        edits = [x for x in rows if x["lane"] == lane and x["package_edit"]]
        counts[lane] = {
            "expected": len(edits),
            "smoke": sum(x["smoke_valid"] for x in edits),
            "validated": sum(x["validated_change"] for x in edits),
        }
    (args.output / "history_summary.json").write_text(
        json.dumps(counts, indent=2) + "\n"
    )
    print(json.dumps(counts, indent=2))
    return int(any(x["validated"] != x["expected"] for x in counts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
