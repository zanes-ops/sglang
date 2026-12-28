"""Reconstruct sampling gaps and stage evidence. No source patch is executed.
Use only the selected official release for the optional planning replay.
"""

import argparse
import ast
import collections
import csv
import hashlib
import json
import lzma
import re
import sys
import types
from collections import Counter
from pathlib import Path


def check(b, name):
    if not b:
        raise ValueError(str(name))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def uniq(rows, key):
    result = {key(r): r for r in rows}
    check(len(rows) == len(result), "duplicate identity")
    return result


def blob(z, k):
    if not k or not k.strip("0"):
        return None
    data = z["blobs"][k].encode("utf-8")
    check(
        hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        == k,
        k,
    )
    return data.decode("utf-8")


def only_graph(s):
    return s["action"] == "M" and tuple(
        s[k] for k in ("graph", "backend", "persistent", "kv", "reissue_snapshot")
    ) == ("Y", "N", "N", "N", "N")


def family(s):
    if only_graph(s):
        return "graph_only"
    if s["action"] == "M":
        return "backend" if s["backend"] == "Y" else "forward_state"
    return s["action"]


def grab(path, pr):
    events = []
    active = False
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("START-EXPERIMENT "):
            active = line.startswith("START-EXPERIMENT " + pr + " live kit ")
        elif line.startswith("FINISH-EXPERIMENT ") and active:
            check(line.startswith("FINISH-EXPERIMENT " + pr + " live 0 "), pr)
            return events
        elif active and line.startswith("BENCH "):
            d = json.loads(line[6:])
            if d["event"] in ("watch", "result"):
                check(str(d["pr"]) == pr and d["lane"] == "live", pr)
                events.append(d)
    raise ValueError("no complete run " + pr)


def walk(root, name=""):
    for node in root.body:
        if isinstance(node, ast.ClassDef):
            yield from walk(node, name + node.name + ".")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name not in ("__new__", "__init__", "__post_init__"):
                yield name + node.name, ast.dump(node)


def functions(changes):
    # Locations and whitespace are intentionally absent from AST comparisons.
    def sig(s):
        by = collections.defaultdict(list)
        for k, v in walk(ast.parse(s)):
            by[k].append(v)
        return by

    prev, added, removed = set(), set(), set()
    for file, old, new in changes:
        if not file.endswith(".py"):
            continue
        a, b = sig(old or ""), sig(new or "")
        prev.update(file + "::" + k for k in a.keys() & b.keys() if a[k] != b[k])
        added.update(file + "::" + k for k in b.keys() - a.keys())
        removed.update(file + "::" + k for k in a.keys() - b.keys())
    return prev, added, removed


def describe(files, names, records):
    seen = {}
    for who, r in records.items():
        for key, steps in r["executed"].items():
            if key in names:
                seen[who + " " + key] = sorted(steps)
    tags = sorted({s for take in seen.values() for s in take})
    loaded = sorted(role for role, r in records.items() if set(r["files"]) & files)
    ranks = sorted(role for role in loaded if role.startswith("rank"))
    matching = sorted(
        {role.split(" ", 1)[0] for role in seen if role.startswith("rank")}
    )
    return dict(
        roles=" ".join(loaded),
        ranks=len(ranks),
        hits=" ".join(sorted(seen)),
        stages=" ".join(tags),
        rank_hits=len(matching),
    )


def replay(pkg):
    # Isolate the planning module from the CUDA serving import chain.
    for k, path in [("sglang", pkg), ("sglang.srt", pkg / "srt")]:
        mod = types.ModuleType(k)
        mod.__path__ = [str(path)]
        mod.__file__ = str(path / "__init__.py")
        sys.modules[k] = mod
    sys.modules["sglang"].srt = sys.modules["sglang.srt"]
    from sglang.srt.live_update import plan as p
    from sglang.srt.live_update.kernels import TritonKernelAdapter

    def run(changes, records, control=False):
        roles = []
        for idx, (k, r) in enumerate(records.items()):
            role, num = re.fullmatch(r"([a-z_]+)([0-9]+)", k).groups()
            roles.append(
                p.StageRecord(
                    role=p.ProcessRole(role),
                    rank=int(num),
                    pid=idx + 7,
                    coverage_complete=True,
                    loaded_files=tuple(r["files"]),
                    functions={
                        nm: {p.Stage(t): () for t in st}
                        for nm, st in r["executed"].items()
                    },
                )
            )
        v = p.plan(
            [p.FileChange(path=f, old=a, new=b) for f, a, b in changes],
            roles,
            backend_certified=True,
            allow_live_runtime=True,
            text_only=not control,
            kernels=(TritonKernelAdapter(),),
        )
        return v.level.value, ",".join(sorted({d.code for d in v.diagnostics}))

    return run


def main(args):
    gt = args.gt
    previous = args.observed
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    timeline = [r for r in read(gt / "data/timeline.csv") if r["track"] == "primary"]
    hist = uniq(timeline, lambda r: (r["pr"], r["order"], r["sha"]))
    segs = uniq(read(gt / "data/segments.csv"), lambda r: (r["pr"], r["segment"]))
    base = uniq(read(args.pairs), lambda r: (r["pr"], r["step"], r["oid"]))
    index = uniq(
        [v for v in read(previous / "report/steps.csv") if v["lane"] == "live"],
        lambda r: (r["pr"], r["step"], r["sha"]),
    )
    check(
        set(index) == set(base) and set(index) <= set(hist),
        "archives do not describe the same steps",
    )
    check(
        len(index) == 146 and len({k[0] for k in index}) == 36,
        "unexpected workload size",
    )
    do = replay(args.pkg)
    rows = []
    forwards = []
    tasks = []
    used = {}

    def load_case(pr):
        return json.loads(
            lzma.decompress((gt.parent / "cases" / (pr + ".json.xz")).read_bytes())
        )

    for pr in sorted({k[0] for k in index}):
        trial = load_case(pr)
        (job,) = {x["job"] for k, x in index.items() if k[0] == pr}
        ev = grab(previous / "evidence/logs" / (job + ".out"), pr)
        watch = [d for d in ev if d["event"] == "watch"]
        results = [d for d in ev if d["event"] == "result"]
        kits = {k: trial[k] for k in ("core", "native")}
        gtree = uniq(trial["steps"], lambda x: x["sha"])
        trees = {k: d["initial"].copy() for k, d in kits.items()}
        check(
            len(watch) == len(results) == 1 + sum(k[0] == pr for k in index),
            ("runs", pr),
        )
        cnt = 0
        for i, (orig, x) in enumerate(
            zip(kits["native"]["steps"], kits["core"]["steps"], strict=True)
        ):
            check(
                orig["h"] == x["h"]
                and orig["step"] == x["step"]
                and set(orig["files"]) == set(x["files"]),
                "matched file cohort",
            )
            if not i:
                check(
                    results[0]["oid"] == x["h"] and watch[0]["step"] == 0, ("base", pr)
                )
                continue
            if not x["files"]:
                continue
            cnt += 1
            key = pr, str(x["step"]), x["h"]
            check(
                key in index
                and x["step"] == results[cnt]["step"] == watch[cnt]["step"]
                and results[cnt]["oid"] == x["h"],
                key,
            )
            actual = gtree[x["h"]]
            check(hist[key]["parent"] == actual["parents"][0], key)
            ids = {path: (a, b) for path, a, b, *rest in actual["files"]}
            inputs = []
            overlays = 0
            for path, b in x["files"].items():
                a = trees["core"].get(path)
                origin = (trees["native"].get(path), orig["files"][path])
                check(
                    tuple(v or None for v in origin)
                    == tuple(v if v and v.strip("0") else None for v in ids[path]),
                    ("original blobs", pr, path, origin, ids[path]),
                )
                overlays += int(origin != (a, b))
                for f in origin:
                    blob(trial, f)
                inputs.append(
                    (
                        path.removeprefix("python/sglang/"),
                        blob(trial, a),
                        blob(trial, b),
                    )
                )
                trees["core"][path] = b
                trees["native"][path] = origin[1]
            files = {f for f, _, _ in inputs}
            before = watch[cnt - 1]["observed"]
            after = watch[cnt]["observed"]
            pre, added, removed = functions(inputs)
            py = all(f.endswith(".py") for f in files)
            plan, codes = do(inputs, before) if py else ("outside_python", "")
            prior = describe(files, pre, before)
            post = describe(files, pre | added, after)
            used[key] = (plan, codes)
            rows.append(
                dict(
                    pr=pr,
                    step=x["step"],
                    sha=key[2],
                    parent=hist[key]["parent"],
                    url=hist[key]["url"],
                    task=hist[key]["action"],
                    family=family(hist[key]),
                    python_only=int(py),
                    source_files=len(files),
                    adapted_files=overlays,
                    job=job,
                    files=" ".join(sorted(files)),
                    changed=" ".join(sorted(pre)),
                    added=" ".join(sorted(added)),
                    removed=" ".join(sorted(removed)),
                    **{"before_" + k: v for k, v in prior.items()},
                    **{"after_" + k: v for k, v in post.items()},
                    observed_action=results[cnt]["action"],
                    offline_plan=plan,
                    offline_diagnostics=codes,
                    hit_in_timed_test="UNKNOWN",
                )
            )
    for key, s in hist.items():
        if s["action"] != "M":
            continue
        pure = only_graph(s)
        segment = segs[s["pr"], s["segment"]]
        reason = (
            "in_history"
            if key in base
            else "one_candidate"
            if int(segment["count"]) < 2
            else "not_drawn"
        )
        data = dict(
            pr=s["pr"],
            step=s["order"],
            sha=s["sha"],
            parent=s["parent"],
            link=s["url"],
            family=family(s),
            graph=s["graph"],
            backend=s["backend"],
            persistent=s["persistent"],
            kv=s["kv"],
            weight=s["reissue_snapshot"],
            grade=s["grade"],
            origin=reason,
            segment_candidates=segment["count"],
            history_plan=used.get(key, ("",))[0],
            purpose=s["reason"],
        )
        forwards.append(data)
        if not pure:
            continue
        src = load_case(s["pr"])
        (item,) = [w for w in src["steps"] if w["sha"] == s["sha"]]
        check(item["parents"][0] == s["parent"], key)
        changes = [
            (p.removeprefix("python/sglang/"), blob(src, o), blob(src, n))
            for p, o, n, *_ in item["files"]
            if p.startswith("python/sglang/")
        ]
        names, _, _ = functions(changes)
        fake = {
            f"rank{i}": dict(
                files=[f for f, a, b in changes if a],
                executed={k: ["graphs"] for k in names},
            )
            for i in [0, 1]
        }
        pl, codes = do(changes, fake, True)
        tasks.append(
            dict(
                **data,
                symbols=" ".join(sorted(names)),
                conditional_plan=pl,
                diagnostics=codes,
                measurement="controlled_planner_only",
                execution="UNVERIFIED",
            )
        )
    check(len(rows) == len(base), "incomplete cohort")
    check(len(forwards) == 80 and len(tasks) == 15, "strata")
    write(out / "history146.csv", rows)
    write(out / "forward80.csv", forwards)
    write(out / "graph15.csv", tasks)
    summary = {
        "history": len(rows),
        "episodes": len({r["pr"] for r in rows}),
        "source_files": sum(r["source_files"] for r in rows),
        "overlay_files": sum(r["adapted_files"] for r in rows),
        "overlay_steps": sum(1 for r in rows if r["adapted_files"]),
        "graph_conditional_only": Counter(r["conditional_plan"] for r in tasks),
        "graph_draw": Counter(r["origin"] for r in tasks),
        "forward_strata": Counter(r["family"] for r in forwards),
        "all_forward_missing": Counter(r["origin"] for r in forwards),
    }
    for s in ("all", "python", "forward_python"):
        pick = [
            r
            for r in rows
            if s == "all" or r["python_only"] and (s == "python" or r["task"] == "M")
        ]
        summary[s] = dict(
            n=len(pick),
            task=Counter(r["task"] for r in pick),
            family=Counter(r["family"] for r in pick),
            offline=Counter(r["offline_plan"] for r in pick),
            loaded_rank=sum(r["before_ranks"] > 0 for r in pick),
            name_prior=sum(bool(r["before_hits"]) for r in pick),
            prior_rank=sum(r["before_rank_hits"] > 0 for r in pick),
            prior_both=sum(r["before_rank_hits"] == 2 for r in pick),
            name_after=sum(bool(r["after_hits"]) for r in pick),
            prior_serve=sum("serve" in r["before_stages"] for r in pick),
        )
    (out / "audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ["gt", "observed", "pairs", "pkg", "out"]:
        a.add_argument("--" + name, required=True, type=Path)
    main(a.parse_args())
