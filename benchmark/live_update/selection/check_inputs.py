"""Confirm the release still admits the frozen fixture sources. Never start a server."""

import ast
import csv
import hashlib
import json
import sys
import tarfile
import tempfile
from pathlib import Path

from ccx_tasks import build_trajectory
from edits import build
from scenarios import code_trials

root = Path(__file__).resolve().parent
ref = root.parent / "release/both.tgz"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def compiled(d):
    for k, v in d.items():
        if k.endswith(".py") and v is not None:
            compile(v, k, "exec")


def fingerprint(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def collect(pkg):
    steps, revs = build_trajectory(pkg)
    need(
        [x.step_id for x in steps] == ["S" + str(i) for i in range(11)],
        "CCX step sequence",
    )
    need(len({fingerprint(v) for v in revs.values()}) == 8, "CCX reference count")
    for d in revs.values():
        compiled(d)
    result = []
    prev = {}
    for s in steps:
        target = revs[s.revision_key]
        if s.phase == "commit" and s.expect_success:
            need(prev | s.patch_files == target, s.step_id)
        compiled(s.patch_files)
        if s.phase == "rollback":
            origin = {"S3": "R1", "S6": "R4"}[s.step_id]
            need(target == revs[origin], s.step_id)
        if not s.expect_success:
            need(s.step_id == "S10" and target == prev, "negative control")
        result.append(
            [
                "CCX",
                s.step_id,
                s.phase if s.expect_success else "reject_signature",
                s.title,
                s.revision_key,
                fingerprint(s.patch_files if not s.expect_success else target),
            ]
        )
        prev = target
    patch = steps[-1].patch_files
    (key,) = patch

    def sig(txt):
        return next(
            ast.dump(x.args)
            for c in ast.parse(txt).body
            if isinstance(c, ast.ClassDef) and c.name == "Sampler"
            for x in c.body
            if isinstance(x, ast.FunctionDef) and x.name == "forward"
        )

    need(sig(patch[key]) != sig(prev[key]), "unchanged signature")
    bad = patch[key].replace("_unsafe_bench_arg: int,", "_unsafe_bench_arg: int = 0,")
    try:
        compile(bad, key, "exec")
    except SyntaxError:
        pass
    else:
        raise ValueError("missing syntax rejection")
    result.append(
        [
            "CCX",
            "syntax",
            "reject_syntax",
            "Independent invalid source",
            "R9",
            fingerprint({key: bad}),
        ]
    )
    dev = build(pkg)
    need([s[0] for s in dev] == ["D" + str(i) for i in range(11)], "D sequence")
    for i, (tag, name, src, undo) in enumerate(dev):
        compiled(src)
        if i:
            need(src != dev[i - 1][2], tag)
        if undo:
            need(src == dev[i - 2][2], tag)
        result.append(
            [
                "D",
                tag,
                "undo" if undo else "edit" if i else "boot",
                name,
                "",
                fingerprint(src),
            ]
        )
    pool = code_trials(pkg) + code_trials(pkg, hybrid=True)
    need(len(pool) == len({r[0] for r in pool}) == 12, "RSInfer cases")
    for tag, p, v in sorted(pool):
        old = (pkg / p).read_text()
        compiled({p: v})
        need(ast.dump(ast.parse(old)) != ast.dump(ast.parse(v)), tag)
        result.append(["RSInfer", tag, "edit", p, "", fingerprint({p: v})])
    return result


def main():
    need(__debug__, "run with Python without -O")
    with ref.open("rb") as f:
        need(
            hashlib.file_digest(f, "sha256").hexdigest()
            == "40f238ea31a2126fee18296e6485151e01e6d31d80c0262ec45efe75e8ffbc41",
            "use the pinned source archive",
        )
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(ref) as z:
        pkg = Path(tmp) / "python/sglang"
        # Source generators read only these input files, with no module resolution or model execution.
        for m in z:
            if (
                m.isfile()
                and m.name.startswith("python/sglang/")
                and m.name.endswith((".py", "argmax.cuh"))
            ):
                d = Path(tmp) / m.name
                d.parent.mkdir(parents=True, exist_ok=True)
                d.write_bytes(z.extractfile(m).read())
        output = collect(pkg)
    table = root / "fixture-sources.csv"
    if sys.argv[1:] == ["--record"]:
        with table.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(
                [
                    ["suite", "id", "role", "subject", "reference", "source_sha256"],
                    *output,
                ]
            )
    with table.open(encoding="utf-8-sig", newline="") as f:
        need(list(csv.reader(f))[1:] == output, "fixture drift")
    data = json.loads((root / "swe-serve.json").read_text())
    need(
        len(set(x["id"] for x in data["tasks"])) == len(data["tasks"]) == 19
        and sum(x["e2e"] for x in data["tasks"]) == 276,
        "service task subset",
    )
    print(
        "Source preflight only. CCX S0-S10 + syntax, D0-D10, RSInfer-style A1-A10 including A8a/b/c. No GPU run."
    )


if __name__ == "__main__":
    main()
