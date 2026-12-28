"""Verify the delivered static evidence on a CPU. Runs no service and submits no jobs."""

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare import materialize, unpack

ROOT = Path(__file__).resolve().parent
RUNS = {"forward": "3899510", "reverse": "3899490", "plugin": "3899455"}


def call(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True, cwd=ROOT)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checks(base, manifest):
    for line in (base / manifest).read_text().splitlines():
        sig, rel = line.split("  ", 1)
        path = (base / rel).resolve()
        if not path.is_relative_to(base.resolve()) or digest(path) != sig:
            raise ValueError("manifest mismatch " + rel)


def csvrows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compare_stats(folder, report):
    rows = csvrows(report / "paired.csv")
    for side in ["forward", "reverse"]:
        release = csvrows(folder / side / "lanes.csv")
        expected = {v["lane"]: v for v in rows if v["order"] == side}
        if len(release) != 4:
            raise ValueError("missing lane")
        for v in release:
            for tag in ("raw_complete", "raw_pass", "aligned_valid", "complete"):
                if v[tag] != "True":
                    raise ValueError((side, v["lane"], tag))
            x = expected[v["lane"]]
            for a, b in [
                ("steady_until_valid_test_s", "iteration"),
                ("overall_until_proof_s", "including_all"),
            ]:
                if abs(float(v[a]) - float(x[b])) > 1e-4:
                    raise ValueError((side, v["lane"], a, b))
        pairs = csvrows(folder / side / "matched_prefix.csv")
        if len(pairs) != 69 or any(x["matched"] != "True" for x in pairs):
            raise ValueError("not every request matched")


def run(out):
    checks(ROOT, "CHECKSUMS.txt")
    with tempfile.TemporaryDirectory(prefix="lu-recheck-") as temp:
        saved = ROOT / "release/both.tgz"
        release = materialize(saved if saved.exists() else Path(temp) / "both.tgz")
        dirs = {}
        for lane, job in RUNS.items():
            stage = Path(temp) / lane
            shutil.copytree(ROOT / "evidence" / lane, stage)
            unpack(stage, release, plugin=lane == "plugin", original=True)
            checks(stage, "SHA256SUMS")
            dirs[lane] = stage / "results" / job
            if lane != "plugin":
                call("bench/score.py", dirs[lane], "--output", out / lane)
        call("acceptance/compare_plugin.py", dirs["plugin"], out / "plugin")
        call(
            "acceptance/verify_trials.py",
            dirs["forward"],
            dirs["reverse"],
            out / "paired",
        )
        compare_stats(out, out / "paired")
        for n in [
            "paired/paired.csv",
            "paired/mean.csv",
            "paired/steps.csv",
            "plugin/detail.csv",
            "plugin/summary.csv",
        ]:
            if csvrows(out / n) != csvrows(ROOT / "summary" / n):
                raise ValueError("changed score table " + n)
        print(
            "PASS: both lane orders, source manifests, matched requests, TP2 traces and plugin control"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output:
        dest = args.output.resolve()
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            raise ValueError("use a new output directory")
        run(dest)
    else:
        with tempfile.TemporaryDirectory(prefix="lu-score-") as temp:
            run(Path(temp))
