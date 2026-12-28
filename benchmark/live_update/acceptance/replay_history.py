"""Replay the 146 historical observations and 15 conditional controls offline."""

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_history import check

EXPECTED = "40f238ea31a2126fee18296e6485151e01e6d31d80c0262ec45efe75e8ffbc41"
HERE = Path(__file__).resolve().parent


def run(archive, output, temp_dir=None):
    with open(archive, "rb") as source:
        check(
            hashlib.file_digest(source, "sha256").hexdigest() == EXPECTED,
            "unexpected release archive",
        )
    with TemporaryDirectory(prefix="lu-stage-read-", dir=temp_dir) as work:
        # Varying the number of files that are present changes import readiness.
        # Always extract the whole package, including unedited dependency modules.
        with tarfile.open(archive, "r:gz") as z:
            z.extractall(
                work,
                members=[
                    m for m in z.getmembers() if m.name.startswith("python/sglang/")
                ],
                filter="data",
            )
        pkg = Path(work) / "python/sglang"
        inputs = HERE / "inputs"
        # Isolate import-readiness observations from tarfile and the CLI.
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE / "audit_history.py"),
                "--gt",
                str(inputs / "gt"),
                "--observed",
                str(inputs / "records"),
                "--pairs",
                str(inputs / "pairs.csv"),
                "--pkg",
                str(pkg),
                "--out",
                str(output),
            ],
            env=dict(os.environ, PYTHONHASHSEED="0"),
            check=True,
        )
    for name in ("audit.json", "graph15.csv", "history146.csv", "forward80.csv"):
        check(
            (HERE / "history" / name).read_bytes() == (output / name).read_bytes(),
            "replay differs from frozen " + name,
        )
    print("Reproduced all four archived audit tables.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--temp-dir", type=Path)
    opt = cli.parse_args()
    check(
        opt.output.resolve() != (HERE / "history").resolve(),
        "use a fresh results directory",
    )
    run(opt.archive, opt.output, opt.temp_dir)
