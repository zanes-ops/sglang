"""Pack one job for audit, excluding the independently pinned source tarball."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from runner.witness import require
from score import score_run, summarize
from verify_release import TARBALL


def collect(root, output):
    root = root.resolve()
    stage = root.parent.parent
    require(root.parent.name == "results", "expected a staged results/JOB directory")
    spec, rows = score_run(root)
    summary = summarize(rows)
    require(
        all(r["raw_complete"] for r in summary),
        "cannot archive an unfinished job as a complete run",
    )
    products = {Path("SHA256SUMS"): stage / "SHA256SUMS"}
    for line in (stage / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if name == "both.tgz":
            require(sha == TARBALL, "unreleased source")
        else:
            products[Path(name)] = stage / name
    for f in root.rglob("*"):
        if f.is_file():
            require(
                not f.is_symlink() and f.resolve().is_relative_to(root),
                "unsafe output file",
            )
            products[f.relative_to(stage)] = f
    for p in stage.glob(f"slurm-{root.name}.*"):
        if p.is_file():
            products[p.relative_to(stage)] = p
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        names = {}
        for path, f in sorted(products.items()):
            b = f.read_bytes()
            names[path.as_posix()] = hashlib.sha256(b).hexdigest()
            z.writestr(path.as_posix(), b)
        z.writestr(
            "CHECKSUMS.txt", "".join(v + "  " + k + "\n" for k, v in names.items())
        )
    with ZipFile(output) as z:
        require(z.testzip() is None, "corrupt zip")
        for k, v in names.items():
            require(hashlib.sha256(z.read(k)).hexdigest() == v, k)
    receipt = dict(
        job=root.name,
        release=spec["release"],
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        file_count=len(products),
        raw_complete=[r["raw_complete"] for r in summary],
        aligned_valid=[r["aligned_valid"] for r in summary],
    )
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    collect(args.results, args.output)
