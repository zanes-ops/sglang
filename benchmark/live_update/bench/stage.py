"""Freeze a verified release and the exact workload into a fresh shared directory."""

import argparse
import difflib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from runner import scenario
from verify_release import BASE, RELEASE, TARBALL, release_archive

HERE = Path(__file__).resolve().parent


def stage(published, dest):
    arc = release_archive(published)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("use a fresh staging directory")
    (dest / "results").mkdir()
    shutil.copyfile(arc, dest / "both.tgz")
    shutil.copy2(HERE / "gpu.sh", dest / "gpu.sh")
    shutil.copytree(
        HERE / "runner", dest / "runner", ignore=shutil.ignore_patterns("__pycache__")
    )
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(arc) as tf:
        tmp = Path(tmp)
        for p in scenario.TARGETS:
            f = tmp / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(tf.extractfile("python/sglang/" + p).read())
        versions = scenario.versions(tmp)
    spec = dict(
        base=BASE,
        release=RELEASE,
        archive=TARBALL,
        scenario=scenario.config_hash(),
        steps=[],
    )
    for i, (tag, kind, goal) in enumerate(scenario.STEPS):
        now = versions[i]
        prev = versions[max(i - 1, 0)]
        patch = "".join(
            "".join(
                difflib.unified_diff(
                    prev[p].splitlines(True),
                    now[p].splitlines(True),
                    "a/python/sglang/" + p,
                    "b/python/sglang/" + p,
                )
            )
            for p in scenario.changes(prev, now)
        )
        if i:
            (dest / (tag + ".patch")).write_text(patch)
        spec["steps"].append(
            dict(
                tag=tag,
                kind=kind,
                goal=goal,
                revision=scenario.fingerprint(now),
                patch_sha256=scenario.hash_bytes(patch.encode()),
                files={p: scenario.hash_bytes(t.encode()) for p, t in now.items()},
            )
        )
    (dest / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    sums = [
        scenario.hash_bytes(p.read_bytes()) + "  " + str(p.relative_to(dest))
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    ]
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(dest / "gpu.sh")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--published", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    stage(a.published, a.output)
