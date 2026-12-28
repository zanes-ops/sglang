"""Verify the offline release archive against pinned bytes and optionally a local Git object."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

BASE = "0302d6a3b91c551682d2db21ed98b19d098bff95"
RELEASE = "3d80e49b30d2a4352a0763614b1fc68e310d2dc9"
TARBALL = "40f238ea31a2126fee18296e6485151e01e6d31d80c0262ec45efe75e8ffbc41"


def release_archive(published):
    """Accept the standalone both.tgz or a complete release directory."""
    if published.is_file():
        arc = published
    elif (published / "both.tgz").is_file():
        arc = published / "both.tgz"
    else:
        arc = published / "src/both.tgz"
        heads = json.loads((published / "heads.json").read_bytes())
        if (
            heads["base"] != BASE
            or heads["both"] != RELEASE
            or (published / "src/both.rev").read_text().strip() != RELEASE
        ):
            raise ValueError("wrong release metadata")
    with arc.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TARBALL:
            raise ValueError("unexpected source archive")
    return arc


def check_tree(archive, repository):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repository), *args])

    git("merge-base", "--is-ancestor", BASE, RELEASE)
    records = git("ls-tree", "-r", "-z", RELEASE, "--", "python/sglang")
    expected = {}
    for raw in records.split(b"\0"):
        if not raw:
            continue
        meta, name = raw.decode().split("\t", 1)
        mode, kind, oid = meta.split()
        if kind != "blob":
            raise ValueError(name)
        expected[name] = (mode, oid)
    found = {}
    links = 0
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.name.startswith("python/sglang/") or item.isdir():
                continue
            if item.name in found:
                raise ValueError("duplicate: " + item.name)
            if item.issym():
                data = item.linkname.encode()
                mode = "120000"
                links += 1
            elif item.isfile():
                data = tar.extractfile(item).read()
                mode = "100755" if item.mode & 0o111 else "100644"
            else:
                raise ValueError(item.name)
            oid = hashlib.sha1(
                b"blob " + str(len(data)).encode() + b"\0" + data
            ).hexdigest()
            found[item.name] = (mode, oid)
    errors = [
        p for p in found.keys() | expected.keys() if found.get(p) != expected.get(p)
    ]
    if errors:
        raise ValueError(f"{len(errors)} mismatches, including {sorted(errors)[:4]}")
    return dict(
        tree=git("rev-parse", RELEASE + ":python/sglang").decode().strip(),
        objects=len(found),
        symlinks=links,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--published", type=Path, required=True)
    cli.add_argument("--repo", type=Path)
    arg = cli.parse_args()
    archive = release_archive(arg.published)
    proof = dict(base=BASE, release=RELEASE, archive_sha256=TARBALL)
    if arg.repo:
        proof.update(check_tree(archive, arg.repo))
    print(json.dumps(proof, indent=2))
