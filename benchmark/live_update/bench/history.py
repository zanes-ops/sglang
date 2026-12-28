"""Validate and replay archived source changes. No git checkout is mutated."""

import argparse
import collections
import csv
import difflib
import gzip
import hashlib
import io
import json
import shutil
import tarfile
import zipfile
from functools import lru_cache
from pathlib import Path

from runner import scenario as sc
from verify_release import RELEASE, release_archive

ARCHIVE_SHA256 = "e5e79bb2f6b94ff1f063e8767d1859f48faaca9da145c8078083227b9a143b0c"
PREFIX = "python/sglang/"


def ensure(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def gid(data):
    if data is None:
        return None
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def safe(path):
    ensure(
        path.startswith(PREFIX)
        and ".." not in Path(path).parts
        and str(Path(path)) == path,
        path,
    )
    return path[len(PREFIX) :]


def fresh(path):
    path.mkdir(parents=True, exist_ok=True)
    ensure(not any(path.iterdir()), f"destination not empty: {path}")


class Archive:
    def __init__(self, path):
        with path.open("rb") as f:
            ensure(
                hashlib.file_digest(f, "sha256").hexdigest() == ARCHIVE_SHA256,
                "wrong archived corpus",
            )
        self.z = zipfile.ZipFile(path)
        self.index = {
            m["pr"]: m
            for m in map(json.loads, self.z.read("prospective.jsonl").splitlines())
        }
        ensure(len(self.index) == 36, "incomplete history")
        self.checked = set()

    @lru_cache(maxsize=320)
    def blob(self, oid):
        if oid is None:
            return None
        data = self.z.read("objects/" + oid)
        ensure(gid(data) == oid, "corrupt object " + oid)
        self.checked.add(oid)
        return data

    def read(self, pr, check_base=False):
        meta = self.index[pr]
        record = json.loads(self.z.read(f"native/{pr}.json"))
        seq = record["steps"]
        ensure(seq[0]["h"] == meta["parent"] == record["base"], pr)
        ensure([r["h"] for r in seq[1:]] == meta["sha_list"], pr)
        ensure([r["step"] for r in seq[1:]] == meta["order_list"], pr)
        ensure(record["last"] == seq[-1]["h"], pr)
        tree = record["initial"].copy()
        if check_base:
            for p, oid in tree.items():
                safe(p)
                if oid not in self.checked:
                    self.blob(oid)
        for s in seq:
            updates = s.get("all_files", {})
            ensure(
                all(
                    updates.get(p) == oid and p in updates
                    for p, oid in s["files"].items()
                ),
                s["h"],
            )
            s["before"] = {p: tree.get(p) for p in s["files"]}
            for p, oid in updates.items():
                safe(p)
                if oid:
                    self.blob(oid)
                    tree[p] = oid
                else:
                    ensure(p in tree, p)
                    del tree[p]
            s["native_tree"] = sc.fingerprint(tree)
        return record

    def close(self):
        self.blob.cache_clear()
        self.z.close()


def load_release(published, touched):
    arc = release_archive(published)
    with tarfile.open(arc, "r|gz") as tar:
        return {
            m.name: tar.extractfile(m).read()
            for m in tar
            if m.name in touched and m.isfile()
        }


def transplant(old, new, current):
    """No fuzzy application. Each original, unedited context must match exactly once."""
    if current == old:
        return new, "exact"
    if current == new:
        raise ValueError("already present")
    if None in (old, new, current):
        raise ValueError("file presence conflict")
    source = old.splitlines(True)
    wanted = new.splitlines(True)
    local = current.splitlines(True)
    matcher = difflib.SequenceMatcher(None, source, wanted, autojunk=True)
    edits = []
    cursor = 0
    for group in matcher.get_grouped_opcodes(n=3):
        a, b = group[0][1], group[-1][2]
        c, d = group[0][3], group[-1][4]
        rows = source[a:b]
        ensure(rows, "empty context")
        places = [
            i
            for i, row in enumerate(local)
            if row == rows[0] and local[i : i + len(rows)] == rows
        ]
        ensure(len(places) == 1, f"context matched {len(places)} times")
        start = places[0]
        ensure(start >= cursor, "context order drift")
        cursor = start + len(rows)
        edits.append((start, cursor, wanted[c:d]))
    ensure(edits, "empty edits")
    for start, stop, replacement in reversed(edits):
        local[start:stop] = replacement
    outcome = b"".join(local)
    ensure(current != outcome, "unchanged")
    return outcome, "context"


def plan_track(archive, record, release, reverse=False):
    """Plan the whole cumulative series without bridging an unavailable predecessor."""
    steps = record["steps"][1:]
    paths = {p for s in steps for p in s["files"]}
    tree = {p: release.get(p) for p in paths}
    if reverse:
        for step in reversed(steps):
            for p, h in step["files"].items():
                tree[p], _ = transplant(
                    archive.blob(h), archive.blob(step["before"][p]), tree[p]
                )
    frames = [dict(step=record["steps"][0], mode="base", change={}, files=tree.copy())]
    blocked = False
    for s in steps:
        new = {}
        modes = {}
        issue = ""
        if not s["files"]:
            mode = "non_package"
        elif blocked:
            mode = "blocked_by_parent"
        else:
            for path, h in s["files"].items():
                prior = archive.blob(s["before"][path])
                after = archive.blob(h)
                current = tree[path]
                try:
                    translated, method = transplant(prior, after, current)
                    if translated is not None:
                        text = translated.decode()
                        if path.endswith(".py"):
                            compile(text, path, "exec")
                        elif path.endswith(".json"):
                            json.loads(text)
                    new[path] = translated
                    modes[path] = method
                except (ValueError, SyntaxError) as exc:
                    issue = path + " " + str(exc)
                    break
            if issue:
                blocked = True
                mode = "conflict"
                new = {}
            else:
                mode = "context" if "context" in modes.values() else "exact"
                tree.update(new)
        frames.append(
            dict(
                step=s,
                mode=mode,
                issue=issue,
                change=new,
                files=tree.copy(),
                methods=modes,
            )
        )
    if reverse:
        ensure(
            not blocked and all(tree[p] == release.get(p) for p in paths),
            "reverse/forward round trip mismatch",
        )
    return frames


def best_track(archive, record, release):
    frames = plan_track(archive, record, release)
    if any(f["mode"] == "conflict" for f in frames):
        try:
            reversed_frames = plan_track(archive, record, release, reverse=True)
        except (ValueError, SyntaxError):
            return "release", frames
        return "reverse_then_replay", reversed_frames
    return "release", frames


def csv_dump(path, items):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def inventory(a, published, dest):
    records = [a.read(pr, check_base=True) for pr in a.index]
    native_checks = len(a.checked)
    migration = []
    for record in records:
        dual, steps = archived_track(a, record)
        for path, h in dual["initial"].items():
            safe(path)
            if h not in a.checked:
                a.blob(h)
        for transition in dual["steps"]:
            for h in transition.get("all_files", {}).values():
                if h and h not in a.checked:
                    a.blob(h)
        for raw, adapt in zip(record["steps"], steps):
            changed = sum(
                h != adapt["step"]["files"][p] for p, h in raw["files"].items()
            )
            migration.append(
                dict(
                    pr=record["pr"],
                    step=raw["step"],
                    sha=raw["h"],
                    transport=dual["transport"],
                    files=len(raw["files"]),
                    different_target_blobs=changed,
                    source="archived-dual1",
                    active_measurement=False,
                )
            )
    paths = {p for r in records for s in r["steps"] for p in s["files"]}
    base = load_release(published, paths)
    rows = []
    tracks = []
    manifests = []
    for r in records:
        pr = r["pr"]
        anchor, frames = best_track(a, r, base)
        ok = sum(f["mode"] in ("context", "exact") for f in frames)
        edits = sum(bool(s["files"]) for s in r["steps"])
        tracks.append(
            dict(
                pr=pr,
                anchor=anchor,
                commits=len(frames) - 1,
                package_edits=edits,
                applicable=ok,
                blocked=edits - ok,
                parent=r["base"],
                last=r["last"],
                original_goal=a.index[pr]["end_condition_hint"],
            )
        )
        steps = []
        for f in frames:
            s = f["step"]
            row = dict(
                pr=pr,
                order=s["step"],
                sha=s["h"],
                source_tag=s["tag"],
                package_files=len(s["files"]),
                auxiliary_files=len(s.get("all_files", {})) - len(s["files"]),
                anchor=anchor,
                status=f["mode"],
                issue=f.get("issue", ""),
                native_tree=s["native_tree"],
                verified_hits=0,
            )
            rows.append(row)
            steps.append(
                {
                    **row,
                    "before": s["before"],
                    "after": s["files"],
                    "methods": f.get("methods", {}),
                    "planned": {p: gid(b) for p, b in f["change"].items()},
                }
            )
        manifests.append({**tracks[-1], "steps": steps})
    counts = collections.Counter(r["status"] for r in rows)
    stats = dict(
        archive_sha256=ARCHIVE_SHA256,
        release=RELEASE,
        tracks=len(records),
        states=len(rows),
        commits=len(rows) - len(records),
        package_edits=sum(r["package_edits"] for r in tracks),
        files=sum(r["package_files"] for r in rows),
        verified_native_objects=native_checks,
        all_verified_objects=len(a.checked),
        full_tracks=sum(r["blocked"] == 0 for r in tracks),
        port_status=dict(counts),
        activation="not_measured",
    )
    ensure(
        (
            stats["tracks"],
            stats["states"],
            stats["commits"],
            stats["package_edits"],
            stats["files"],
        )
        == (36, 205, 169, 146, 432),
        stats,
    )
    fresh(dest)
    csv_dump(dest / "states.csv", rows)
    csv_dump(dest / "archived_replay.csv", migration)
    csv_dump(dest / "tracks.csv", tracks)
    (dest / "manifest.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2) + "\n"
    )
    (dest / "inventory.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def extract(a, pr, step, dest):
    r = a.read(pr)
    tree = r["initial"].copy()
    for s in r["steps"]:
        for p, h in s.get("all_files", {}).items():
            if h:
                tree[p] = h
            else:
                del tree[p]
        if step == s["step"]:
            break
    else:
        raise ValueError("step not in archive")
    ensure(sc.fingerprint(tree) == s["native_tree"], "tree mismatch")
    fresh(dest)
    for p, h in tree.items():
        safe(p)
        f = dest / p
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(a.blob(h))
    (dest / "snapshot.json").write_text(
        json.dumps(
            dict(pr=pr, step=step, sha=s["h"], tree=s["native_tree"], files=len(tree)),
            indent=2,
        )
    )


def archived_track(a, native):
    record = json.loads(a.z.read(f"dual/{native['pr']}.json"))
    ensure(
        [(r["h"], sorted(r["files"])) for r in record["steps"]]
        == [(r["h"], sorted(r["files"])) for r in native["steps"]],
        "archive mismatch",
    )
    touched = {p for s in record["steps"] for p in s["files"]}
    tree = {p: a.blob(record["initial"].get(p)) for p in touched}
    frames = []
    for i, s in enumerate(record["steps"]):
        delta = {p: a.blob(h) for p, h in s["files"].items()}
        ensure(
            all(tree.get(p) != b for p, b in delta.items()), "empty historical patch"
        )
        tree.update(delta)
        mode = "base" if i == 0 else "archived" if delta else "non_package"
        frames.append(dict(step=s, mode=mode, change=delta, files=tree.copy()))
    return record, frames


def tar_source(dest, contents):
    with (
        dest.open("wb") as stream,
        gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=1
        ) as gz,
    ):
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for path, b in contents:
                safe(path)
                if b is not None:
                    t = tarfile.TarInfo(path)
                    t.size = len(b)
                    tar.addfile(t, io.BytesIO(b))


def stage_history(a, pr, published, dest, source, checks_path):
    native = a.read(pr)
    transport = "vmm_fd"
    if source == "release":
        touched = {p for s in native["steps"] for p in s["files"]}
        rel = load_release(published, touched)
        anchor, frames = best_track(a, native, rel)
        issue = next((f["issue"] for f in frames if f["mode"] == "conflict"), None)
        ensure(not issue, f"incompatible source, refused replay of PR {pr}: {issue}")
        initial = {
            safe(p): None if b is None else b.decode()
            for p, b in frames[0]["files"].items()
            if b != rel.get(p)
        }
    else:
        anchor = "archived-dual1"
        initial = {}
        adapted, frames = archived_track(a, native)
        transport = adapted["transport"]

        def contents():
            for path, h in sorted(adapted["initial"].items()):
                yield path, a.blob(h)

    checks = json.loads(checks_path.read_bytes()) if checks_path else {}
    tags = {
        str(f["step"]["step"])
        for f in frames
        if f["mode"] not in ("non_package", "base")
    }
    ensure(isinstance(checks, dict) and set(checks) <= tags, "unknown check target")
    for item in checks.values():
        ensure(
            isinstance(item["request"], dict)
            and item["request"].get("stream", False) is False,
            "one nonstreaming /generate request expected",
        )
        ensure(
            isinstance(item["path"], list) and item["path"] and "expected" in item,
            "missing assertion",
        )
        ensure(
            item["path"][0] in ("meta_info", "output_ids", "text"),
            "unsupported response location",
        )
        ensure(bool(item.get("purpose")), "explain the intended behavior")
    fresh(dest)
    (dest / "results").mkdir()
    root = Path(__file__).parent
    shutil.copytree(
        root / "runner", dest / "runner", ignore=shutil.ignore_patterns("__pycache__")
    )
    script = (
        (root / "gpu.sh")
        .read_text()
        .replace("/bench/both.tgz", "/bench/source.tgz")
        .replace("/bench/runner/run.py", "/bench/runner/replay.py")
    )
    (dest / "gpu.sh").write_text(script)
    (dest / "gpu.sh").chmod(0o755)
    if source == "release":
        shutil.copyfile(release_archive(published), dest / "source.tgz")
    else:
        tar_source(dest / "source.tgz", contents())
    (dest / "initial.json").write_text(json.dumps(initial))
    steps = []
    seen = set()
    with zipfile.ZipFile(dest / "objects.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in frames:
            s = f["step"]
            files = {
                safe(p): sc.hash_bytes(b) if b is not None else None
                for p, b in f["change"].items()
            }
            for b in f["change"].values():
                if b is not None:
                    h = sc.hash_bytes(b)
                    if h not in seen:
                        z.writestr(h, b)
                        seen.add(h)
            view = {
                safe(p): b.decode() if b is not None else None
                for p, b in f["files"].items()
            }
            steps.append(
                dict(
                    tag="S0" if f["mode"] == "base" else str(s["step"]),
                    sha=s["h"],
                    mode=f["mode"],
                    revision=sc.fingerprint(view),
                    files=files,
                )
            )
    meta = dict(
        mode="historical",
        pr=pr,
        source=source,
        release=RELEASE if source == "release" else None,
        archive=sc.hash_bytes((dest / "source.tgz").read_bytes()),
        anchor=anchor,
        transport=transport,
        paths=sorted(view),
        steps=steps,
        checks=checks,
        history=ARCHIVE_SHA256,
    )
    (dest / "spec.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )
    sums = [
        sc.hash_bytes(p.read_bytes()) + "  " + str(p.relative_to(dest))
        for p in sorted(dest.rglob("*"))
        if p.is_file()
    ]
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"{pr} {source} {anchor}", dest / "gpu.sh")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inventory", "extract", "stage"])
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--published", type=Path)
    p.add_argument("--pr", type=int)
    p.add_argument("--step", type=int)
    p.add_argument("--source", choices=["release", "archived-dual"], default="release")
    p.add_argument("--checks", type=Path)
    args = p.parse_args()
    if (
        args.mode == "inventory" or args.mode == "stage" and args.source == "release"
    ) and not args.published:
        p.error("--published required")
    if args.mode != "inventory" and not args.pr:
        p.error("--pr required")
    if args.mode == "extract" and args.step is None:
        p.error("--step required")
    hist = Archive(args.archive)
    try:
        if args.mode == "inventory":
            inventory(hist, args.published, args.output)
        elif args.mode == "extract":
            extract(hist, args.pr, args.step, args.output)
        else:
            stage_history(
                hist, args.pr, args.published, args.output, args.source, args.checks
            )
    finally:
        hist.close()


if __name__ == "__main__":
    main()
