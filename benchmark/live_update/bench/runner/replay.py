"""Run one real historical series. Arbitrary generation is only a smoke check."""

import json
import os
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from runner import engine as e
from runner import scenario as sc
from runner.run import transition

PREFIX = (
    "A model server stores its attention keys in a prefix cache. " * 27
    + "What does it store?"
)
QUESTIONS = [
    (PREFIX, 12),
    (PREFIX, 12),
    ("What is seven plus eleven? Answer briefly.", 10),
    ("请简要解释为什么要检查缓存。" * 42, 10),
]


def request(s, text, n):
    obj = s.post(
        "/generate",
        dict(
            text=text,
            return_logprob=True,
            logprob_start_len=-1,
            sampling_params=dict(temperature=0, max_new_tokens=n, ignore_eos=True),
        ),
    )
    m = obj["meta_info"]
    ids = obj["output_ids"]
    lp = m["output_token_logprobs"]
    e.need(
        len(ids) == n and [x[1] for x in lp] == ids,
        "truncated or misaligned generation",
    )
    return dict(
        ids=ids,
        lp=[x[0] for x in lp],
        hits=m.get("cached_tokens"),
        prompt=m["prompt_tokens"],
        text=obj.get("text"),
    )


def observations(s, paths):
    # Cumulative function records alone cannot establish that a new branch ran.
    if not e.LIVE:
        return []
    rows = []
    for file in (s.work / "records").glob("record-*.json"):
        rec = json.loads(file.read_bytes())
        if not e.psutil.pid_exists(rec["pid"]):
            continue
        symbols = {
            k: list(v) for k, v in rec["functions"].items() if k.split("::")[0] in paths
        }
        rows.append(
            dict(
                role=rec["role"],
                rank=rec["rank"],
                pid=rec["pid"],
                loaded=sorted(set(paths) & set(rec["loaded_files"])),
                symbols=symbols,
            )
        )
    return rows


def run_assertions(s, checks):
    out = {}
    for ident, check in checks.items():
        payload = check["request"]
        response = s.post("/generate", payload)
        val = response
        try:
            for key in check["path"]:
                val = val[key]
            out[ident] = dict(present=True, value=val)
        except (KeyError, IndexError, TypeError):
            out[ident] = dict(present=False)
    return out


def main():
    spec = json.loads((BASE / "spec.json").read_bytes())
    e.need(
        sc.hash_bytes((BASE / "source.tgz").read_bytes()) == spec["archive"],
        "source checksum",
    )
    verify = spec["checks"]
    with zipfile.ZipFile(BASE / "objects.zip") as objects, e.Service() as s:
        if spec["transport"] == "legacy_ipc" and e.LANE in ("warm", "both"):
            e.need(s.args[-2:] == ["--weight-cache-transport", "vmm_fd"], s.args)
            s.args = s.args[:-2]
        e.install(json.loads((BASE / "initial.json").read_text()))
        files = e.read(e.PKG, spec["paths"])
        e.need(
            e.digest(files) == spec["steps"][0]["revision"],
            "unexpected initial package",
        )
        e.emit(
            "history_start",
            pr=spec["pr"],
            source=spec["source"],
            run=os.environ["BENCH_RUN_ID"],
            archive=spec["archive"],
            args=s.args,
        )
        runnable = [x for x in spec["steps"] if x["mode"] != "non_package"]
        for step in spec["steps"]:
            tag = step["tag"]
            if step["mode"] == "non_package":
                e.emit(
                    "history_skip",
                    tag=tag,
                    sha=step["sha"],
                    reason="outside serving package",
                )
                continue
            t = e.CLOCK()
            try:
                patch = {}
                for p, h in step["files"].items():
                    value = objects.read(h) if h else None
                    e.need(value is None or sc.hash_bytes(value) == h, p)
                    patch[p] = None if value is None else value.decode()
                if tag != "S0":
                    e.need(
                        patch and all(files.get(p) != v for p, v in patch.items()),
                        "no_changes",
                    )
                files.update(patch)
                e.need(e.digest(files) == step["revision"], "bad chain")
                action, tx = transition(s, tag, files, patch, False)
                ready = e.stamp(t)
                s.flush()
                batch = [request(s, p, n) for p, n in QUESTIONS]
                # Run the same checks on both sides of every relevant transition.
                assertions = run_assertions(s, verify)
                test_s = e.stamp(t)
                proof = s.evidence(files)
                e.need(not proof["bad_files"], proof["bad_files"])
                obs = observations(s, patch)
                e.emit(
                    "history_step",
                    tag=tag,
                    sha=step["sha"],
                    revision=step["revision"],
                    action=action,
                    tx=tx,
                    batch=batch,
                    assertions=assertions,
                    provenance=obs,
                    evidence=proof,
                    apply_s=ready,
                    test_s=test_s,
                    verified_s=e.stamp(t),
                )
            except Exception as ex:
                e.emit(
                    "history_failure", tag=tag, elapsed=e.stamp(t), reason=str(ex)[:600]
                )
                raise
        e.emit("history_end", steps=len(runnable))


if __name__ == "__main__":
    main()
