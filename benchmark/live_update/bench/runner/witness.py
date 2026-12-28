"""Response-level invariants and rank-specific kernel launch evidence."""

import gzip
import json
import math
import re
from pathlib import Path

from . import scenario as sc


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalize(obj, scores=True):
    meta = obj["meta_info"]
    ids = obj["output_ids"]
    require(
        len(ids) == sc.N and all(type(x) is int and x >= 0 for x in ids),
        "incomplete output",
    )
    out = dict(
        ids=ids,
        text=obj.get("text"),
        hits=meta.get("cached_tokens"),
        prompt=meta.get("prompt_tokens"),
        mean=meta.get(sc.MEAN),
        present=sc.MEAN in meta,
    )
    if scores:
        pairs = meta["output_token_logprobs"]
        require([p[1] for p in pairs] == ids, "chosen token alignment")
        out["lp"] = [p[0] for p in pairs]
        wanted = [*sc.MARKERS, sc.CONTROL]
        requested = meta["output_token_ids_logprobs"]
        require(len(requested) == sc.N, "missing requested positions")
        require(
            all([p[1] for p in row] == wanted for row in requested),
            "requested token order",
        )
        out["requested"] = [[p[0] for p in row] for row in requested]
    return out


def check_batch(step, batch, plain):
    require(len(batch) == len(sc.PROMPTS), "missing request")
    require(not plain["present"], "unexpected mean without logprob request")
    for item in batch:
        require(
            len(item["lp"]) == len(item["ids"]) == len(item["requested"]) == sc.N,
            "incomplete positions",
        )
        require(
            all(math.isfinite(x) for x in item["lp"]), "nonfinite generated token score"
        )
        if step == "S0":
            require(not item["present"], "unexpected score before feature")
        else:
            expected = math.fsum(item["lp"]) / len(item["lp"])
            require(
                item["present"] and math.isclose(item["mean"], expected, abs_tol=1e-7),
                "ranking score",
            )
        masked = step not in ("S0", "S1")
        if masked:
            require(
                not set(item["ids"]).intersection(sc.MARKERS),
                "reasoning marker emitted",
            )
        for left, right, control in item["requested"]:
            require(
                math.isfinite(control) and -10000 < control <= 0.001,
                "ordinary token changed to invalid score",
            )
            for target in (left, right):
                require(
                    target is not None and math.isfinite(target),
                    "ambiguous absent or nonfinite marker score",
                )
                require(
                    (target < -10000) == masked,
                    "delimiter suppression did not match the revision",
                )
    require(
        batch[0]["hits"] == 0 and batch[1]["hits"] > batch[0]["hits"],
        "no controlled prefix reuse",
    )
    # Cache state is a controlled input. Cross-state drift is reported separately.
    return batch[0]["ids"] != batch[1]["ids"]


def traces(folder):
    records = []
    for path in sorted(Path(folder).glob("*.trace.json*")):
        rank = re.search(r"TP-(\d+)", path.name)
        if not rank:
            continue
        data = path.read_bytes()
        body = json.loads(
            gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data
        )
        kernels = [
            e
            for e in body["traceEvents"]
            if e.get("cat") == "kernel"
            and "argmax_kernel" in e.get("name", "")
            and "sglang" in e.get("name", "")
        ]
        records.append(
            dict(
                rank=int(rank[1]),
                count=len(kernels),
                trace=path.name,
                blocks=[e.get("args", {}).get("block") for e in kernels],
                names=sorted({e["name"] for e in kernels}),
                sha256=sc.hash_bytes(data),
            )
        )
    return records


def check_launch(records, size):
    require(sorted(r["rank"] for r in records) == [0, 1], "missing TP trace")
    for record in records:
        require(
            record["count"] >= 1 and record["count"] == len(record["blocks"]),
            "no matching kernel event",
        )
        require(
            all(block == [size, 1, 1] for block in record["blocks"]),
            "wrong argmax launch",
        )
