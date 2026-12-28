"""Compact trace pointers and refusal evidence. Never substitute these for raw events."""

import json
import math

from runner import scenario as sc
from runner.witness import traces


def tables(root, lanes, read_events):
    kernel = []
    controls = []
    features = []
    for lane in lanes:
        records = read_events(root / lane)
        for step in (r for r in records if r.get("event") == "step"):
            for i, request in enumerate(step["batch"]):
                scores = request["lp"]
                observed = request["mean"]
                computed = (
                    math.fsum(scores) / len(scores)
                    if scores and all(v is not None for v in scores)
                    else None
                )
                values = request["requested"]
                first = values[0] if values else (None, None, None)
                features.append(
                    dict(
                        lane=lane,
                        tag=step["tag"],
                        request=i + 1,
                        hits=request["hits"],
                        prompt=request["prompt"],
                        ids=request["ids"],
                        mean_present=request["present"],
                        mean_observed=observed,
                        mean_computed=computed,
                        mean_error=abs(computed - observed)
                        if computed is not None and observed is not None
                        else None,
                        first_open_lp=first[0],
                        first_close_lp=first[1],
                        first_control_lp=first[2],
                        delimiter_scores=len(values) * 2,
                        finite_suppressed_scores=sum(
                            v is not None and math.isfinite(v) and v < -10000
                            for row in values
                            for v in row[:2]
                        ),
                    )
                )
        for tag, size in sc.PROFILED.items():
            event = next(
                (r for r in records if r.get("event") == "step" and r["tag"] == tag), {}
            )
            try:
                raw = traces(root / lane / tag)
            except (KeyError, ValueError, TypeError, OSError, EOFError):
                raw = []
            for rank in (0, 1):
                present = [e for e in raw if e["rank"] == rank]
                item = present[0] if len(present) == 1 else {}
                blocks = item.get("blocks", [])
                kernel.append(
                    dict(
                        lane=lane,
                        tag=tag,
                        rank=rank,
                        expected_block=size,
                        observed_calls=item.get("count"),
                        recorded_shapes=json.dumps(blocks),
                        launches_verified=bool(blocks)
                        and all(shape == [size, 1, 1] for shape in blocks)
                        and raw == event.get("traces")
                        and sorted(r["rank"] for r in raw) == [0, 1],
                        names=json.dumps(item.get("names")),
                        raw_trace=item.get("trace"),
                        sha256=item.get("sha256"),
                    )
                )
        if lane in ("live", "both"):
            c = next((r for r in records if r["event"] == "controls"), {})
            for name in ("unchanged", "invalid"):
                tx = c.get(name, {})
                controls.append(
                    dict(
                        lane=lane,
                        case=name,
                        phase=tx.get("phase"),
                        success=tx.get("success"),
                        code=tx.get("error_code"),
                        diagnostics=tx.get("codes"),
                        seconds=tx.get("wall"),
                        combined_seconds=c.get("seconds"),
                        undo_depth=c.get("depth"),
                        before=c.get("before"),
                        after=c.get("after"),
                        kept=c.get("ok"),
                    )
                )
    return kernel, controls, features
