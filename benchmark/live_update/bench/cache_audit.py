"""Two distinct comparisons. Cold versus repeated input is not a lane comparison."""

import json
import math


def differences(a, b):
    left = a["ids"]
    right = b["ids"]
    first = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)
    if first is None and len(left) != len(right):
        first = min(len(left), len(right))
    return dict(
        same_tokens=left == right,
        same_text=a["text"] == b["text"],
        diff_pos_1based=first + 1 if first is not None else None,
        left_id=left[first] if first is not None and first < len(left) else None,
        right_id=right[first] if first is not None and first < len(right) else None,
    )


def audit(root, lanes, steps, tolerance):
    by_lane = {}
    for lane in lanes:
        f = root / lane / "events.jsonl"
        entries = (
            [json.loads(line) for line in f.read_text().splitlines()]
            if f.exists()
            else []
        )
        by_lane[lane] = {r["tag"]: r for r in entries if r["event"] == "step"}
    within = []
    against = []
    for item in steps:
        tag = item["tag"]
        lane = item["lane"]
        entry = by_lane[lane].get(tag)
        ref = by_lane["cold"].get(tag)
        if entry is not None and len(entry["batch"]) >= 2:
            a, b = entry["batch"][:2]
            diff = differences(a, b)
            common = (
                diff["diff_pos_1based"] - 1
                if diff["diff_pos_1based"]
                else len(a["ids"])
            )
            errs = [
                abs(x - y)
                for x, y in zip(a["lp"][:common], b["lp"][:common])
                if x is not None and y is not None
            ]
            within.append(
                dict(
                    lane=lane,
                    tag=tag,
                    empty_hits=a["hits"],
                    repeat_hits=b["hits"],
                    identical_prefix_tokens=common,
                    max_lp_delta_before_divergence=max(errs, default=None),
                    **diff,
                    raw_problems=json.dumps(entry["problems"]),
                    raw_warnings=json.dumps(entry.get("warnings", [])),
                )
            )
        if lane == "cold":
            continue
        for k, key in enumerate(
            ["fresh", "repeated", "new_prompt", "plain", "profile"]
        ):
            if key == "profile" and tag not in ("S2", "S3", "S4"):
                continue
            row = dict(
                lane=lane,
                tag=tag,
                request=key,
                available=False,
                source_equal=None,
                cache_equal=None,
                prompt_equal=None,
                oracle_hits=None,
                observed_hits=None,
                same_tokens=None,
                same_text=None,
                diff_pos_1based=None,
                left_id=None,
                right_id=None,
                max_lp_delta=None,
                max_requested_delta=None,
                mean_equal=None,
                matched=False,
            )
            against.append(row)
            if entry is None or ref is None:
                continue
            if k < 3 and min(len(entry["batch"]), len(ref["batch"])) <= k:
                continue
            a = ref["batch"][k] if k < 3 else ref.get(key)
            b = entry["batch"][k] if k < 3 else entry.get(key)
            if not a or not b:
                continue
            row.update(
                available=True,
                source_equal=ref["revision"] == entry["revision"],
                cache_equal=a["hits"] == b["hits"],
                prompt_equal=a["prompt"] == b["prompt"],
                oracle_hits=a["hits"],
                observed_hits=b["hits"],
                **differences(a, b),
            )
            if k < 3:

                def error(xs, ys):
                    if (
                        len(xs) != len(ys)
                        or not xs
                        or any(x is None or not math.isfinite(x) for x in xs + ys)
                    ):
                        return None
                    return max(abs(x - y) for x, y in zip(xs, ys))

                def requested(data):
                    return [x for group in data["requested"] for x in group]

                row.update(
                    max_lp_delta=error(a["lp"], b["lp"]),
                    max_requested_delta=error(requested(a), requested(b)),
                    mean_equal=a["present"] == b["present"]
                    and (
                        not a["present"]
                        or a["mean"] is not None
                        and b["mean"] is not None
                        and abs(a["mean"] - b["mean"]) <= tolerance
                    ),
                )
            scores_ok = (
                k >= 3
                or row["mean_equal"]
                and all(
                    row[f] is not None and row[f] <= tolerance
                    for f in ["max_lp_delta", "max_requested_delta"]
                )
            )
            row["matched"] = bool(
                scores_ok
                and all(
                    row[f]
                    for f in [
                        "source_equal",
                        "cache_equal",
                        "prompt_equal",
                        "same_tokens",
                        "same_text",
                    ]
                )
            )
    return within, against


def describe(within, against, names):
    report = [
        "",
        "## 两种前缀对照",
        "",
        "同一服务里，首次请求与缓存命中请求的模型输入状态不同。这里单列其输出变化。初版作业 3899295 将这种变化报为错误，复核时保留原始状态并单列已确认的告警。后续两次完整作业在采集时直接保留了告警。保留全部请求，不放宽分数阈值。没有实际命中或调用顺序不一致仍然失败。",
        "",
        "| 路线 | 首次与复用的命中数 | 跨状态 token 变化次数 | 首次分歧位置和 token ID |",
        "|---|---|---:|---|",
    ]
    for lane, name in names.items():
        rows = [r for r in within if r["lane"] == lane]
        count = sum(not r["same_tokens"] for r in rows)
        changes = sorted(
            {
                f"第 {r['diff_pos_1based']} 位，{r['left_id']} → {r['right_id']}"
                for r in rows
                if not r["same_tokens"]
            }
        )
        hits = sorted({f"{r['empty_hits']} / {r['repeat_hits']}" for r in rows})
        report.append(
            f"| {name} | {', '.join(hits) or '—'} | {count}/{len(rows)} | {', '.join(changes) or '—'} |"
        )
    report += [
        "",
        "独立冷启动按同版本、同请求顺序、同缓存命中数量逐条配对。首次只与首次比，重复只与重复比。普通请求和 profiler 请求核对文本和 token，打分请求还核对生成分数、指定列和平均值。",
        "",
        "| 路线 | 首次通过 | 重复通过 | 新输入通过 | 普通生成通过 | profiler 请求通过 | 最大分数误差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lane, name in names.items():
        if lane == "cold":
            continue
        rows = [r for r in against if r["lane"] == lane]
        groups = [
            [r for r in rows if r["request"] == key]
            for key in ["fresh", "repeated", "new_prompt", "plain", "profile"]
        ]
        counts = [
            f"{sum(r['matched'] for r in group)}/{len(group)}" for group in groups
        ]
        errors = [
            r[k]
            for r in rows
            for k in ["max_lp_delta", "max_requested_delta"]
            if r[k] is not None
        ]
        report.append(
            "| "
            + name
            + " | "
            + " | ".join(counts)
            + " | "
            + (f"{max(errors):.6g}" if errors else "—")
            + " |"
        )
    report += [
        "",
        "可复查 [跨状态差异](cross_prefix.csv) 与 [同状态逐请求结果](matched_prefix.csv)。",
    ]
    return "\n".join(report) + "\n"
