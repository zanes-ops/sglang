#!/usr/bin/env python3
"""Standalone offline verifier and Markdown report generator for EQUIV_BENCH_RESULTS.json.

Uses only the Python standard library so all parity and timing metrics can be
recomputed independently without a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def compare_probes(
    live_probe: dict,
    cold_probe: dict,
    *,
    keep_radix_cache: bool = False,
    tol: float = 1e-6,
) -> dict:
    tok_total = 0
    tok_mismatch = 0
    lp_total = 0
    lp_mismatch = 0
    max_lp_diff = 0.0

    for a, b in zip(live_probe["bs1"], cold_probe["bs1"]):
        t_a, t_b = a["token_ids"], b["token_ids"]
        l_a, l_b = a["logprobs"], b["logprobs"]
        assert len(t_a) == len(t_b) and len(l_a) == len(l_b)
        for x, y in zip(t_a, t_b):
            tok_total += 1
            if x != y:
                tok_mismatch += 1
        for x, y in zip(l_a, l_b):
            lp_total += 1
            d = abs(float(x) - float(y))
            if d > max_lp_diff:
                max_lp_diff = d
            if d > tol:
                lp_mismatch += 1

    pairs = (
        [
            ("prefix_first", "prefix_repeat_a"),
            ("prefix_second", "prefix_second"),
            ("prefix_repeat_a", "prefix_repeat_a"),
        ]
        if keep_radix_cache
        else [
            ("prefix_first", "prefix_first"),
            ("prefix_second", "prefix_second"),
            ("prefix_repeat_a", "prefix_repeat_a"),
        ]
    )
    for lkey, ckey in pairs:
        a = live_probe[lkey]
        b = cold_probe[ckey]
        for x, y in zip(a["token_ids"], b["token_ids"]):
            tok_total += 1
            if x != y:
                tok_mismatch += 1
        for x, y in zip(a["logprobs"], b["logprobs"]):
            lp_total += 1
            d = abs(float(x) - float(y))
            if d > max_lp_diff:
                max_lp_diff = d
            if d > tol:
                lp_mismatch += 1

    return {
        "tok_total": tok_total,
        "tok_mismatch": tok_mismatch,
        "lp_total": lp_total,
        "lp_mismatch": lp_mismatch,
        "max_lp_diff": round(max_lp_diff, 8),
        "live_first_cached_tokens": live_probe["prefix_first"]["cached_tokens"],
        "live_second_cached_tokens": live_probe["prefix_second"]["cached_tokens"],
        "cold_first_cached_tokens": cold_probe["prefix_first"]["cached_tokens"],
        "cold_second_cached_tokens": cold_probe["prefix_second"]["cached_tokens"],
    }


def recompute(data: dict) -> dict:
    cold_by_rev = data["cold_oracle"]
    rows = []
    tot_tok = 0
    tot_tok_mis = 0
    tot_lp = 0
    tot_lp_mis = 0
    all_passed = True

    live_boot_s = data["live_steps"][0]["step_s"]
    live_iter_s = 0.0
    cold_boot_s = cold_by_rev["R0"]["boot_s"]
    cold_iter_s = 0.0
    warm_restart_ref_s = None

    for st in data["live_steps"]:
        sid = st["step_id"]
        rev = st["revision_key"]
        cold = cold_by_rev[rev]
        cmp = compare_probes(
            st["probe"],
            cold["probe"],
            keep_radix_cache=bool(st.get("expect_keep_radix_cache")),
        )

        if sid == "S0":
            radix_ok = (
                cmp["live_first_cached_tokens"] == 0
                and cmp["live_second_cached_tokens"] > 0
            )
        elif st["expect_keep_radix_cache"]:
            radix_ok = (
                cmp["live_first_cached_tokens"] > 0
                and cmp["live_second_cached_tokens"] > 0
            )
        else:
            radix_ok = (
                cmp["live_first_cached_tokens"] == 0
                and cmp["live_second_cached_tokens"] > 0
            )

        witness_ok = True
        witness_note = "-"
        if st.get("expect_diverge_tokens_from"):
            base_rev = st["expect_diverge_tokens_from"]
            dcmp = compare_probes(st["probe"], cold_by_rev[base_rev]["probe"])
            witness_ok = dcmp["tok_mismatch"] > 0
            witness_note = (
                f"tok_diff_vs_{base_rev}={dcmp['tok_mismatch']}/{dcmp['tok_total']}"
            )
        elif st.get("expect_diverge_logprobs_from"):
            base_rev = st["expect_diverge_logprobs_from"]
            dcmp = compare_probes(st["probe"], cold_by_rev[base_rev]["probe"])
            witness_ok = dcmp["tok_mismatch"] == 0 and dcmp["max_lp_diff"] > 0.5
            witness_note = (
                f"tok_diff={dcmp['tok_mismatch']}, "
                f"max_lp_diff_vs_{base_rev}={dcmp['max_lp_diff']:.3f}"
            )

        step_ok = (
            st["action_ok"]
            and cmp["tok_mismatch"] == 0
            and cmp["lp_mismatch"] == 0
            and radix_ok
            and witness_ok
            and st["flashinfer_errors"] == 0
        )
        if not step_ok:
            all_passed = False

        tot_tok += cmp["tok_total"]
        tot_tok_mis += cmp["tok_mismatch"]
        tot_lp += cmp["lp_total"]
        tot_lp_mis += cmp["lp_mismatch"]

        if sid != "S0":
            live_iter_s += st["step_s"]
            if st["expect_success"]:
                cold_iter_s += cold["boot_s"]
            if st["actual_level"] == "warm_restart":
                warm_restart_ref_s = st["step_s"]

        rows.append(
            {
                "step_id": sid,
                "title": st["title"],
                "revision": rev,
                "actual_level": st["actual_level"],
                "graph_op": st.get("graph_op", "-"),
                "live_s": round(st["step_s"], 2),
                "cold_s": round(cold["boot_s"], 2)
                if (sid == "S0" or st["expect_success"])
                else 0.0,
                "tok_match": f"{cmp['tok_total'] - cmp['tok_mismatch']}/{cmp['tok_total']}",
                "lp_match": f"{cmp['lp_total'] - cmp['lp_mismatch']}/{cmp['lp_total']}",
                "max_lp_diff": cmp["max_lp_diff"],
                "radix_first_second": f"{cmp['live_first_cached_tokens']}->{cmp['live_second_cached_tokens']}",
                "radix_ok": radix_ok,
                "witness_note": witness_note,
                "witness_ok": witness_ok,
                "step_ok": step_ok,
            }
        )

    n_code_iters = sum(1 for st in data["live_steps"][1:] if st["expect_success"])
    return {
        "all_passed": all_passed,
        "total_tokens_checked": tot_tok,
        "total_token_mismatches": tot_tok_mis,
        "total_logprobs_checked": tot_lp,
        "total_logprob_mismatches": tot_lp_mis,
        "live_boot_s": round(live_boot_s, 2),
        "live_iter_s": round(live_iter_s, 2),
        "live_total_s": round(live_boot_s + live_iter_s, 2),
        "cold_boot_s": round(cold_boot_s, 2),
        "cold_iter_s": round(cold_iter_s, 2),
        "cold_total_s": round(cold_boot_s + cold_iter_s, 2),
        "iter_speedup_vs_cold": round(cold_iter_s / max(live_iter_s, 1e-6), 2),
        "total_speedup_vs_cold": round(
            (cold_boot_s + cold_iter_s) / max(live_boot_s + live_iter_s, 1e-6), 2
        ),
        "warm_restart_only_est_iter_s": round(warm_restart_ref_s * n_code_iters, 2)
        if warm_restart_ref_s
        else None,
        "rows": rows,
    }


def render_md(data: dict, summary: dict) -> str:
    lines = [
        "# Cold-Start Equivalence Benchmark for Iterative Agent Development",
        "",
        f"- Model: `{data['model']}` (TP={data['tp_size']}, CUDA Graphs ON, Radix Cache ON, Weight Cache Daemon ON)",
        f"- Overall PASS: **`{summary['all_passed']}`**",
        f"- Token ID Equivalence vs Independent Cold Start: **`{summary['total_tokens_checked'] - summary['total_token_mismatches']}/{summary['total_tokens_checked']}`**",
        f"- Logprob Equivalence vs Independent Cold Start: **`{summary['total_logprobs_checked'] - summary['total_logprob_mismatches']}/{summary['total_logprobs_checked']}`**",
        f"- Iteration Wait Time (S1..S10): Cold Restart **`{summary['cold_iter_s']} s`** vs Live Update + WC **`{summary['live_iter_s']} s`** (**`{summary['iter_speedup_vs_cold']}x`** speedup)",
        f"- End-to-End Wait Time (incl. S0 Boot): Cold Restart **`{summary['cold_total_s']} s`** vs Live Update + WC **`{summary['live_total_s']} s`** (**`{summary['total_speedup_vs_cold']}x`** speedup)",
        "",
        "| Step | Revision | Level / Op | Live (s) | Cold (s) | Token Match | Logprob Match | Radix (1st->2nd) | Witness | PASS |",
        "|---|---|---|---:|---:|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        op = (
            f"{r['actual_level']} ({r['graph_op']})"
            if r["graph_op"] and r["graph_op"] != "-"
            else r["actual_level"]
        )
        lines.append(
            f"| {r['step_id']} | {r['revision']} | {op} | {r['live_s']:.2f} | {r['cold_s']:.2f} | "
            f"{r['tok_match']} | {r['lp_match']} | {r['radix_first_second']} | {r['witness_note']} | "
            f"{'PASS' if r['step_ok'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    in_json = Path(sys.argv[1])
    data = json.loads(in_json.read_text(encoding="utf-8"))
    summary = recompute(data)
    md = render_md(data, summary)
    if len(sys.argv) >= 3:
        Path(sys.argv[2]).write_text(md, encoding="utf-8")
    print(md)
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
