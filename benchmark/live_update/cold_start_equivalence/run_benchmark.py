#!/usr/bin/env python3
"""Portable runner for the Cold-Start Equivalence Benchmark for Iterative Agent Development."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from recompute_report import recompute, render_md
from tasks import TrajectoryStep, build_trajectory


BS1_PROMPTS = [
    "The capital of France is",
    "Explain what a CUDA Graph is in one concise sentence:",
    "Compute 19 * 23 step by step. Answer:",
]

SHARED_PREFIX = (
    "System technical specification for distributed GPU inference engines: "
    "Modern large language model serving systems combine continuous batching, "
    "paged key-value memory pools, radix prefix trees, tensor parallelism across NVLink, "
    "and captured CUDA Graphs to minimize host launch latency during autoregressive decoding. "
    "Every worker rank synchronizes collective all-reduce buffers before graph instantiation. "
) * 5

PREFIX_SUFFIX_A = "Question A: What are the three main components mentioned above? Answer:"
PREFIX_SUFFIX_B = "Question B: Why are CUDA Graphs used during autoregressive decoding? Answer:"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _free_vram_mib() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        return [int(x.strip()) for x in out.strip().splitlines() if x.strip()]
    except Exception:
        return []


def _http_post(
    url: str, path: str, data: dict, key: str | None = None, timeout: float = 360.0
) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url + path, json.dumps(data).encode("utf-8"), headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"raw_error": body}


def _http_get(
    url: str, path: str, key: str | None = None, timeout: float = 60.0
) -> dict:
    headers = {}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url + path, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.load(resp)


def _gen_probe(url: str, prompt: str, max_new_tokens: int = 16) -> dict:
    status, resp = _http_post(
        url,
        "/generate",
        {
            "text": prompt,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
            "return_logprob": True,
        },
        timeout=180.0,
    )
    assert status == 200, f"/generate failed status={status} resp={resp}"
    meta = resp["meta_info"]
    otlp = meta["output_token_logprobs"]
    return {
        "text": resp["text"],
        "token_ids": [int(item[1]) for item in otlp],
        "logprobs": [float(item[0]) for item in otlp],
        "cached_tokens": int(meta.get("cached_tokens", 0)),
        "prompt_tokens": int(meta.get("prompt_tokens", 0)),
    }


def run_probe_suite(url: str) -> dict:
    bs1 = [_gen_probe(url, p, max_new_tokens=16) for p in BS1_PROMPTS]
    prefix_first = _gen_probe(url, SHARED_PREFIX + PREFIX_SUFFIX_A, max_new_tokens=12)
    prefix_second = _gen_probe(url, SHARED_PREFIX + PREFIX_SUFFIX_B, max_new_tokens=12)
    prefix_repeat_a = _gen_probe(url, SHARED_PREFIX + PREFIX_SUFFIX_A, max_new_tokens=12)
    return {
        "bs1": bs1,
        "prefix_first": prefix_first,
        "prefix_second": prefix_second,
        "prefix_repeat_a": prefix_repeat_a,
    }


def _wait_ready(
    proc: subprocess.Popen,
    url: str,
    key: str | None,
    *,
    require_live_ready: bool,
    timeout_s: int = 600,
) -> float:
    t0 = time.monotonic()
    for _ in range(timeout_s):
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        try:
            if require_live_ready:
                info = _http_get(url, "/server_info", key=key)
                if (info.get("live_update") or {}).get("ready"):
                    return time.monotonic() - t0
            else:
                req = urllib.request.Request(url + "/health")
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    if resp.status == 200:
                        return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server did not become ready in {timeout_s}s")


def _stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
    time.sleep(3.0)


def _count_flashinfer_errors(log_path: Path, offset_bytes: int = 0) -> int:
    data = log_path.read_bytes()[offset_bytes:].decode("utf-8", "replace")
    return data.count("Disabling flashinfer allreduce fusion permanently")


def _server_env(py_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_root}:{existing}" if existing else str(py_root)
    return env


def run_live_trajectory(
    *,
    model_path: str,
    tp_size: int,
    mem_fraction_static: float,
    extra_server_args: list[str],
    base_py_root: Path,
    scratch_root: Path,
    steps: list[TrajectoryStep],
    out_dir: Path,
    boot_timeout_s: int,
) -> list[dict]:
    live_src = scratch_root / "live_src" / "python"
    shutil.copytree(base_py_root, live_src)

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(16)
    log_path = out_dir / "server_live.log"

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--tp-size",
        str(tp_size),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--admin-api-key",
        key,
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--enable-fused-qk-norm-rope",
        "--enable-live-update",
        "--weight-cache-mode",
        "daemon",
        *extra_server_args,
    ]
    log_fp = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=_server_env(live_src)
    )
    results = []

    try:
        boot_s = _wait_ready(
            proc, url, key, require_live_ready=True, timeout_s=boot_timeout_s
        )
        info = _http_get(url, "/server_info", key=key)
        cur_digest = info["live_update"]["tree_digest"]
        probe0 = run_probe_suite(url)
        fi_errs = _count_flashinfer_errors(log_path, 0)
        results.append(
            {
                "step_id": "S0",
                "title": steps[0].title,
                "domain": steps[0].domain,
                "revision_key": "R0",
                "step_s": round(boot_s, 3),
                "actual_level": "boot",
                "graph_op": "cold_boot",
                "action_ok": True,
                "expect_success": True,
                "expect_keep_radix_cache": False,
                "tree_digest": cur_digest,
                "free_vram_mib": _free_vram_mib(),
                "flashinfer_errors": fi_errs,
                "probe": probe0,
            }
        )
        print(
            f"[LIVE S0] boot={boot_s:.2f}s | fi_err={fi_errs} | "
            f"cached={probe0['prefix_first']['cached_tokens']}->{probe0['prefix_second']['cached_tokens']}",
            flush=True,
        )

        for st in steps[1:]:
            log_off = log_path.stat().st_size
            t0 = time.monotonic()
            if st.phase == "commit":
                payload = {
                    "phase": "commit",
                    "base_digest": cur_digest,
                    "files": st.patch_files,
                    "allow_fallback": st.allow_fallback,
                    "deadline_s": 300.0,
                }
            elif st.phase == "rollback":
                payload = {
                    "phase": "rollback",
                    "base_digest": cur_digest,
                    "deadline_s": 300.0,
                }
            else:
                raise ValueError(f"Unsupported phase: {st.phase}")

            http_code, rep = _http_post(
                url, "/live_update", payload, key=key, timeout=360.0
            )
            step_s = time.monotonic() - t0
            ok = bool(rep.get("success", False))
            action_ok = ok == st.expect_success
            if ok:
                cur_digest = rep["tree_digest"]
            plan_obj = rep.get("plan") or {}
            actual_level = plan_obj.get("level") or ("refused" if not ok else st.phase)
            graph_op = plan_obj.get("graph_stash_op") or ("refused" if not ok else "-")
            if st.phase == "rollback" and ok and step_s < 5.0:
                graph_op = "1slot_restore"

            probe = run_probe_suite(url)
            fi_errs = _count_flashinfer_errors(log_path, log_off)
            row = {
                "step_id": st.step_id,
                "title": st.title,
                "domain": st.domain,
                "revision_key": st.revision_key,
                "step_s": round(step_s, 3),
                "http_code": http_code,
                "success": ok,
                "error_code": rep.get("error_code", ""),
                "message": rep.get("message", ""),
                "actual_level": actual_level,
                "graph_op": graph_op,
                "action_ok": action_ok,
                "expect_success": st.expect_success,
                "expect_diverge_tokens_from": st.expect_diverge_tokens_from,
                "expect_diverge_logprobs_from": st.expect_diverge_logprobs_from,
                "expect_keep_radix_cache": st.expect_keep_radix_cache,
                "tree_digest": cur_digest,
                "seconds_detail": rep.get("seconds", {}),
                "free_vram_mib": _free_vram_mib(),
                "flashinfer_errors": fi_errs,
                "probe": probe,
            }
            results.append(row)
            print(
                f"[LIVE {st.step_id}] rev={st.revision_key} ok={ok} level={actual_level} "
                f"op={graph_op} s={step_s:.2f}s | cached={probe['prefix_first']['cached_tokens']}->"
                f"{probe['prefix_second']['cached_tokens']} | fi_err={fi_errs}",
                flush=True,
            )
    finally:
        _stop_proc(proc)
        log_fp.close()
    return results


def run_cold_oracle(
    *,
    model_path: str,
    tp_size: int,
    mem_fraction_static: float,
    extra_server_args: list[str],
    base_py_root: Path,
    scratch_root: Path,
    revisions: dict[str, dict[str, str | None]],
    out_dir: Path,
    boot_timeout_s: int,
) -> dict[str, dict]:
    oracle: dict[str, dict] = {}
    for rev_key, overlay in revisions.items():
        rev_src = scratch_root / f"cold_{rev_key}" / "python"
        shutil.copytree(base_py_root, rev_src)
        for rel, content in overlay.items():
            fp = rev_src / "sglang" / rel
            if content is None:
                if fp.exists():
                    fp.unlink()
            else:
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")

        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        log_path = out_dir / f"server_cold_{rev_key}.log"
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
            "--tp-size",
            str(tp_size),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--mem-fraction-static",
            str(mem_fraction_static),
            "--enable-fused-qk-norm-rope",
            *extra_server_args,
        ]
        log_fp = open(log_path, "wb")
        proc = subprocess.Popen(
            cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=_server_env(rev_src)
        )
        try:
            boot_s = _wait_ready(
                proc, url, key=None, require_live_ready=False, timeout_s=boot_timeout_s
            )
            probe = run_probe_suite(url)
            fi_errs = _count_flashinfer_errors(log_path, 0)
            oracle[rev_key] = {
                "revision_key": rev_key,
                "boot_s": round(boot_s, 3),
                "flashinfer_errors": fi_errs,
                "free_vram_mib": _free_vram_mib(),
                "probe": probe,
            }
            print(
                f"[COLD {rev_key}] boot={boot_s:.2f}s | cached="
                f"{probe['prefix_first']['cached_tokens']}->{probe['prefix_second']['cached_tokens']} "
                f"| fi_err={fi_errs}",
                flush=True,
            )
        finally:
            _stop_proc(proc)
            log_fp.close()
    return oracle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cold-Start Equivalence Benchmark for SGLang Live Update"
    )
    parser.add_argument("--model-path", required=True, help="HF model ID or local path")
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--mem-fraction-static", type=float, default=0.75)
    parser.add_argument("--boot-timeout-s", type=int, default=600)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--sglang-python-root",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "python",
        help="Path to SGLang's python/ directory (default: repo python/)",
    )
    parser.add_argument(
        "--extra-server-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional arguments forwarded to sglang.launch_server",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    steps, revisions = build_trajectory(args.sglang_python_root / "sglang")

    with tempfile.TemporaryDirectory(prefix="sglang_lu_equiv_") as tmpdir:
        scratch_root = Path(tmpdir)
        live_steps = run_live_trajectory(
            model_path=args.model_path,
            tp_size=args.tp_size,
            mem_fraction_static=args.mem_fraction_static,
            extra_server_args=args.extra_server_args,
            base_py_root=args.sglang_python_root,
            scratch_root=scratch_root,
            steps=steps,
            out_dir=out_dir,
            boot_timeout_s=args.boot_timeout_s,
        )
        (out_dir / "LIVE_PARTIAL.json").write_text(
            json.dumps(live_steps, indent=2), encoding="utf-8"
        )
        cold_oracle = run_cold_oracle(
            model_path=args.model_path,
            tp_size=args.tp_size,
            mem_fraction_static=args.mem_fraction_static,
            extra_server_args=args.extra_server_args,
            base_py_root=args.sglang_python_root,
            scratch_root=scratch_root,
            revisions=revisions,
            out_dir=out_dir,
            boot_timeout_s=args.boot_timeout_s,
        )

    data = {
        "model": args.model_path,
        "tp_size": args.tp_size,
        "live_steps": live_steps,
        "cold_oracle": cold_oracle,
    }
    (out_dir / "EQUIV_BENCH_RESULTS.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    summary = recompute(data)
    (out_dir / "EQUIV_BENCH_SUMMARY.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    md = render_md(data, summary)
    (out_dir / "EQUIV_BENCH_REPORT.md").write_text(md, encoding="utf-8")
    print("=== FINAL EQUIVALENCE BENCHMARK REPORT ===")
    print(md)
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
