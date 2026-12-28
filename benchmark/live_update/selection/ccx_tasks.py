#!/usr/bin/env python3
"""10-step controlled regression trajectory for Cold-Start Equivalence Benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class TrajectoryStep:
    step_id: str
    title: str
    domain: str
    phase: str  # "boot", "commit", "rollback"
    revision_key: str  # identifies unique code state for independent Cold-Start Oracle
    patch_files: dict[str, Optional[str]]  # relative to python/sglang/
    allow_fallback: bool = False
    expect_success: bool = True
    expect_level: Optional[str] = None
    expect_diverge_tokens_from: Optional[str] = None
    expect_diverge_logprobs_from: Optional[str] = None
    expect_keep_radix_cache: bool = False


def build_trajectory(
    sglang_pkg_root: Path,
) -> tuple[list[TrajectoryStep], dict[str, dict[str, Optional[str]]]]:
    """Return ``(steps, cumulative_overlays_by_revision)`` validated against ``sglang_pkg_root``."""
    rel_triton = "kernels/ops/attention/table_qk_norm_rope.py"
    rel_argmax = "kernels/jit/csrc/sampling/argmax.cuh"
    rel_sampler = "srt/layers/sampler.py"
    rel_logits = "srt/layers/logits_processor.py"
    rel_helper = "srt/layers/_bench_scale_helper.py"

    orig_triton = (sglang_pkg_root / rel_triton).read_text(encoding="utf-8")
    orig_argmax = (sglang_pkg_root / rel_argmax).read_text(encoding="utf-8")
    orig_sampler = (sglang_pkg_root / rel_sampler).read_text(encoding="utf-8")
    orig_logits = (sglang_pkg_root / rel_logits).read_text(encoding="utf-8")

    # S1: Triton shape-threshold + launch tuning
    t_anchor_1 = """    elif T * num_heads <= 1024:
        heads_per_program, num_warps = 1, 1"""
    assert t_anchor_1 in orig_triton, "Missing S1 anchor in table_qk_norm_rope.py"
    triton_s1 = orig_triton.replace(
        t_anchor_1,
        """    elif T * num_heads <= 512:
        heads_per_program, num_warps = 1, 1""",
        1,
    )
    t_anchor_1b = "        num_warps=num_warps,\n    )"
    assert t_anchor_1b in triton_s1, "Missing S1b anchor in table_qk_norm_rope.py"
    triton_s1 = triton_s1.replace(
        t_anchor_1b,
        "        num_warps=num_warps,\n        num_stages=2,\n    )",
        1,
    )

    # S2: Triton kernel body bug (RoPE rotation sign flip — execution witness)
    t_anchor_2a = "        o1 = tl.fma(x1, cos, -mul_rn_f32(x2, sin))"
    t_anchor_2b = "        o1 = x1 * cos - x2 * sin"
    assert t_anchor_2a in triton_s1 and t_anchor_2b in triton_s1, (
        "Missing S2 anchors in table_qk_norm_rope.py"
    )
    triton_s2 = triton_s1.replace(
        t_anchor_2a,
        "        o1 = tl.fma(x1, cos, mul_rn_f32(x2, sin))",
        1,
    ).replace(
        t_anchor_2b,
        "        o1 = x1 * cos + x2 * sin",
        1,
    )

    # S4: Native CUDA JIT .cuh threadblock tuning (kArgMaxThreads 512 -> 256)
    a_anchor_4 = "inline constexpr uint32_t kArgMaxThreads = 512;"
    assert a_anchor_4 in orig_argmax, "Missing S4 anchor in argmax.cuh"
    argmax_s4 = orig_argmax.replace(
        a_anchor_4,
        "inline constexpr uint32_t kArgMaxThreads = 256;",
        1,
    )

    # S5: Native CUDA JIT .cuh bug (index bit-0 flip — native execution witness)
    a_anchor_5a = "        static_cast<IdxType*>(params.output)[token_id] = static_cast<IdxType>(max_idx);"
    a_anchor_5b = "    static_cast<IdxType*>(params.output)[token_id] = static_cast<IdxType>(~static_cast<uint32_t>(payload));"
    assert a_anchor_5a in argmax_s4 and a_anchor_5b in argmax_s4, (
        "Missing S5 anchors in argmax.cuh"
    )
    argmax_s5 = argmax_s4.replace(
        a_anchor_5a,
        "        static_cast<IdxType*>(params.output)[token_id] = static_cast<IdxType>(max_idx ^ 1u);",
        1,
    ).replace(
        a_anchor_5b,
        "    static_cast<IdxType*>(params.output)[token_id] = static_cast<IdxType>((~static_cast<uint32_t>(payload)) ^ 1u);",
        1,
    )

    # S7: Runtime Sampler.forward optimization
    s_anchor_7 = """            if return_logprob:
                original_logprobs = logprobs = torch.nn.functional.log_softmax(
                    logits, dim=-1
                )"""
    assert s_anchor_7 in orig_sampler, "Missing S7 anchor in sampler.py"
    sampler_s7 = orig_sampler.replace(
        s_anchor_7,
        """            if return_logprob:
                logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
                if SGLANG_RETURN_ORIGINAL_LOGPROB:
                    original_logprobs = logprobs""",
        1,
    )

    # S8: Semantic logprob-only shift probe (greedy tokens identical, logprobs shifted > 0.5)
    s_anchor_8 = """            if return_logprob:
                logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
                if SGLANG_RETURN_ORIGINAL_LOGPROB:
                    original_logprobs = logprobs"""
    assert s_anchor_8 in sampler_s7
    sampler_s8 = sampler_s7.replace(
        s_anchor_8,
        """            if return_logprob:
                logprobs = torch.nn.functional.log_softmax(logits * 0.5, dim=-1)
                if SGLANG_RETURN_ORIGINAL_LOGPROB:
                    original_logprobs = logprobs""",
        1,
    )

    # S9: Structural cross-file edit adding a brand-new helper module (triggers WARM_RESTART)
    helper_s9 = '''"""Helper extracted during iterative agent development."""

from __future__ import annotations

from typing import Optional
import torch


def maybe_scale_logits(
    logits: torch.Tensor, logit_scale: Optional[float]
) -> torch.Tensor:
    if logit_scale is not None and logit_scale != 1.0:
        logits.mul_(logit_scale)
    return logits
'''
    l_anchor_9 = """def apply_logit_scale(
    logits: torch.Tensor, logit_scale: Optional[float]
) -> torch.Tensor:
    \"\"\"Scale ``logits`` in place by ``logit_scale``. None and 1.0 leave them as they are
    without launching a kernel (many models pass 1.0 as their default scale).\"\"\"
    if logit_scale is not None and logit_scale != 1.0:
        logits.mul_(logit_scale)
    return logits"""
    assert l_anchor_9 in orig_logits, "Missing S9 anchor in logits_processor.py"
    logits_s9 = orig_logits.replace(
        l_anchor_9,
        """def apply_logit_scale(
    logits: torch.Tensor, logit_scale: Optional[float]
) -> torch.Tensor:
    \"\"\"Scale ``logits`` in place by ``logit_scale`` via extracted helper.\"\"\"
    from sglang.srt.layers._bench_scale_helper import maybe_scale_logits

    return maybe_scale_logits(logits, logit_scale)""",
        1,
    )

    # S10: Negative Guard Probe (unsafe signature mutation on Sampler.forward w/ allow_fallback=False)
    s_anchor_10 = """    def forward(
        self,
        logits_output: LogitsProcessorOutput,"""
    assert s_anchor_10 in sampler_s7, "Missing S10 anchor in sampler.py"
    sampler_s10_bad = sampler_s7.replace(
        s_anchor_10,
        """    def forward(
        self,
        logits_output: LogitsProcessorOutput,
        _unsafe_bench_arg: int,""",
        1,
    )

    steps = [
        TrajectoryStep(
            step_id="S0",
            title="Baseline clean startup",
            domain="baseline",
            phase="boot",
            revision_key="R0",
            patch_files={},
        ),
        TrajectoryStep(
            step_id="S1",
            title="Triton kernel launch & threshold tuning (table_qk_norm_rope.py)",
            domain="triton_kernel",
            phase="commit",
            revision_key="R1",
            patch_files={rel_triton: triton_s1},
            expect_level="Model Forward",
        ),
        TrajectoryStep(
            step_id="S2",
            title="Triton RoPE sign bug injection (Execution Witness)",
            domain="triton_kernel_witness",
            phase="commit",
            revision_key="R2",
            patch_files={rel_triton: triton_s2},
            expect_level="Model Forward",
            expect_diverge_tokens_from="R1",
        ),
        TrajectoryStep(
            step_id="S3",
            title="Fast 1-slot CUDA Graph rollback S2 -> S1",
            domain="rollback_1slot",
            phase="rollback",
            revision_key="R1",
            patch_files={},
            expect_level="Model Forward",
        ),
        TrajectoryStep(
            step_id="S4",
            title="CUDA JIT .cuh threadblock tuning (argmax.cuh 512->256)",
            domain="cuda_jit_kernel",
            phase="commit",
            revision_key="R4",
            patch_files={rel_argmax: argmax_s4},
            expect_level="Model Forward",
        ),
        TrajectoryStep(
            step_id="S5",
            title="CUDA JIT .cuh index bug injection (Native Execution Witness)",
            domain="cuda_jit_witness",
            phase="commit",
            revision_key="R5",
            patch_files={rel_argmax: argmax_s5},
            expect_level="Model Forward",
            expect_diverge_tokens_from="R4",
        ),
        TrajectoryStep(
            step_id="S6",
            title="0-dlopen 1-slot CUDA Graph rollback S5 -> S4",
            domain="rollback_1slot",
            phase="rollback",
            revision_key="R4",
            patch_files={},
            expect_level="Model Forward",
        ),
        TrajectoryStep(
            step_id="S7",
            title="Runtime Sampler.forward optimization (#53941 path)",
            domain="runtime_sampling",
            phase="commit",
            revision_key="R7",
            patch_files={rel_sampler: sampler_s7},
            expect_level="Runtime",
        ),
        TrajectoryStep(
            step_id="S8",
            title="Semantic logprob-only shift probe (Logprob Oracle Witness)",
            domain="runtime_logprob_witness",
            phase="commit",
            revision_key="R8",
            patch_files={rel_sampler: sampler_s8},
            expect_level="Runtime",
            expect_diverge_logprobs_from="R7",
        ),
        TrajectoryStep(
            step_id="S9",
            title="Cross-file refactor adding new helper module (WARM_RESTART w/ WeightCache)",
            domain="structural_warm_restart",
            phase="commit",
            revision_key="R9",
            patch_files={
                rel_sampler: sampler_s7,
                rel_helper: helper_s9,
                rel_logits: logits_s9,
            },
            allow_fallback=True,
            expect_level="warm restart",
        ),
        TrajectoryStep(
            step_id="S10",
            title="Negative Guard Probe: unsafe Sampler.forward signature change (REFUSED)",
            domain="negative_safety_guard",
            phase="commit",
            revision_key="R9",
            patch_files={rel_sampler: sampler_s10_bad},
            allow_fallback=False,
            expect_success=False,
            expect_keep_radix_cache=True,
        ),
    ]

    revisions: dict[str, dict[str, Optional[str]]] = {
        "R0": {},
        "R1": {rel_triton: triton_s1},
        "R2": {rel_triton: triton_s2},
        "R4": {rel_triton: triton_s1, rel_argmax: argmax_s4},
        "R5": {rel_triton: triton_s1, rel_argmax: argmax_s5},
        "R7": {rel_triton: triton_s1, rel_argmax: argmax_s4, rel_sampler: sampler_s7},
        "R8": {rel_triton: triton_s1, rel_argmax: argmax_s4, rel_sampler: sampler_s8},
        "R9": {
            rel_triton: triton_s1,
            rel_argmax: argmax_s4,
            rel_sampler: sampler_s7,
            rel_helper: helper_s9,
            rel_logits: logits_s9,
        },
    }
    return steps, revisions


if __name__ == "__main__":
    import sys

    pkg_root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[3] / "python" / "sglang"
    )
    steps, revs = build_trajectory(pkg_root)
    print(
        f"TASKS_VALIDATED: {len(steps)} steps, {len(revs)} unique cold-start revisions"
    )
    for s in steps:
        print(f"  {s.step_id:3s} | {s.phase:8s} | rev={s.revision_key} | {s.title}")
