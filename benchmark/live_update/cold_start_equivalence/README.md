# Cold-Start Equivalence Benchmark for Iterative Agent Development

End-to-end equivalence and iteration-latency benchmark for `sglang.srt.live_update` (`#55337`).

Instead of replaying squashed final PR diffs or no-op edits, this suite runs a **10-step iterative agent development trajectory** on a live serving engine (production CUDA Graphs, Radix Cache, and `WeightCacheDaemon` enabled) and verifies every single step against an **independent Cold-Start Oracle** (`--enable-live-update` off, `--weight-cache-mode off`) running the exact same code revision.

## Trajectory Overview

| Step | Domain | Target File | Expected Action | Verification Role |
|---|---|---|---|---|
| `S0` | Baseline | — | Boot | Baseline cold-start reference |
| `S1` | Triton kernel tuning | `kernels/ops/attention/table_qk_norm_rope.py` | `MODEL_FORWARD` | Shape threshold & `num_stages` tuning matches Cold `R1` |
| `S2` | Triton execution witness | `kernels/ops/attention/table_qk_norm_rope.py` | `MODEL_FORWARD` | RoPE rotation sign flip — must diverge from `R1` & match Cold `R2` |
| `S3` | Fast 1-slot rollback | `S2 -> S1` | `MODEL_FORWARD` (restore) | 0-recapture rollback restores `R1` & invalidates `R2` Radix prefix |
| `S4` | CUDA JIT `.cuh` tuning | `kernels/jit/csrc/sampling/argmax.cuh` | `MODEL_FORWARD` | `kArgMaxThreads` `512 -> 256` nvcc recompile matches Cold `R4` |
| `S5` | CUDA JIT witness | `kernels/jit/csrc/sampling/argmax.cuh` | `MODEL_FORWARD` | Index bit-0 flip — must diverge from `R4` & match Cold `R5` |
| `S6` | 0-dlopen 1-slot rollback | `S5 -> S4` | `MODEL_FORWARD` (restore) | 0-recapture rollback restores `R4` & invalidates `R5` Radix prefix |
| `S7` | Runtime sampling (`#53941`) | `srt/layers/sampler.py` | `RUNTIME` | Sub-second in-place swap, 0 recaptures, matches Cold `R7` |
| `S8` | Logprob-only witness | `srt/layers/sampler.py` | `RUNTIME` | Greedy tokens unchanged, logprobs shifted > 0.5 & match Cold `R8` |
| `S9` | Structural refactor | new helper + `srt/layers/logits_processor.py` | `WARM_RESTART` | HTTP stays up, workers respawn reusing `WeightCacheDaemon` |
| `S10` | Negative safety guard | `srt/layers/sampler.py` (signature change) | Refused (`allow_fallback=False`) | Blocked before mutation; `R9` Radix prefix stays cached (`> 0`) |

## Hard Invariants Checked at Every Step

1. **Deterministic Token ID & Logprob Parity**: exact match (`tol = 1e-6`) on `bs=1` prompts and shared-prefix probes against the independent Cold-Start Oracle.
2. **Radix Cache Semantics**: `cached_tokens == 0` on the first request after any successful commit/rollback, `cached_tokens > 0` on the second same-prefix request, and `cached_tokens > 0` preserved after a refused update (`S10`).
3. **Execution Witnesses**: `S2`, `S5`, and `S8` must measurably diverge from their predecessor revision while exactly matching their own independent Cold-Start Oracle.
4. **Backend Integrity**: zero silent FlashInfer AllReduce Fusion downgrades in server logs across all TP ranks.

## Usage

```bash
python3 benchmark/live_update/cold_start_equivalence/run_benchmark.py \
  --model-path Qwen/Qwen3-8B \
  --tp-size 2 \
  --out-dir ./live_update_equiv_out
```

Recompute and print the report offline without a GPU:

```bash
python3 benchmark/live_update/cold_start_equivalence/recompute_report.py \
  ./live_update_equiv_out/EQUIV_BENCH_RESULTS.json
```
