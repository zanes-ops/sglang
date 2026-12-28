"""Replayable development notebook. Patches are derived from each pinned source, never by copying another branch's module."""

import difflib
import hashlib
import json
from pathlib import Path

SAM = "srt/layers/sampler.py"
LP = "srt/layers/logprob_processor.py"
PREF = "srt/layers/logits_processor.py"
JIT = "kernels/jit/csrc/sampling/argmax.cuh"
TROPE = "kernels/ops/attention/table_qk_norm_rope.py"
TOK = "srt/managers/tokenizer_manager.py"
DET = "srt/managers/detokenizer_manager.py"


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError((src.count(old), old))
    return src.replace(old, new)


def row_gather(src):
    return replace(
        src,
        """        result.token_logprobs = logprobs[
            torch.arange(len(batch_next_token_ids), device=batch_next_token_ids.device),
            batch_next_token_ids,
        ]""",
        """        # Select one value per row without constructing a second GPU index tensor.
        result.token_logprobs = logprobs.gather(
            1, batch_next_token_ids.long().reshape(-1, 1)
        ).squeeze(1)""",
    )


def sync(src):
    block = """        _trace_e2e_sampler("token_sync_enter")
        self._sync_token_ids_across_tp(batch_next_token_ids, sampling_info)
        _trace_e2e_sampler("token_sync_returned")

"""
    pos = "        if return_logprob:\n            if target_logprobs is not None:\n"
    return replace(
        replace(src, block, ""),
        pos,
        "        # Gather the probability of the final TP-selected token.\n"
        + block
        + pos,
    )


def argmax(src, n):
    return replace(src, "kArgMaxThreads = 512;", f"kArgMaxThreads = {n};")


def rope(src):
    # Qwen3 TP2: medium prefill rows are numerous enough to share 4 heads per program.
    return replace(
        src,
        "    elif T * num_heads <= 1024:\n        heads_per_program, num_warps = 1, 1",
        "    elif T * num_heads <= 512:\n        heads_per_program, num_warps = 1, 1\n    elif T * num_heads <= 2048:\n        heads_per_program, num_warps = 4, 2",
    )


def prefill(src):
    # Keep Python CPU lengths out of graph replay. Avoid an index tensor and a gather
    # for an unpadded single sequence only when the actual input length is known.
    return replace(
        src,
        """            pruned_states = hidden_states[last_index]""",
        """            if (
                not torch.compiler.is_compiling()
                and hidden_states.is_cuda
                and not torch.cuda.is_current_stream_capturing()
                and logits_metadata.extend_seq_lens_cpu is not None
                and len(logits_metadata.extend_seq_lens_cpu) == 1
                and logits_metadata.extend_seq_lens_cpu[0] == hidden_states.shape[0]
                and hidden_states.shape[0] > 0
            ):
                pruned_states = hidden_states[-1:].clone()
            else:
                pruned_states = hidden_states[last_index]""",
    )


def detokenize(src):
    old = """            if all(
                s == first_skip and sp == first_space
                for s, sp in zip(skip_list, space_list)
            ):"""
    return replace(src, old, old.replace("if all(", "if len(ids_list) == 1 or all("))


def topk(src):
    start = src.index(
        "        # TODO: The current implementation only batches the detokenization"
    )
    end = src.index("        ret = []", start)
    return (
        src[:start]
        + """        if decode_to_text and len(token_logprobs_val) > 1:
            # Batch all positions, preserving missing rows and one-token text boundaries.
            values, ids, spans = [], [], []
            for i, row in enumerate(token_logprobs_val):
                if row:
                    values.extend(row)
                    ids.extend(token_logprobs_idx[i])
                    spans.append((len(values) - len(row), len(values)))
                else:
                    spans.append((0, 0))
            if not values:
                return [None] * len(spans)
            decoded = self.detokenize_logprob_tokens(values, ids, True)
            return [decoded[a:b] if b > a else None for a, b in spans]
"""
        + src[end:]
    )


def probe(src):
    p = "        result.token_logprobs = logprobs["
    return replace(
        src,
        p,
        """        print("BENCH_TRACE selected", tuple(logprobs.shape), batch_next_token_ids.dtype, batch_next_token_ids.stride(), flush=True)
"""
        + p,
    )


def diff(a, b):
    return {p: x for p, x in b.items() if a.get(p) != x}


def patch(a, b):
    return "".join(
        "".join(
            difflib.unified_diff(
                (a[p] or "").splitlines(True),
                (b[p] or "").splitlines(True),
                "a/python/sglang/" + p,
                "b/python/sglang/" + p,
                n=2,
            )
        )
        for p in sorted(diff(a, b))
    )


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build(pkg):
    files = {p: (pkg / p).read_text() for p in [SAM, LP, PREF, JIT, TROPE, TOK, DET]}
    trail = [("D0", "baseline", files, False)]

    def add(tag, name, path, fn, undo=False):
        prev = trail[-1][2]
        text = fn(files[path])
        if path.endswith(".py"):
            compile(text, path, "exec")
        nxt = prev | {path: text}
        if undo and nxt != trail[-2][2]:
            raise ValueError("rollback path")
        if not diff(prev, nxt):
            raise ValueError("missing diff")
        trail.append((tag, name, nxt, undo))

    add("D1", "inspect gathered shapes", LP, probe)
    add("D2", "replace allocation and advanced indexing", LP, row_gather)
    add("D3", "synchronize TP token before measuring it", SAM, sync)
    add("D4", "try 256 threads per Argmax block", JIT, lambda s: argmax(s, 256))
    add("D5", "restore 512-thread control", JIT, lambda s: s, True)
    add("D6", "tune medium-length fused QK/RoPE", TROPE, rope)
    add(
        "D7",
        "restore original Triton launch for paired timing",
        TROPE,
        lambda s: s,
        True,
    )
    add("D8", "specialize unpadded single-row prefill", PREF, prefill)
    add("D9", "avoid tuple scan in single-row detokenization", DET, detokenize)
    add("D10", "decode top-k token texts across positions in one call", TOK, topk)
    return trail


if __name__ == "__main__":
    import sys

    trail = build(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    manifest = []
    for i, (tag, why, files, undo) in enumerate(trail):
        prev = trail[max(0, i - 1)][2]
        p = patch(prev, files)
        (out / (tag + ".patch")).write_text(p)
        manifest.append(
            dict(
                step=tag,
                goal=why,
                undo=undo,
                sha=sha(p),
                files={k: sha(t) for k, t in files.items()},
            )
        )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "final.patch").write_text(patch(trail[0][2], trail[-1][2]))
