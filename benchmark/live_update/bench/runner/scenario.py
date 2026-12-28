"""A text-only Qwen3 experiment. These changes are specific to the pinned checkpoint."""

import hashlib
import json
from pathlib import Path

TOK = "srt/managers/tokenizer_manager.py"
MODEL_FILE = "srt/models/qwen3.py"
ARGMAX = "kernels/jit/csrc/sampling/argmax.cuh"
TARGETS = (TOK, MODEL_FILE, ARGMAX)
MARKERS = (151667, 151668)
CONTROL = 198
MEAN = "output_mean_logprob"
STEPS = (
    ("S0", "baseline", "Establish the unmodified service"),
    ("S1", "runtime", "Expose mean generated log probability for completion ranking"),
    ("S2", "forward", "Keep Qwen3 reasoning separators out of plain-text completions"),
    ("S3", "kernel", "Try 256 threads per block for low-batch greedy selection"),
    ("S4", "rollback", "Restore the previous launch while keeping both features"),
)
# Byte-identical inputs across revisions and lanes. Second call must hit the first prefix.
QUESTION = (
    "Loading dock procedures for shift supervisors\n"
    "Use the arrivals board to assign a bay before each truck reaches the gate. "
    "Confirm the booking number and the carrier name against the daily manifest. "
    "For a late arrival, ask the dispatch desk to find the next available bay. "
    "Direct drivers to the designated waiting area while a bay is occupied.\n"
    "At the start of a shift, walk the marked pedestrian route and check that "
    "all crossing points are clear. Report blocked lanes to the floor lead. "
    "The receiving team records the pallet count and checks each label against "
    "the purchase order. Set aside shipments with torn wrapping or missing labels "
    "and photograph the affected cartons before requesting a replacement.\n"
    "Before handing over to the next shift, enter unresolved delivery issues in "
    "the shared log. Include the order number, the name of the carrier, and the "
    "last action taken. Return spare handheld scanners to the charging rack. "
    "The incoming supervisor reviews the log and assigns follow-up work.\n\n"
    "You are revising a short handbook for a multilingual operations team. "
    "Keep the response concise and use plain text without markup. "
    "The loading dock opens at nine and closes at five. "
    "When does the loading dock open? Answer in one sentence:"
)
PROMPTS = [
    QUESTION,
    QUESTION,
    "请用一句话概括以下说明，不要给出推理过程。上午九点开门，下午五点关门。",
]
PLAIN = "Finish the product label with a short storage instruction. Store in a"
PROFILED = {"S2": 512, "S3": 256, "S4": 512}
N = 8


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(files):
    return hash_bytes(json.dumps(files, sort_keys=True).encode())


def config_hash():
    return hash_bytes(
        json.dumps(
            [STEPS, PROMPTS, PLAIN, MARKERS, CONTROL, N, PROFILED], sort_keys=True
        ).encode()
    )


def edit(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"expected exactly one source match for {before[:64]!r}")
    return source.replace(before, after)


def versions(pkg):
    baseline = {p: (Path(pkg) / p).read_text() for p in TARGETS}
    line = '        meta_info["output_token_logprobs_length"] = len(state.output_token_logprobs)'
    ranking = edit(
        baseline[TOK],
        line,
        line
        + """
        # A completed response can be compared with completions of other lengths.
        if finished and state.output_token_logprobs:
            total = 0.0
            for token_info in state.output_token_logprobs:
                total += token_info[0]
            meta_info["output_mean_logprob"] = total / len(state.output_token_logprobs)""",
    )
    start = "                return self.logits_processor(\n"
    end = "                    aux_hidden_states,\n                )\n            else:\n                return self.pooler"
    plain = edit(
        baseline[MODEL_FILE], start, "                result = self.logits_processor(\n"
    )
    plain = edit(
        plain,
        end,
        """                    aux_hidden_states,
                )
                # Qwen3 plain-text generation excludes the two reasoning delimiters.
                # Only full-vocabulary logits can be indexed by global token ID.
                logits = result.next_token_logits
                if logits is not None and logits.shape[-1] > 151668:
                    logits[..., 151667:151669] = torch.finfo(logits.dtype).min
                return result
            else:
                return self.pooler""",
    )
    launch = edit(baseline[ARGMAX], "kArgMaxThreads = 512;", "kArgMaxThreads = 256;")
    for p, body in ((TOK, ranking), (MODEL_FILE, plain)):
        compile(body, p, "exec")
    s1 = {**baseline, TOK: ranking}
    s2 = {**s1, MODEL_FILE: plain}
    return [baseline, s1, s2, {**s2, ARGMAX: launch}, s2.copy()]


def changes(old, new):
    return {p: text for p, text in new.items() if old.get(p) != text}


def check_checkpoint(path):
    tokenizer = json.loads((Path(path) / "tokenizer_config.json").read_bytes())
    actual = tuple(
        tokenizer["added_tokens_decoder"][str(i)]["content"] for i in MARKERS
    )
    if actual != ("<think>", "</think>"):
        raise ValueError(f"wrong reasoning tokens {actual}")
    return actual
