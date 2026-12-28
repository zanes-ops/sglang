"""The 20 case IDs correspond to RSInfer S6. All changes are scoped to the extracted test tree."""

from edits import DET, SAM, TOK, detokenize, replace, sync, topk


def code_trials(pkg, hybrid=False):
    edits = []

    def change(name, path, patch):
        s = (pkg / path).read_text()
        if callable(patch):
            s = patch(s)
        elif name == "A1":
            assert (
                patch[0] in s[s.index("class FcfsRanker") : s.index("class LofRanker")]
            )
            s = s.replace(*patch, 1)
        else:
            s = replace(s, *patch)
        compile(s, path, "exec")
        edits.append((name, path, s))

    if hybrid:
        change(
            "A6",
            "srt/layers/attention/linear/gdn_backend.py",
            (
                """        global _fused_decode_real_tensor_verified_layers

        if _is_hip and isinstance(mixed_qkv, torch.Tensor) and mixed_qkv.shape[0] == 0:""",
                """        global _fused_decode_real_tensor_verified_layers

        if isinstance(mixed_qkv, torch.Tensor) and mixed_qkv.ndim != 2:
            raise ValueError("Packed GDN input must be a matrix")
        if _is_hip and isinstance(mixed_qkv, torch.Tensor) and mixed_qkv.shape[0] == 0:""",
            ),
        )
        return edits
    change(
        "A1",
        "srt/managers/schedule_policies/rankers/cache_agnostic.py",
        (
            "        if self.priority_sign is not None:\n            waiting_queue.sort(",
            "        if len(waiting_queue) < 2:\n            return\n        if self.priority_sign is not None:\n            waiting_queue.sort(",
        ),
    )
    change(
        "A2",
        "srt/managers/scheduler.py",
        (
            "        def pop_and_process():\n            # Process the results of the last batch",
            '        def pop_and_process():\n            if not self.inflight_steps:\n                raise RuntimeError("No in-flight result to retire")\n            # Process the results of the last batch',
        ),
    )
    change("A3", SAM, sync)
    change(
        "A4",
        "srt/layers/layernorm.py",
        (
            """        if quant_linear is None:
            quant_linear = self._quant_linear
        if x.numel() == 0:""",
            """        if x.ndim == 0:
            raise ValueError("RMSNorm requires a hidden dimension")
        if quant_linear is None:
            quant_linear = self._quant_linear
        if x.numel() == 0:""",
        ),
    )
    change(
        "A5",
        "srt/layers/radix_attention.py",
        (
            "        if positions is not None:\n            # Deferred: the fused-store module",
            '        if q.ndim < 2:\n            raise ValueError("Attention queries require a token axis")\n        if positions is not None:\n            # Deferred: the fused-store module',
        ),
    )
    change(
        "A7",
        "srt/models/qwen3.py",
        (
            """        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,""",
            """        if positions.ndim not in (1, 2):
            raise ValueError("Unsupported Qwen position layout")
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,""",
        ),
    )
    change("A8a", TOK, topk)
    change("A8b", DET, detokenize)
    change(
        "A8c",
        "srt/entrypoints/http_server.py",
        (
            "    contract_error = generate_contract_error(await request.json())",
            '    if request.headers.get("x-validate-only") == "1":\n        return ORJSONResponse(content={"checked": True})\n    contract_error = generate_contract_error(await request.json())',
        ),
    )
    change(
        "A9",
        "srt/model_loader/loader.py",
        (
            "    validate = validate_complete and isinstance(model, _FullWeightLoadValidatedModel)",
            '    if weights is None:\n        raise ValueError("Expected a checkpoint iterator")\n    validate = validate_complete and isinstance(model, _FullWeightLoadValidatedModel)',
        ),
    )
    change(
        "A10",
        "srt/arg_groups/validation_hook.py",
        (
            "    # Check parallel size constraints (offset joiners run per-cohort tp_size).",
            '    if cfg.tp_size < 1:\n        raise ValueError("tp size must be positive")\n    # Check parallel size constraints (offset joiners run per-cohort tp_size).',
        ),
    )
    return edits


def trajectories(pkg, hybrid=False):
    a = code_trials(pkg, hybrid)
    initial = {p: (pkg / p).read_text() for _, p, _ in a}
    trail = [("H0" if hybrid else "A0", "prepare", initial, False)]
    for name, p, src in a:
        trail.append((name, p, trail[-1][2] | {p: src}, False))
    return trail
