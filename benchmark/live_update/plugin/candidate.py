"""Same decode rule as S2, applied only at the plugin's model entry point."""

import functools

import torch


def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        logits = getattr(result, "next_token_logits", None)
        if logits is not None and logits.shape[-1] > 151668:
            logits[..., 151667:151669] = torch.finfo(logits.dtype).min
        return result

    return forward
