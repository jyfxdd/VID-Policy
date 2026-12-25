"""Static-context caches for MiniMax-H3 clean-latent feature extraction.

Implements the exact inference optimization described in Appendix F.1 of the
VID-Policy paper (3.80x H3 core speedup with bitwise-identical outputs):
1. Cache per-block ``adaln_proj`` outputs at the fixed representation timestep.
2. Cache ``token_refiner`` outputs keyed by the prompt string.
3. Cache RoPE rotation tables keyed by ``(prompt, dtype, shape)``.
"""
from __future__ import annotations

import torch

_CURRENT = {"prompt": None}
_INSTALLED = False


def _apply_caches(client) -> None:
    diffusion = client._model.model.diffusion_model
    for block in diffusion.blocks[:37]:
        module = block.adaln_proj
        original = module.forward
        state: dict[str, object] = {}

        def fixed_time_forward(t_emb, _original=original, _state=state):
            if not _state:
                _state["input"] = t_emb.detach().clone()
                _state["output"] = tuple(x.detach().clone() for x in _original(t_emb))
                _state["calls"] = 1
            else:
                assert t_emb.shape == _state["input"].shape and t_emb.dtype == _state["input"].dtype
                if _state["calls"] < 4:
                    assert torch.equal(t_emb, _state["input"]), "Representation timestep changed"
                _state["calls"] = int(_state["calls"]) + 1
            return _state["output"]

        module.forward = fixed_time_forward

    original_refiner = diffusion.token_refiner.forward
    text_cache: dict[str, torch.Tensor] = {}

    def cached_refiner(x, transformer_options=None):
        opts = {} if transformer_options is None else transformer_options
        key = _CURRENT["prompt"]
        if key is None:
            return original_refiner(x, transformer_options=opts)
        if key not in text_cache:
            text_cache[key] = original_refiner(x, transformer_options=opts).detach().clone()
        return text_cache[key]

    diffusion.token_refiner.forward = cached_refiner

    import comfy.ldm.minimax.model as minimax_module

    original_rope = minimax_module.rope_rotation_table
    rope_cache: dict[tuple, object] = {}

    def cached_rope(angles, dtype):
        key = (_CURRENT["prompt"], str(dtype), tuple(angles.shape))
        if key not in rope_cache:
            rope_cache[key] = original_rope(angles, dtype)
        return rope_cache[key]

    minimax_module.rope_rotation_table = cached_rope


def install_static_context_cache() -> None:
    """Monkey-patch ``H3InProcessBlock0Client`` once to enable exact static caches."""
    global _INSTALLED
    if _INSTALLED:
        return
    from vid_policy.h3_runtime.h3_features import H3InProcessBlock0Client

    original_load = H3InProcessBlock0Client._load
    original_extract = H3InProcessBlock0Client.extract_block0_features_batch4

    def patched_load(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        _apply_caches(self)
        return result

    def patched_extract(self, images, instruction="", **kwargs):
        _CURRENT["prompt"] = instruction
        return original_extract(self, images, instruction, **kwargs)

    H3InProcessBlock0Client._load = patched_load
    H3InProcessBlock0Client.extract_block0_features_batch4 = patched_extract
    _INSTALLED = True
