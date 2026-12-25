"""Attach VID-Policy (H3WALALanguage) onto an upstream WALA policy instance.

This avoids maintaining a full fork of WALA: callers construct the standard
upstream ``WALAPolicy`` and call :func:`attach_vid_policy` to install the
12-layer gated additive attention injector, rank-32 VLM-LoRA, and
device-agnostic (CUDA / Ascend NPU) H3 feature hooks.
"""
from __future__ import annotations

import types
from typing import Any

import torch

from vid_policy.h3_language_fusion import H3WALALanguage
from vid_policy.h3_visual_fusion import extract_history_features


def attach_vid_policy(
    policy: Any,
    *,
    rank: int = 32,
    alpha: int = 32,
    h3_client: Any = None,
    prompt_mode: str = "auto",
) -> H3WALALanguage:
    """Freeze base WALA weights, install ``H3WALALanguage``, and wrap forward/predict."""
    for param in policy.parameters():
        param.requires_grad = False

    injector = H3WALALanguage(policy, rank=rank, alpha=alpha)
    for param in injector.parameters():
        param.requires_grad = True

    policy.h3_wala_injector = injector
    policy.h3_wala_client = h3_client
    policy.vid_policy_prompt_mode = prompt_mode

    orig_qwen_forward = policy.qwen_vl_interface.forward

    def patched_qwen_forward(this, *args, **kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is not None and policy.h3_wala_injector.h3_enabled:
            policy.h3_wala_injector.set_action_indices(input_ids)
        try:
            return orig_qwen_forward(*args, **kwargs)
        finally:
            if policy.h3_wala_injector.h3_enabled:
                policy.h3_wala_injector.clear_features()

    policy.qwen_vl_interface.forward = types.MethodType(patched_qwen_forward, policy.qwen_vl_interface)

    if h3_client is not None:
        orig_forward = policy.forward
        orig_predict = policy.predict_action

        def _extract_and_set(histories, instructions):
            feats = extract_history_features(
                policy.h3_wala_client,
                histories,
                list(instructions),
                prompt_mode=policy.vid_policy_prompt_mode,
            )
            policy.h3_wala_injector.set_features(feats)

        def patched_forward(this, examples, *args, **kwargs):
            if policy.h3_wala_injector.h3_enabled:
                histories = [ex["image"][0][0] for ex in examples]
                instructions = [ex["lang"] for ex in examples]
                _extract_and_set(histories, instructions)
            return orig_forward(examples, *args, **kwargs)

        def patched_predict(this, examples=None, *args, **kwargs):
            ex_list = examples if isinstance(examples, list) else [examples]
            if policy.h3_wala_injector.h3_enabled:
                histories = [ex["image"][0][0] for ex in ex_list]
                instructions = [ex["lang"] for ex in ex_list]
                _extract_and_set(histories, instructions)
            return orig_predict(ex_list, *args, **kwargs)

        policy.forward = types.MethodType(patched_forward, policy)
        policy.predict_action = types.MethodType(patched_predict, policy)

    return injector
