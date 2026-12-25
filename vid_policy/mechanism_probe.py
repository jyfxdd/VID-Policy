"""Paired WALA language-side attention probes for history-content controls (Section 4.4 / Table 6).

Supports intervention modes on an attached H3-WALA runtime:
  - ``on``: unmodified video-conditioned forward pass.
  - ``off``: video branch disabled (native WALA path).
  - ``gate_zero``: video branch active with gates forced to zero.
  - ``v_zero``: projected video values zeroed out.
  - ``k_only_shuffle``: random token permutation applied to K only.
  - ``kv_joint_shuffle``: identical token permutation applied to K and V.
  - ``equal_rms_noise``: Gaussian noise matching per-head projected K/V RMS.
  - ``gate_half`` / ``gate_double``: scaled gate magnitudes.
  - ``repeat_current``: video features replaced by repeated current frame.
  - ``wrong_prompt``: video features conditioned on a mismatched prompt.
  - ``mismatch``: video features from another task/trajectory.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import random
import time
import types
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

MODES = (
    "on",
    "off",
    "gate_zero",
    "v_zero",
    "k_only_shuffle",
    "kv_joint_shuffle",
    "equal_rms_noise",
    "gate_half",
    "gate_double",
    "repeat_current",
    "wrong_prompt",
    "mismatch",
)


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().square().mean().sqrt()


def tensor_hash(x: torch.Tensor) -> str:
    return hashlib.sha256(
        x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


@contextmanager
def instrument(
    injector: Any,
    mode: str,
    records: list[dict[str, Any]],
    seed: int,
    donor: dict[str, torch.Tensor] | None = None,
    native_outputs: dict[int, torch.Tensor] | None = None,
):
    """Temporarily wrap ``injector.side_attention`` to apply a control mode and log metrics."""
    from vid_policy.h3_visual_fusion import H3_SOURCES

    if mode not in MODES:
        raise ValueError(f"Unknown probe mode {mode!r}; expected one of {MODES}")
    replacements = ("repeat_current", "wrong_prompt", "mismatch")
    if mode in replacements and donor is None:
        raise ValueError(f"Mode {mode!r} requires replacement video features")

    original = injector.side_attention
    enabled, zero = injector.h3_enabled, injector.force_gate_zero
    targets = tuple(map(int, injector.gate_raw))
    injector.h3_enabled = mode != "off"
    injector.force_gate_zero = mode == "gate_zero"

    def forward(self, attn, hidden, features, indices, layer):
        key = f"blocks.{H3_SOURCES[targets.index(layer)]}"
        h = (donor if mode in replacements else features)[key].to(hidden)
        batch = hidden.shape[0]
        if h.shape[:2] != (batch, 64):
            raise ValueError(f"Unexpected video token shape {tuple(h.shape)}")
        gather = indices.to(hidden.device).unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        native = native_outputs.pop(layer).gather(1, gather) if native_outputs is not None else None
        queries = hidden.gather(1, gather)
        q = attn.q_norm(attn.q_proj(queries).view(batch, 32, 32, 128)).transpose(1, 2)
        z = F.gelu(
            self.shared_proj(
                h * torch.rsqrt(h.float().square().mean(-1, keepdim=True) + 1e-6).to(h.dtype)
            )
        )
        k = attn.k_norm(self.k_proj[str(layer)](z).view(batch, 64, 8, 128)).transpose(1, 2)
        v = self.v_proj[str(layer)](z).view(batch, 64, 8, 128).transpose(1, 2)
        generator = torch.Generator().manual_seed(seed + layer)
        if mode in ("k_only_shuffle", "kv_joint_shuffle"):
            order = torch.randperm(64, generator=generator).to(k.device)
            k = k.index_select(2, order)
            if mode == "kv_joint_shuffle":
                v = v.index_select(2, order)
        elif mode == "v_zero":
            v = torch.zeros_like(v)
        elif mode == "equal_rms_noise":
            def match(x: torch.Tensor) -> torch.Tensor:
                noise = torch.randn(x.shape, generator=generator).to(x.device)
                dims = (-1, -2)
                scale = (
                    x.float().square().mean(dims, keepdim=True)
                    / noise.square().mean(dims, keepdim=True)
                ).sqrt()
                return (noise * scale).to(x.dtype)

            k, v = match(k), match(v)

        k32, v32 = k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)
        logits = (q.float() @ k32.float().transpose(-2, -1)) / (128 ** 0.5)
        p = logits.softmax(-1)
        entropy = -(p * p.clamp_min(1e-30).log()).sum(-1)
        gate = self.gate_value(layer) * {"gate_half": 0.5, "gate_double": 2.0}.get(mode, 1.0)
        if mode in ("on", "gate_zero"):
            output = original(attn, hidden, features, indices, layer)
        else:
            out = F.scaled_dot_product_attention(q, k32, v32, dropout_p=0.0, is_causal=False)
            out = attn.o_proj(out.transpose(1, 2).reshape(batch, 32, 4096))
            out = (out.float() * gate).to(hidden.dtype)
            output = torch.zeros_like(hidden).scatter_add(1, gather, out)

        gated_action = output.gather(1, gather)
        records.append(
            dict(
                layer=layer,
                block=key,
                gate=float(gate),
                attention=p.detach().cpu(),
                k_rms=float(rms(k)),
                v_rms=float(rms(v)),
                q_rms=float(rms(q)),
                qk_scaled_rms=float(rms(logits)),
                entropy_nats=float(entropy.mean()),
                effective_tokens=float(entropy.exp().mean()),
                top1_weight=float(p.amax(-1).mean()),
                gated_action_rms=float(rms(gated_action)),
                native_action_rms=float(rms(native)) if native is not None else None,
                gated_to_native_ratio=(
                    float(rms(gated_action) / (rms(native) + 1e-8))
                    if native is not None
                    else None
                ),
                query_hidden_rms=float(rms(queries)),
                source_sha256=tensor_hash(h),
            )
        )
        return output

    injector.side_attention = types.MethodType(forward, injector)
    try:
        yield
    finally:
        injector.side_attention = original
        injector.h3_enabled, injector.force_gate_zero = enabled, zero
        injector.clear_features()


def sync(model: torch.nn.Module) -> None:
    device = next(model.parameters()).device
    if device.type in ("npu", "cuda"):
        getattr(torch, device.type).synchronize()


def seed_all(seed: int, model: torch.nn.Module) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    if device.type in ("npu", "cuda"):
        getattr(torch, device.type).manual_seed_all(seed)


@torch.inference_mode()
def paired(
    model: Any,
    example: dict[str, Any],
    seed: int,
    modes: tuple[str, ...] = MODES,
    replacements: dict[str, dict[str, torch.Tensor]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run paired single-step action predictions under the requested control modes."""
    model.eval()
    rows: dict[str, dict[str, Any]] = {}
    for mode in modes:
        seed_all(seed, model)
        records: list[dict[str, Any]] = []
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        if mode != "off":
            layers = model.qwen_vl_interface.model.model.language_model.layers
            for index in map(int, model.h3_wala_injector.gate_raw):
                def remember(_module, _args, output, layer=index):
                    captured[layer] = output

                hooks.append(layers[index].self_attn.o_proj.register_forward_hook(remember))
        try:
            with instrument(
                model.h3_wala_injector,
                mode,
                records,
                seed,
                (replacements or {}).get(mode),
                captured if hooks else None,
            ):
                actions = np.asarray(model.predict_action([example])["normalized_actions"])
        finally:
            for hook in hooks:
                hook.remove()
        if actions.shape != (1, 32, 47) or not np.isfinite(actions).all():
            raise ValueError("Invalid WALA action output")
        if mode != "off" and len(records) != 12:
            raise ValueError(f"Expected 12 recorded layers, got {len(records)}")
        rows[mode] = dict(actions=actions, layers=records)
    if {"off", "gate_zero"} <= rows.keys():
        np.testing.assert_array_equal(rows["off"]["actions"], rows["gate_zero"]["actions"])
    return rows


@torch.inference_mode()
def latency(
    model: Any,
    example: dict[str, Any],
    seed: int,
    warmup: int = 3,
    repeats: int = 15,
) -> dict[str, Any]:
    """Measure uninstrumented ``model.predict_action`` latency and peak memory."""
    model.eval()
    device = next(model.parameters()).device
    backend = getattr(torch, device.type) if device.type in ("npu", "cuda") else None
    results = []
    for i in range(warmup + repeats):
        seed_all(seed + i, model)
        sync(model)
        if i == warmup and backend is not None:
            backend.reset_peak_memory_stats(device)
        start = time.perf_counter()
        model.predict_action([example])
        sync(model)
        if i >= warmup:
            results.append(time.perf_counter() - start)
    return dict(
        batch=1,
        warmup=warmup,
        repeats=repeats,
        seconds=results,
        median=float(np.median(results)),
        p95=float(np.percentile(results, 95)),
        decisions_per_second=len(results) / sum(results),
        peak_allocated_bytes=backend.max_memory_allocated(device) if backend else None,
        peak_reserved_bytes=backend.max_memory_reserved(device) if backend else None,
        device=str(device),
    )
