"""Gated additive K/V attention injection for DIAL (Qwen2.5-VL-3B).

Computes native self-attention and video cross-attention with separate softmax
normalizations, combining outputs as:
    ``out = attn_native + gate * attn_video``
"""
from __future__ import annotations

import math
import types
from typing import Any, Optional

import torch
from torch import Tensor, nn


class DialQwenKVContext:
    """Thread/module context holding per-layer projected video K/V and scalar gates."""

    def __init__(self) -> None:
        self.kv_prefix: Optional[dict[int, dict[str, Tensor]]] = None
        self.gates: Optional[dict[int, Tensor]] = None
        self.enabled: bool = False

    def set(
        self,
        kv_prefix: dict[int, dict[str, Tensor]],
        gates: dict[int, Tensor],
    ) -> None:
        self.kv_prefix = kv_prefix
        self.gates = gates
        self.enabled = True

    def clear(self) -> None:
        self.kv_prefix = None
        self.gates = None
        self.enabled = False

    def get_layer_kv(self, layer_idx: int) -> Optional[tuple[Tensor, Tensor, Tensor]]:
        if not self.enabled or self.kv_prefix is None or self.gates is None:
            return None
        if layer_idx not in self.kv_prefix:
            return None
        return (
            self.kv_prefix[layer_idx]["key_states"],
            self.kv_prefix[layer_idx]["value_states"],
            self.gates[layer_idx],
        )


_GLOBAL_CTX = DialQwenKVContext()


def get_dial_qwen_kv_context() -> DialQwenKVContext:
    return _GLOBAL_CTX


def set_dial_qwen_kv_prefix(
    kv_prefix: dict[int, dict[str, Tensor]],
    gates: dict[int, Tensor],
) -> None:
    _GLOBAL_CTX.set(kv_prefix, gates)


def clear_dial_qwen_kv_prefix() -> None:
    _GLOBAL_CTX.clear()


def _causal_mask_2d(q_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    neg = torch.finfo(dtype).min
    return torch.triu(torch.full((q_len, q_len), neg, device=device, dtype=dtype), diagonal=1)


def _apply_rope_to_injected_k(
    attn_module: nn.Module,
    k_inj: Tensor,
    batch_size: int,
) -> Tensor:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_multimodal_rotary_pos_emb,
    )

    num_prefix = k_inj.shape[2]
    pos = torch.arange(num_prefix, device=k_inj.device, dtype=torch.long)
    position_ids = pos.view(1, 1, -1).expand(3, batch_size, -1)
    cos, sin = attn_module.rotary_emb(k_inj, position_ids)
    _, k_rot = apply_multimodal_rotary_pos_emb(
        k_inj,
        k_inj,
        cos,
        sin,
        attn_module.rope_scaling["mrope_section"],
    )
    return k_rot


def _decoupled_attention_with_injection(
    attn_module: nn.Module,
    query_states: Tensor,
    key_states: Tensor,
    value_states: Tensor,
    attention_mask: Optional[Tensor],
    kv_pack: tuple[Tensor, Tensor, Tensor],
    q_len: int,
    bsz: int,
) -> Tensor:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv

    orig_dtype = query_states.dtype
    if orig_dtype != torch.float32:
        query_states = query_states.float()
        key_states = key_states.float()
        value_states = value_states.float()

    # Native DIAL self-attention branch (untouched softmax normalization).
    native_attn = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(
        attn_module.head_dim
    )
    if attention_mask is not None:
        native_attn = native_attn + attention_mask[:, :, :, :q_len]
    else:
        native_attn = native_attn + _causal_mask_2d(
            q_len, native_attn.device, native_attn.dtype
        ).view(1, 1, q_len, q_len)
    if query_states.dtype == torch.float16:
        native_attn = torch.where(
            torch.isinf(native_attn), torch.zeros_like(native_attn), native_attn
        )
    native_w = nn.functional.softmax(native_attn, dim=-1, dtype=torch.float32).to(
        query_states.dtype
    )
    native_w = nn.functional.dropout(
        native_w, p=attn_module.attention_dropout, training=attn_module.training
    )
    native_out = torch.matmul(native_w, value_states)

    # Decoupled video cross-attention branch.
    k_inj, v_inj, gate = kv_pack
    k_inj = k_inj.transpose(1, 2).contiguous()
    v_inj = v_inj.transpose(1, 2).contiguous()
    gate_val = gate.to(device=k_inj.device, dtype=k_inj.dtype).reshape(-1)
    fused_out = None
    if gate_val.requires_grad or float(gate_val.detach().float().mean().item()) > 1e-8:
        k_inj = _apply_rope_to_injected_k(attn_module, k_inj, bsz)
        k_inj = repeat_kv(k_inj, attn_module.num_key_value_groups)
        v_inj = repeat_kv(v_inj, attn_module.num_key_value_groups)
        fused_attn = torch.matmul(query_states, k_inj.transpose(2, 3)) / math.sqrt(
            attn_module.head_dim
        )
        fused_w = nn.functional.softmax(fused_attn, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )
        fused_w = nn.functional.dropout(
            fused_w, p=attn_module.attention_dropout, training=attn_module.training
        )
        fused_out = torch.matmul(fused_w, v_inj)

    if fused_out is not None:
        g = gate_val.view(-1, 1, 1, 1).to(dtype=native_out.dtype)
        out = native_out + g * fused_out
    else:
        out = native_out

    return out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1).to(orig_dtype)


def _make_patched_forward(layer_idx: int, orig_forward):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_multimodal_rotary_pos_emb,
        repeat_kv,
    )

    def patched_forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        past_key_value: Any = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[Tensor] = None,
        position_embeddings: Optional[tuple[Tensor, Tensor]] = None,
        **kwargs,
    ):
        ctx = get_dial_qwen_kv_context()
        kv_pack = ctx.get_layer_kv(layer_idx) if ctx.enabled else None
        if kv_pack is not None:
            gate = kv_pack[2]
            if not gate.requires_grad and float(gate.detach().float().mean().item()) <= 1e-8:
                kv_pack = None

        if kv_pack is None and not output_attentions:
            return orig_forward(
                hidden_states,
                attention_mask,
                position_ids,
                past_key_value,
                output_attentions,
                use_cache,
                cache_position,
                position_embeddings,
                **kwargs,
            )

        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        assert position_embeddings is not None
        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        assert kv_pack is not None
        attn_output = _decoupled_attention_with_injection(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            kv_pack,
            q_len,
            bsz,
        )
        attn_output = self.o_proj(attn_output)
        return attn_output, None, past_key_value

    return patched_forward


def _language_model_layers(vlm_model: nn.Module) -> nn.ModuleList:
    lm = vlm_model.language_model
    if hasattr(lm, "model") and hasattr(lm.model, "layers"):
        return lm.model.layers
    return lm.layers


def install_dial_qwen_kv_injection(vlm_model: nn.Module) -> int:
    """Attach gated additive K/V injection hooks to DIAL's Qwen2.5-VL layers."""
    layers = _language_model_layers(vlm_model)
    patched = 0
    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        if getattr(attn, "_dial_kv_patched", False):
            continue
        attn._dial_kv_orig_forward = attn.forward  # type: ignore[attr-defined]
        attn.forward = types.MethodType(_make_patched_forward(layer_idx, attn.forward), attn)
        attn._dial_kv_patched = True  # type: ignore[attr-defined]
        patched += 1
    return patched


def uninstall_dial_qwen_kv_injection(vlm_model: nn.Module) -> None:
    """Restore original Qwen2.5-VL attention forward methods."""
    layers = _language_model_layers(vlm_model)
    for layer in layers:
        attn = layer.self_attn
        if getattr(attn, "_dial_kv_patched", False):
            attn.forward = attn._dial_kv_orig_forward  # type: ignore[attr-defined]
            attn._dial_kv_patched = False  # type: ignore[attr-defined]
