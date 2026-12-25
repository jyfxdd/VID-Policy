"""MiniMax-H3 features -> gated Qwen3-VL language attention + all-layer rank-32 LoRA.

This is the exact architecture used by the full-benchmark RoboCasa-GR1-Tabletop
VID-Policy (WALA + MiniMax-H3) checkpoints:
- 12 language-attention injection layers: 12, 14, ..., 34
- 12 H3 source blocks: 12, 14, 16, 19, 21, 23, 25, 27, 29, 32, 34, 36
- Shared bottleneck: 5376 -> 512 (GELU) -> per-layer K/V heads (512 -> 1024)
- Separately normalized additive attention with zero-init scalar gates in [0, 1]
- Rank-32 VLM-LoRA across all 36 Qwen3-VL language layers (252 linear modules)

Total trainable parameters: 81,395,724
- language_lora: 66,060,288
- projector (shared_proj + k_proj + v_proj): 15,335,424
- gate_raw (12 scalar fp32 gates): 12
"""
from __future__ import annotations

import types

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vid_policy.h3_visual_fusion import H3_SOURCES, LoRABranch

TARGETS = tuple(range(12, 35, 2))
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class H3WALALanguage(nn.Module):
    def __init__(self, policy, rank: int = 32, alpha: int = 32):
        super().__init__()
        if (rank, alpha) != (32, 32):
            raise ValueError("Released VID-Policy WALA+H3 weights require rank=alpha=32")
        text = policy.qwen_vl_interface.model.model.language_model
        cfg = text.config
        assert (
            len(text.layers),
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        ) == (36, 2560, 32, 8, 128), "Unexpected Qwen3-VL-4B language model dimensions"

        self.h3_enabled = True
        self.lora_enabled = True
        self.force_gate_zero = False
        self.gate_min, self.gate_cap = 0.0, 1.0
        self.action_token_id = policy.action_token_id
        self.chunk_len = policy.chunk_len

        self.shared_proj = nn.Linear(5376, 512, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.ModuleDict({
            str(i): nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16) for i in TARGETS
        })
        self.v_proj = nn.ModuleDict({
            str(i): nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16) for i in TARGETS
        })
        self.gate_raw = nn.ParameterDict({
            str(i): nn.Parameter(torch.zeros((), dtype=torch.float32)) for i in TARGETS
        })
        self.language_lora = nn.ModuleDict()
        self._features = None
        self._indices = None
        self._checkpoint_layers = set(range(len(text.layers)))
        self._checkpoint_mode = "full"
        self.last_stats = {}

        # Keep frozen Qwen modules unregistered under this injector to avoid duplicate keys.
        for i, layer in enumerate(text.layers):
            for name in MODULES:
                linear = getattr(layer.self_attn if name in MODULES[:4] else layer.mlp, name)
                key = f"{i}_{name}"
                branch = LoRABranch(linear.in_features, linear.out_features, rank, alpha).to(dtype=torch.bfloat16)
                self.language_lora[key] = branch
                native = linear.forward
                owner = self

                def linear_forward(this, x, _key=key, _native=native):
                    y = _native(x)
                    return y + owner.language_lora[_key](x) if owner.lora_enabled else y

                linear.forward = types.MethodType(linear_forward, linear)
            self._patch_layer(layer, i)

        assert sum(p.numel() for p in self.language_lora.parameters()) == 66_060_288
        assert sum(p.numel() for p in self.parameters()) == 81_395_724

        # Custom non-reentrant closures bind each microbatch's H3 context cleanly.
        policy.qwen_vl_interface.model.gradient_checkpointing_disable()
        policy.qwen_vl_interface.model.config.use_cache = False
        text.config.use_cache = False

    def set_gradient_checkpointing_mode(self, mode: str) -> dict:
        """Control custom per-layer checkpoints carrying LoRA and bridge gradients."""
        if mode == "full":
            layers = set(range(36))
        elif mode == "h3_layers":
            layers = set(TARGETS)
        elif mode == "off":
            layers = set()
        else:
            raise ValueError(f"Unknown gradient checkpointing mode: {mode}")
        self._checkpoint_mode = mode
        self._checkpoint_layers = layers
        return {"mode": mode, "custom_qwen_checkpoint_layers": len(layers)}

    def gate_value(self, layer: int) -> torch.Tensor:
        g = self.gate_raw[str(layer)]
        return g * 0 if self.force_gate_zero else g

    @torch.no_grad()
    def project_gates_(self) -> None:
        """Clamp all learnable scalar gates to [0, 1]."""
        for g in self.gate_raw.values():
            g.clamp_(self.gate_min, self.gate_cap)

    def set_features(self, features: dict[str, torch.Tensor]) -> None:
        expected = {f"blocks.{i}" for i in H3_SOURCES}
        if set(features) != expected:
            raise ValueError(f"Expected H3 keys {sorted(expected)}, got {sorted(features)}")
        for h in features.values():
            if h.ndim != 3 or tuple(h.shape[1:]) != (64, 5376) or not torch.isfinite(h).all():
                raise RuntimeError(f"Invalid H3 feature tensor shape={tuple(h.shape)}")
        self._features = features

    def set_action_indices(self, input_ids: torch.Tensor) -> None:
        rows = [(row == self.action_token_id).nonzero().flatten() for row in input_ids]
        if any(len(row) != self.chunk_len for row in rows) or self.chunk_len != 32:
            raise RuntimeError("Expected exactly 32 WALA action query tokens per sample")
        self._indices = torch.stack(rows)

    def clear_features(self) -> None:
        self._features = None
        self._indices = None

    def side_attention(
        self,
        attn,
        hidden: torch.Tensor,
        features: dict[str, torch.Tensor],
        indices: torch.Tensor,
        layer: int,
    ) -> torch.Tensor:
        batch = hidden.shape[0]
        indices = indices.to(hidden.device)
        gather = indices.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        queries = hidden.gather(1, gather)
        q = attn.q_norm(attn.q_proj(queries).view(batch, 32, 32, 128)).transpose(1, 2)
        source = H3_SOURCES[TARGETS.index(layer)]
        h = features[f"blocks.{source}"].to(hidden.device, hidden.dtype)
        h = h * torch.rsqrt(h.float().square().mean(-1, keepdim=True) + 1e-6).to(h.dtype)
        z = F.gelu(self.shared_proj(h))
        k = attn.k_norm(self.k_proj[str(layer)](z).view(batch, 64, 8, 128)).transpose(1, 2)
        v = self.v_proj[str(layer)](z).view(batch, 64, 8, 128).transpose(1, 2)
        k, v = k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = attn.o_proj(out.transpose(1, 2).reshape(batch, 32, 4096))
        # Keep scalar gate master in FP32 while activations stay in model dtype (BF16).
        out = (out.float() * self.gate_value(layer)).to(hidden.dtype)
        return torch.zeros_like(hidden).scatter_add(1, gather, out)

    def _patch_layer(self, layer, index: int) -> None:
        owner = self
        if index in TARGETS:
            native_attn = layer.self_attn.forward

            def attn_forward(attn, hidden_states, *args, lm_h3_context=None, **kwargs):
                native, weights = native_attn(hidden_states, *args, **kwargs)
                if lm_h3_context is None:
                    return native, weights
                features, indices = lm_h3_context
                return native + owner.side_attention(attn, hidden_states, features, indices, index), weights

            layer.self_attn.forward = types.MethodType(attn_forward, layer.self_attn)

        native_layer = layer.forward

        def layer_forward(this, hidden_states, *args, **kwargs):
            context = None
            if index in TARGETS and owner.h3_enabled:
                if owner._features is None or owner._indices is None:
                    raise RuntimeError("H3/action context missing on language layer")
                context = (owner._features, owner._indices)

            def run(h):
                extra = {"lm_h3_context": context} if index in TARGETS else {}
                return native_layer(h, *args, **kwargs, **extra)

            if torch.is_grad_enabled() and this.training and index in owner._checkpoint_layers:
                return checkpoint(run, hidden_states, use_reentrant=False)
            return run(hidden_states)

        layer.forward = types.MethodType(layer_forward, layer)
