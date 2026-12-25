"""Multi-level video-to-DIAL (Qwen2.5-VL-3B) K/V projector with conditional gating.

Maps frozen video generator hidden states (e.g., MiniMax-H3 DiT history tokens
of shape ``[B, 64, 5376]``) into per-layer K/V tensors for DIAL's language
attention layers with optional per-token/head RMS magnitude alignment and
learnable or fixed scalar gating.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


class ConditionalGate(nn.Module):
    """Input-energy-conditioned scalar gate for additive video attention."""

    def __init__(
        self,
        gate_init: float = 0.005,
        hidden_dim: int = 32,
        linear_output: bool = False,
    ):
        super().__init__()
        modules: list[nn.Module] = [
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        ]
        if not linear_output:
            modules.append(nn.Sigmoid())
        self.gate_mlp = nn.Sequential(*modules)
        if linear_output:
            with torch.no_grad():
                nn.init.zeros_(self.gate_mlp[-1].weight)
                nn.init.zeros_(self.gate_mlp[-1].bias)
                nn.init.xavier_uniform_(self.gate_mlp[0].weight, gain=0.1)
                nn.init.zeros_(self.gate_mlp[0].bias)
            return
        if 0.0001 < gate_init < 0.9999:
            target_logit = math.log(gate_init / (1.0 - gate_init))
        else:
            target_logit = 0.0
        with torch.no_grad():
            nn.init.zeros_(self.gate_mlp[-2].weight)
            nn.init.constant_(self.gate_mlp[-2].bias, target_logit)
            nn.init.xavier_uniform_(self.gate_mlp[0].weight, gain=0.1)
            nn.init.zeros_(self.gate_mlp[0].bias)

    def forward(self, feature: Tensor) -> Tensor:
        feature = feature.float()
        if feature.ndim == 3:
            energy = feature.std(dim=-1).mean(dim=-1)
        elif feature.ndim == 4:
            energy = feature.std(dim=[2, 3]).mean(dim=-1)
        else:
            energy = feature.std().unsqueeze(0)
        energy_n = torch.tanh(energy * 2.0)
        return self.gate_mlp(energy_n.unsqueeze(-1))


class DIALVideoKVProjector(nn.Module):
    """Projects frozen video DiT features into per-layer K/V tensors for DIAL."""

    SHALLOW_LAYERS = tuple(range(0, 12))
    MIDDLE_LAYERS = tuple(range(12, 24))
    DEEP_LAYERS = tuple(range(24, 36))
    DEFAULT_SOURCES = ("blocks.16", "blocks.33", "blocks.49")

    _POOL_SHAPES = {
        4: ((1, 2, 2), (2, 2)),
        8: ((2, 2, 2), (2, 2)),
        16: ((1, 4, 4), (4, 4)),
        32: ((1, 4, 8), (4, 8)),
        64: ((4, 4, 4), (4, 4)),
        80: ((5, 4, 4), (4, 4)),
    }

    def __init__(
        self,
        *,
        num_layers: int = 36,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        num_prefix_tokens: int = 64,
        shared_hidden_dim: int = 512,
        video_hidden_dim: int = 5376,
        gate_init: float = 0.01,
        gate_hidden_dim: int = 32,
        learnable_gate: bool = False,
        skip_threshold: float = 0.0,
        linear_gate_output: bool = False,
        enabled_layers: tuple[int, ...] | None = tuple(range(12, 24)),
        strict_grid: bool = False,
        source_names: tuple[str, str, str] | None = None,
        feature_backbone: str = "minimax_h3_dit_history4",
        fuse_all_sources_for_enabled_layers: bool = False,
        goal_hidden_dim: int = 2048,
        kv_magnitude_align: bool = False,
        kv_magnitude_align_init: float = 1.0,
    ):
        super().__init__()
        if num_prefix_tokens not in self._POOL_SHAPES:
            raise ValueError(
                f"num_prefix_tokens must be one of {sorted(self._POOL_SHAPES)}, got {num_prefix_tokens}"
            )
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_prefix_tokens = num_prefix_tokens
        self.pool_shape, self.spatial_pool_shape = self._POOL_SHAPES[num_prefix_tokens]
        self.shared_hidden_dim = shared_hidden_dim
        self.video_hidden_dim = video_hidden_dim
        self.goal_hidden_dim = goal_hidden_dim
        self.learnable_gate = learnable_gate
        self.skip_threshold = skip_threshold

        selected = tuple(range(num_layers)) if enabled_layers is None else tuple(enabled_layers)
        if not selected:
            raise ValueError("enabled_layers cannot be empty")
        if len(set(selected)) != len(selected) or any(i < 0 or i >= num_layers for i in selected):
            raise ValueError(f"Invalid enabled_layers={selected} for num_layers={num_layers}")
        self.enabled_layers = tuple(sorted(selected))
        self.enabled_layer_set = frozenset(self.enabled_layers)
        self.strict_grid = bool(strict_grid)
        self.source_names = tuple(source_names or self.DEFAULT_SOURCES)
        if len(self.source_names) != 3:
            raise ValueError("source_names must contain exactly 3 hook names (shallow, middle, deep)")
        self.feature_backbone = str(feature_backbone)
        self.fuse_all_sources_for_enabled_layers = bool(fuse_all_sources_for_enabled_layers)

        self.kv_magnitude_align = bool(kv_magnitude_align)
        self.kv_align_k_gain: nn.Parameter | None = None
        self.kv_align_v_gain: nn.Parameter | None = None
        if self.kv_magnitude_align:
            self.kv_align_k_gain = nn.Parameter(
                torch.full((num_layers,), float(kv_magnitude_align_init))
            )
            self.kv_align_v_gain = nn.Parameter(
                torch.full((num_layers,), float(kv_magnitude_align_init))
            )

        self.modality_embedding = nn.Parameter(torch.zeros(1, 1, shared_hidden_dim))
        self.source_depth_embedding = nn.Embedding(3, shared_hidden_dim)
        self.target_layer_embedding = nn.Embedding(num_layers, shared_hidden_dim)
        self.time_embedding = nn.Embedding(self.pool_shape[0], shared_hidden_dim)
        self.row_embedding = nn.Embedding(self.spatial_pool_shape[0], shared_hidden_dim)
        self.col_embedding = nn.Embedding(self.spatial_pool_shape[1], shared_hidden_dim)
        nn.init.normal_(self.modality_embedding, std=0.02)
        for emb in (
            self.source_depth_embedding,
            self.target_layer_embedding,
            self.time_embedding,
            self.row_embedding,
            self.col_embedding,
        ):
            nn.init.normal_(emb.weight, std=0.02)

        kv_dim = num_kv_heads * head_dim
        for name, layers in (
            ("shallow", self.SHALLOW_LAYERS),
            ("middle", self.MIDDLE_LAYERS),
            ("deep", self.DEEP_LAYERS),
        ):
            pool = nn.AdaptiveAvgPool3d(self.pool_shape)
            proj = nn.Sequential(
                nn.LayerNorm(video_hidden_dim),
                nn.Linear(video_hidden_dim, shared_hidden_dim),
                nn.GELU(),
            )
            k_projs = nn.ModuleList([nn.Linear(shared_hidden_dim, kv_dim) for _ in layers])
            v_projs = nn.ModuleList([nn.Linear(shared_hidden_dim, kv_dim) for _ in layers])
            for head in list(k_projs) + list(v_projs):
                nn.init.normal_(head.weight, mean=0.0, std=0.01)
                nn.init.zeros_(head.bias)
            setattr(self, f"{name}_pool", pool)
            setattr(self, f"{name}_proj", proj)
            setattr(self, f"{name}_k_projs", k_projs)
            setattr(self, f"{name}_v_projs", v_projs)

        self.cond_gates = nn.ModuleList(
            [
                ConditionalGate(
                    gate_init=gate_init,
                    hidden_dim=gate_hidden_dim,
                    linear_output=linear_gate_output,
                )
                for _ in range(num_layers)
            ]
        )
        self.bridge_head = nn.Sequential(
            nn.LayerNorm(shared_hidden_dim),
            nn.Linear(shared_hidden_dim, shared_hidden_dim),
            nn.GELU(),
            nn.Linear(shared_hidden_dim, goal_hidden_dim),
        )
        self._last_gate_values: dict[int, float] = {}
        self._kv_rms_values: dict[int, float] = {}
        self._last_shared_outputs: list[Tensor] = []
        self._last_bridge_output: Tensor | None = None
        self.no_avg_token_select = self.num_prefix_tokens >= 16
        self._freeze_disabled_paths()

    def _freeze_disabled_paths(self) -> None:
        """Freeze inactive layer groups so DDP works with ``find_unused_parameters=False``."""
        for name, layer_indices in (
            ("shallow", self.SHALLOW_LAYERS),
            ("middle", self.MIDDLE_LAYERS),
            ("deep", self.DEEP_LAYERS),
        ):
            enabled_in_group = [i for i in layer_indices if i in self.enabled_layer_set]
            if not enabled_in_group and not self.fuse_all_sources_for_enabled_layers:
                for param in getattr(self, f"{name}_proj").parameters():
                    param.requires_grad_(False)
            for local_idx, layer_idx in enumerate(layer_indices):
                if layer_idx in self.enabled_layer_set:
                    continue
                for module_name in (f"{name}_k_projs", f"{name}_v_projs"):
                    for param in getattr(self, module_name)[local_idx].parameters():
                        param.requires_grad_(False)
                for param in self.cond_gates[layer_idx].parameters():
                    param.requires_grad_(False)

    def _apply_kv_magnitude_align(self, x: Tensor, gain: Tensor) -> Tensor:
        """Per-(token, head) RMS normalization in FP32 followed by a learnable scalar gain."""
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (x.float() / rms * gain.float()).to(x.dtype)

    def _layer_group(self, layer_idx: int) -> tuple[str, tuple[int, ...], int]:
        for name, layer_indices in (
            ("shallow", self.SHALLOW_LAYERS),
            ("middle", self.MIDDLE_LAYERS),
            ("deep", self.DEEP_LAYERS),
        ):
            if layer_idx in layer_indices:
                return name, layer_indices, layer_indices.index(layer_idx)
        raise ValueError(f"layer_idx={layer_idx} is outside configured DIAL layers")

    def _process_group(
        self,
        feature: Tensor,
        batch_size: int,
        name: str,
        dtype: torch.dtype,
        grid_thw: Tensor | None,
        source_index: int,
    ) -> Tensor:
        pool = getattr(self, f"{name}_pool")
        proj = getattr(self, f"{name}_proj")
        if self.strict_grid and feature.ndim != 3:
            raise ValueError(f"Expected [B, tokens, hidden], got {tuple(feature.shape)}")
        if self.strict_grid and grid_thw is None:
            raise ValueError("strict_grid=True requires _grid_thw metadata")
        if feature.ndim == 3:
            feat = feature[:batch_size].to(dtype=dtype)
        elif feature.ndim == 4:
            feat = feature[:batch_size].flatten(2).to(dtype=dtype)
        else:
            raise ValueError(f"Unexpected feature shape {tuple(feature.shape)}")

        if feature.ndim == 3 and grid_thw is not None:
            t, h, w = (int(x) for x in grid_thw.detach().cpu().tolist())
            if t * h * w != feat.shape[1]:
                raise ValueError(f"Grid {t}x{h}x{w} does not match token count {feat.shape[1]}")
            feat_grid = feat.reshape(batch_size, t, h, w, feat.shape[-1])
            if self.no_avg_token_select:
                t_idx = torch.linspace(0, t - 1, self.pool_shape[0], device=feat.device).round().long()
                r_idx = torch.linspace(0, h - 1, self.spatial_pool_shape[0], device=feat.device).round().long()
                c_idx = torch.linspace(0, w - 1, self.spatial_pool_shape[1], device=feat.device).round().long()
                coords = torch.cartesian_prod(t_idx, r_idx, c_idx)
                pooled = feat_grid[:, coords[:, 0], coords[:, 1], coords[:, 2], :]
            else:
                feat_3d = feat_grid.permute(0, 4, 1, 2, 3)
                pooled = pool(feat_3d).flatten(2).transpose(1, 2)
        else:
            pooled = nn.functional.adaptive_avg_pool1d(
                feat.transpose(1, 2), self.num_prefix_tokens
            ).transpose(1, 2)

        shared = proj(pooled)
        coords = torch.cartesian_prod(
            torch.arange(self.pool_shape[0], device=shared.device),
            torch.arange(self.spatial_pool_shape[0], device=shared.device),
            torch.arange(self.spatial_pool_shape[1], device=shared.device),
        )
        pos = (
            self.time_embedding(coords[:, 0])
            + self.row_embedding(coords[:, 1])
            + self.col_embedding(coords[:, 2])
        ).unsqueeze(0)
        src = self.source_depth_embedding(
            torch.tensor(source_index, device=shared.device)
        ).view(1, 1, -1)
        return shared + self.modality_embedding + src + pos

    def forward(
        self,
        features: dict[str, Tensor],
        batch_size: int,
    ) -> tuple[dict[int, dict[str, Tensor]], dict[int, Tensor], list[int]]:
        """Project video features into ``(kv_prefix, gates, active_layers)``."""
        self._last_gate_values.clear()
        self._kv_rms_values.clear()
        if self.fuse_all_sources_for_enabled_layers:
            return self._forward_fused_sources(features, batch_size)

        shallow_source, middle_source, deep_source = self.source_names
        param_dtype = next(self.parameters()).dtype
        grid_thw = features.get("_grid_thw")
        kv_prefix: dict[int, dict[str, Tensor]] = {}
        gates: dict[int, Tensor] = {}
        active_layers: list[int] = []
        self._last_shared_outputs = []

        for source_index, (name, source, layer_indices) in enumerate(
            (
                ("shallow", shallow_source, self.SHALLOW_LAYERS),
                ("middle", middle_source, self.MIDDLE_LAYERS),
                ("deep", deep_source, self.DEEP_LAYERS),
            )
        ):
            if not any(i in self.enabled_layer_set for i in layer_indices):
                continue
            if source not in features:
                raise KeyError(f"Missing feature {source!r}; got {list(features.keys())}")
            feat = features[source]
            if feat.ndim == 4:
                if self.no_avg_token_select:
                    raise ValueError(
                        f"Token-preserving projector expects [B, tokens, hidden], got {tuple(feat.shape)}"
                    )
                feat = feat.mean(dim=0, keepdim=True) if feat.shape[0] > batch_size else feat
            shared = self._process_group(feat, batch_size, name, param_dtype, grid_thw, source_index)
            self._last_shared_outputs.append(shared)
            k_projs = getattr(self, f"{name}_k_projs")
            v_projs = getattr(self, f"{name}_v_projs")

            for local_idx, layer_idx in enumerate(layer_indices):
                if layer_idx not in self.enabled_layer_set:
                    continue
                layer_id = torch.tensor(layer_idx, device=shared.device)
                layer_shared = shared + self.target_layer_embedding(layer_id).view(1, 1, -1)
                k = k_projs[local_idx](layer_shared).view(
                    batch_size, self.num_prefix_tokens, self.num_kv_heads, self.head_dim
                )
                v = v_projs[local_idx](layer_shared).view(
                    batch_size, self.num_prefix_tokens, self.num_kv_heads, self.head_dim
                )
                if self.kv_magnitude_align:
                    assert self.kv_align_k_gain is not None and self.kv_align_v_gain is not None
                    k = self._apply_kv_magnitude_align(k, self.kv_align_k_gain[layer_idx])
                    v = self._apply_kv_magnitude_align(v, self.kv_align_v_gain[layer_idx])
                gate = self.cond_gates[layer_idx](feat)
                gate_val = float(gate.mean().detach().cpu())
                self._last_gate_values[layer_idx] = gate_val
                self._kv_rms_values[layer_idx] = float(
                    (k.pow(2).mean() + v.pow(2).mean()).sqrt().detach().cpu()
                )
                kv_prefix[layer_idx] = {"key_states": k, "value_states": v}
                gates[layer_idx] = gate
                if gate_val >= self.skip_threshold:
                    active_layers.append(layer_idx)

        if self._last_shared_outputs:
            shared_all = torch.stack(self._last_shared_outputs, dim=0).mean(dim=0)
            self._last_bridge_output = self.bridge_head(shared_all.mean(dim=1))
        else:
            self._last_bridge_output = None
        return kv_prefix, gates, active_layers

    def _forward_fused_sources(
        self,
        features: dict[str, Tensor],
        batch_size: int,
    ) -> tuple[dict[int, dict[str, Tensor]], dict[int, Tensor], list[int]]:
        for src in self.source_names:
            if src not in features:
                raise KeyError(f"Missing feature {src!r}; got {list(features.keys())}")
        param_dtype = next(self.parameters()).dtype
        grid_thw = features.get("_grid_thw")
        shared_sources: list[Tensor] = []
        gate_sources: list[Tensor] = []
        for source_index, (name, source) in enumerate(
            zip(("shallow", "middle", "deep"), self.source_names)
        ):
            feat = features[source]
            if feat.ndim != 3:
                raise ValueError(f"Expected [B, tokens, hidden] for {source}, got {tuple(feat.shape)}")
            gate_sources.append(feat[:batch_size].to(dtype=param_dtype))
            shared_sources.append(
                self._process_group(feat, batch_size, name, param_dtype, grid_thw, source_index)
            )
        shared_all = torch.stack(shared_sources, dim=0).mean(dim=0)
        gate_feature = torch.stack(gate_sources, dim=0).mean(dim=0)
        kv_prefix: dict[int, dict[str, Tensor]] = {}
        gates: dict[int, Tensor] = {}
        active_layers: list[int] = []
        self._last_shared_outputs = [shared_all]

        for layer_idx in self.enabled_layers:
            name, _layer_indices, local_idx = self._layer_group(layer_idx)
            layer_id = torch.tensor(layer_idx, device=shared_all.device)
            layer_shared = shared_all + self.target_layer_embedding(layer_id).view(1, 1, -1)
            k = getattr(self, f"{name}_k_projs")[local_idx](layer_shared).view(
                batch_size, self.num_prefix_tokens, self.num_kv_heads, self.head_dim
            )
            v = getattr(self, f"{name}_v_projs")[local_idx](layer_shared).view(
                batch_size, self.num_prefix_tokens, self.num_kv_heads, self.head_dim
            )
            if self.kv_magnitude_align:
                assert self.kv_align_k_gain is not None and self.kv_align_v_gain is not None
                k = self._apply_kv_magnitude_align(k, self.kv_align_k_gain[layer_idx])
                v = self._apply_kv_magnitude_align(v, self.kv_align_v_gain[layer_idx])
            gate = self.cond_gates[layer_idx](gate_feature)
            gate_val = float(gate.mean().detach().cpu())
            self._last_gate_values[layer_idx] = gate_val
            self._kv_rms_values[layer_idx] = float(
                (k.pow(2).mean() + v.pow(2).mean()).sqrt().detach().cpu()
            )
            kv_prefix[layer_idx] = {"key_states": k, "value_states": v}
            gates[layer_idx] = gate
            if gate_val >= self.skip_threshold:
                active_layers.append(layer_idx)

        self._last_bridge_output = self.bridge_head(shared_all.mean(dim=1))
        return kv_prefix, gates, active_layers

    def reset_linear_gates(self, value: float = 0.0) -> None:
        """Set linear gate output heads to a constant initial value."""
        with torch.no_grad():
            for cg in self.cond_gates:
                last = cg.gate_mlp[-1]
                nn.init.zeros_(last.weight)
                nn.init.constant_(last.bias, value)

    def zero_init_output_heads(self) -> None:
        """Zero-initialize active K/V output heads for identity startup."""
        with torch.no_grad():
            for name, layer_indices in (
                ("shallow", self.SHALLOW_LAYERS),
                ("middle", self.MIDDLE_LAYERS),
                ("deep", self.DEEP_LAYERS),
            ):
                k_projs = getattr(self, f"{name}_k_projs")
                v_projs = getattr(self, f"{name}_v_projs")
                for local_idx, layer_idx in enumerate(layer_indices):
                    if layer_idx not in self.enabled_layer_set:
                        continue
                    for head in (k_projs[local_idx], v_projs[local_idx]):
                        nn.init.zeros_(head.weight)
                        nn.init.zeros_(head.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "num_prefix_tokens": self.num_prefix_tokens,
            "shared_hidden_dim": self.shared_hidden_dim,
            "goal_hidden_dim": self.goal_hidden_dim,
            "video_hidden_dim": self.video_hidden_dim,
            "learnable_gate": self.learnable_gate,
            "skip_threshold": self.skip_threshold,
            "enabled_layers": list(self.enabled_layers),
            "fuse_all_sources_for_enabled_layers": self.fuse_all_sources_for_enabled_layers,
            "kv_magnitude_align": self.kv_magnitude_align,
            "strict_grid": self.strict_grid,
            "feature_backbone": self.feature_backbone,
            "feature_source_names": list(self.source_names),
        }


def create_dial_h3_projector(
    *,
    num_layers: int = 36,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    num_prefix_tokens: int = 16,
    shared_hidden_dim: int = 512,
    gate_init: float = 0.01,
    learnable_gate: bool = False,
    linear_gate_output: bool = False,
    enabled_layers: tuple[int, ...] | None = tuple(range(12, 24)),
    strict_grid: bool = False,
    goal_hidden_dim: int = 2048,
) -> DIALVideoKVProjector:
    """Create a multi-block MiniMax-H3 projector for DIAL."""
    return DIALVideoKVProjector(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_prefix_tokens=num_prefix_tokens,
        shared_hidden_dim=shared_hidden_dim,
        video_hidden_dim=5376,
        gate_init=gate_init,
        learnable_gate=learnable_gate,
        linear_gate_output=linear_gate_output,
        enabled_layers=enabled_layers,
        strict_grid=strict_grid,
        source_names=("blocks.16", "blocks.33", "blocks.49"),
        feature_backbone="minimax_h3_fl2va",
        goal_hidden_dim=goal_hidden_dim,
    )


def create_dial_h3_history4_projector(
    *,
    num_layers: int = 36,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    num_prefix_tokens: int = 64,
    shared_hidden_dim: int = 512,
    gate_init: float = 0.01,
    learnable_gate: bool = True,
    linear_gate_output: bool = True,
    enabled_layers: tuple[int, ...] | None = tuple(range(12, 24)),
    strict_grid: bool = False,
    goal_hidden_dim: int = 2048,
    kv_magnitude_align: bool = True,
    kv_magnitude_align_init: float = 1.0,
    block_index: int = 36,
) -> DIALVideoKVProjector:
    """Create a 4-frame clean-history MiniMax-H3 projector targeting DIAL middle layers."""
    src = f"blocks.{int(block_index)}"
    return DIALVideoKVProjector(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_prefix_tokens=num_prefix_tokens,
        shared_hidden_dim=shared_hidden_dim,
        video_hidden_dim=5376,
        gate_init=gate_init,
        learnable_gate=learnable_gate,
        linear_gate_output=linear_gate_output,
        enabled_layers=enabled_layers,
        strict_grid=strict_grid,
        source_names=(src, src, src),
        feature_backbone=f"minimax_h3_dit_block{int(block_index)}_history4",
        fuse_all_sources_for_enabled_layers=False,
        goal_hidden_dim=goal_hidden_dim,
        kv_magnitude_align=kv_magnitude_align,
        kv_magnitude_align_init=kv_magnitude_align_init,
    )
