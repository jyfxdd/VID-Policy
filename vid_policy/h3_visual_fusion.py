"""MiniMax-H3 visual-side K/V injection and prompt resolution for WALA Qwen3-VL.

Fixes the original prompt-mapping limitation:
- ``prompt_mode="auto"`` (default): maps legacy RoboCasa task class IDs
  (e.g. ``PosttrainPnPNovelFromCuttingboardToBasketSplitA``) via
  :func:`canonical_h3_prompt`, and passes any real natural-language instruction
  straight through to the MiniMax-H3 text encoder (stripping an optional
  ``"unlocked_waist: "`` prefix).
- ``prompt_mode="natural"``: always passes cleaned natural-language
  instructions verbatim to H3 (supports arbitrary tasks and objects).
- ``prompt_mode="canonical"``: strictly uses the original 24-task RoboCasa
  mapping to reproduce the released ``step12000`` / ``step25400`` checkpoints.
"""
from __future__ import annotations

import math
import os
import re
import types
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


H3_SOURCES = (12, 14, 16, 19, 21, 23, 25, 27, 29, 32, 34, 36)
WALA_TARGETS = tuple(range(12, 24))


class LoRABranch(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: int = 16):
        super().__init__()
        self.scale = float(alpha) / float(rank)
        self.a = nn.Linear(in_features, rank, bias=False)
        self.b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x)) * self.scale


class VisionLoRAOnly(nn.Module):
    """Zero-init Vision LoRA that leaves the native attention path untouched."""

    def __init__(self, policy, rank: int = 16, alpha: int = 16):
        super().__init__()
        self.vision_qkv_lora = nn.ModuleDict({
            str(i): LoRABranch(1024, 3072, rank, alpha) for i in WALA_TARGETS
        })
        self.vision_proj_lora = nn.ModuleDict({
            str(i): LoRABranch(1024, 1024, rank, alpha) for i in WALA_TARGETS
        })
        self.lora_enabled = True
        self._patch_linear_layers(policy.qwen_vl_interface.model.visual)

    def _patch_linear_layers(self, visual) -> None:
        owner = self
        for layer in WALA_TARGETS:
            attn = visual.blocks[layer].attn
            qkv_native = attn.qkv.forward
            proj_native = attn.proj.forward

            def qkv_forward(this, x, _layer=layer, _native=qkv_native):
                native = _native(x)
                return native + owner.vision_qkv_lora[str(_layer)](x) if owner.lora_enabled else native

            def proj_forward(this, x, _layer=layer, _native=proj_native):
                native = _native(x)
                return native + owner.vision_proj_lora[str(_layer)](x) if owner.lora_enabled else native

            attn.qkv.forward = types.MethodType(qkv_forward, attn.qkv)
            attn.proj.forward = types.MethodType(proj_forward, attn.proj)


class H3WALAVisualor(nn.Module):
    """Visual-attention H3 K/V injector (WALA Schemes A and B)."""

    def __init__(self, policy, rank: int = 16, alpha: int = 16):
        super().__init__()
        self.branch = os.environ.get("H3_WALA_BRANCH", "projector_only").strip().lower()
        if self.branch not in {"projector_only", "projector_vision_lora"}:
            raise ValueError(f"Unsupported H3_WALA_BRANCH={self.branch!r}")
        self.use_vision_lora = self.branch == "projector_vision_lora"
        self.h3_enabled = True
        self.lora_enabled = True
        self.force_gate_zero = False
        self.eps = 1e-6
        self.rms_cap = 20.0
        self.gate_min = 0.0
        self.gate_cap = 1.0
        initial_gate = float(os.environ.get("H3_WALA_GATE_INIT", "0.01"))
        if not self.gate_min <= initial_gate <= self.gate_cap:
            raise ValueError(
                f"H3_WALA_GATE_INIT must be inside [{self.gate_min}, {self.gate_cap}], got {initial_gate}"
            )
        self.gate_raw = nn.ParameterDict({
            str(i): nn.Parameter(torch.tensor(initial_gate, dtype=torch.float32))
            for i in WALA_TARGETS
        })

        self.shared_proj = nn.Linear(5376, 512, bias=False)
        self.k_proj = nn.ModuleDict({str(i): nn.Linear(512, 1024, bias=False) for i in WALA_TARGETS})
        self.v_proj = nn.ModuleDict({str(i): nn.Linear(512, 1024, bias=False) for i in WALA_TARGETS})
        self.vision_qkv_lora = nn.ModuleDict()
        self.vision_proj_lora = nn.ModuleDict()
        if self.use_vision_lora:
            self.vision_qkv_lora.update({
                str(i): LoRABranch(1024, 3072, rank, alpha) for i in WALA_TARGETS
            })
            self.vision_proj_lora.update({
                str(i): LoRABranch(1024, 1024, rank, alpha) for i in WALA_TARGETS
            })
        self._features = None
        self.last_stats = {}
        self._patch_vision(policy.qwen_vl_interface.model.visual)

    def gate_value(self, layer: int) -> torch.Tensor:
        if self.force_gate_zero:
            return self.gate_raw[str(layer)] * 0.0
        return self.gate_raw[str(layer)].clamp(self.gate_min, self.gate_cap)

    @torch.no_grad()
    def project_gates_(self) -> None:
        """Projected-gradient constraint for non-negative gates in [0, 1]."""
        for parameter in self.gate_raw.values():
            parameter.clamp_(self.gate_min, self.gate_cap)

    def set_features(self, features: dict[str, torch.Tensor]) -> None:
        expected = {f"blocks.{i}" for i in H3_SOURCES}
        if set(features) != expected:
            raise ValueError(f"Expected H3 keys {sorted(expected)}, got {sorted(features)}")
        for key, value in features.items():
            if value.ndim != 3 or tuple(value.shape[1:]) != (64, 5376) or not torch.isfinite(value).all():
                raise RuntimeError(f"Invalid H3 feature tensor at {key}: shape={tuple(value.shape)}")
        self._features = features

    def clear_features(self) -> None:
        self._features = None

    def _aligned_h3(self, layer: int, native_k: torch.Tensor, native_v: torch.Tensor, sample_idx: int):
        source = H3_SOURCES[WALA_TARGETS.index(layer)]
        raw = self._features[f"blocks.{source}"][sample_idx:sample_idx + 1]
        raw = raw.to(device=native_k.device, dtype=self.shared_proj.weight.dtype)
        norm = raw * torch.rsqrt(raw.float().square().mean(dim=-1, keepdim=True) + self.eps).to(raw.dtype)
        hidden = F.gelu(self.shared_proj(norm))
        k_proj = self.k_proj[str(layer)](hidden).view(1, 64, 8, 128).transpose(1, 2)
        v_proj = self.v_proj[str(layer)](hidden).view(1, 64, 8, 128).transpose(1, 2)
        k_proj = k_proj.repeat_interleave(2, dim=1)
        v_proj = v_proj.repeat_interleave(2, dim=1)

        def match_rms(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
            src_rms = src.float().square().mean(dim=(-2, -1), keepdim=True).sqrt()
            ref_rms = ref.float().square().mean(dim=(-2, -1), keepdim=True).sqrt()
            scale = (ref_rms / (src_rms + self.eps)).clamp(max=self.rms_cap).detach()
            return (src.float() * scale).to(ref.dtype)

        return match_rms(k_proj, native_k), match_rms(v_proj, native_v)

    def _patch_vision(self, visual) -> None:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        owner = self
        for layer in WALA_TARGETS:
            attn = visual.blocks[layer].attn

            def forward(this, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, _layer=layer):
                seq = hidden_states.shape[0]
                qkv = this.qkv(hidden_states)
                if owner.use_vision_lora and owner.lora_enabled:
                    qkv = qkv + owner.vision_qkv_lora[str(_layer)](hidden_states)
                q, k, v = qkv.reshape(seq, 3, this.num_heads, this.head_dim).permute(1, 0, 2, 3).unbind(0)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
                q, k, v = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
                lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
                qs, ks, vs = [torch.split(x, lengths, dim=2) for x in (q, k, v)]
                outs = []
                if owner.h3_enabled:
                    feature_batch = len(next(iter(owner._features.values())))
                    if feature_batch <= 0 or len(lengths) % feature_batch != 0:
                        raise RuntimeError(
                            f"Cannot map {len(lengths)} visual sequences to H3 batch {feature_batch}"
                        )
                    images_per_sample = len(lengths) // feature_batch
                for image_idx, (qi, ki, vi) in enumerate(zip(qs, ks, vs)):
                    native = F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0, is_causal=False)
                    if owner.h3_enabled:
                        sample_idx = min(image_idx // images_per_sample, feature_batch - 1)
                        kh, vh = owner._aligned_h3(_layer, ki, vi, sample_idx)
                        injected = F.scaled_dot_product_attention(qi, kh, vh, dropout_p=0.0, is_causal=False)
                        native = native + owner.gate_value(_layer).to(native.dtype) * injected
                    outs.append(native.transpose(1, 2))
                x = torch.cat(outs, dim=1).reshape(seq, -1).contiguous()
                out = this.proj(x)
                if owner.use_vision_lora and owner.lora_enabled:
                    out = out + owner.vision_proj_lora[str(_layer)](x)
                return out

            attn.forward = types.MethodType(forward, attn)


def build_h3_client(run_dir: str, enable_static_cache: bool = False):
    """Instantiate the in-process MiniMax-H3 feature extractor."""
    if enable_static_cache:
        from vid_policy.h3_runtime.static_context_cache import install_static_context_cache
        install_static_context_cache()
    from vid_policy.h3_runtime.h3_features import H3InProcessBlock0Client
    return H3InProcessBlock0Client(
        os.path.join(run_dir, "h3_input"),
        os.path.join(run_dir, "h3_features"),
    )


_CLOSED_TASK_PROMPTS = {
    "PnPMilkToMicrowaveClose": "pick up the milk, place it into the microwave and close the microwave",
    "PnPPotatoToMicrowaveClose": "pick up the potato, place it into the microwave and close the microwave",
    "PnPCanToDrawerClose": "pick up the can, place it into the drawer and close the drawer",
    "PnPCupToDrawerClose": "pick up the cup, place it into the drawer and close the drawer",
    "PnPBottleToCabinetClose": "pick up the bottled water, place it into the cabinet and close the cabinet",
    "PnPWineToCabinetClose": "pick up the wine, place it into the cabinet and close the cabinet",
}

_NOVEL_PNP_WORDS = {
    "Cuttingboard": "cutting board",
    "Placemat": "placemat",
    "Plate": "plate",
    "Tray": "tray",
    "Basket": "basket",
    "Bowl": "bowl",
    "Cardboardbox": "cardboard box",
    "Pan": "pan",
    "Pot": "pot",
    "Tieredbasket": "tiered basket",
    "Tieredshelf": "tiered shelf",
}

_UNLOCKED_PREFIX = "unlocked_waist: "


def _is_robocasa_task_id(instruction: str) -> bool:
    if instruction in _CLOSED_TASK_PROMPTS:
        return True
    match = re.fullmatch(r"PosttrainPnPNovelFrom(.+)To(.+)SplitA", instruction)
    return bool(match and match.group(1) in _NOVEL_PNP_WORDS and match.group(2) in _NOVEL_PNP_WORDS)


def canonical_h3_prompt(instruction: str) -> str:
    """Legacy 24-task RoboCasa class-ID -> cached H3 prompt mapping.

    Retained solely for reproducing the released ``step12000`` / ``step25400``
    checkpoints. For the 18 ``PosttrainPnPNovelFrom*To*SplitA`` task classes,
    the original cached training prompt used ``"can"`` as the object noun.
    For new training or arbitrary natural-language instructions, use
    :func:`resolve_h3_prompt` with ``prompt_mode="natural"`` or ``"auto"``.
    """
    text = instruction.strip()
    if text.startswith(_UNLOCKED_PREFIX):
        text = text[len(_UNLOCKED_PREFIX):]
    if text in _CLOSED_TASK_PROMPTS:
        return _CLOSED_TASK_PROMPTS[text]
    match = re.fullmatch(r"PosttrainPnPNovelFrom(.+)To(.+)SplitA", text)
    if match is None:
        raise RuntimeError(f"No canonical H3 prompt mapping for task ID: {instruction!r}")
    source, destination = match.groups()
    if source not in _NOVEL_PNP_WORDS or destination not in _NOVEL_PNP_WORDS:
        raise RuntimeError(f"Unknown RoboCasa container name in task ID: {instruction!r}")
    return f"pick the can from the {_NOVEL_PNP_WORDS[source]} and place it in the {_NOVEL_PNP_WORDS[destination]}"


def resolve_h3_prompt(instruction: str, prompt_mode: str = "auto") -> str:
    """Resolve the text instruction passed to MiniMax-H3 conditioning.

    Args:
        instruction: Raw natural-language instruction or RoboCasa task ID.
        prompt_mode:
            - ``"auto"`` (default): map RoboCasa class IDs via
              :func:`canonical_h3_prompt`, and pass all other natural-language
              instructions through unchanged (after stripping any leading
              ``"unlocked_waist: "`` prefix).
            - ``"natural"``: always pass cleaned natural-language text verbatim.
            - ``"canonical"``: strictly require and apply
              :func:`canonical_h3_prompt` (exact reproduction mode).
    """
    mode = str(prompt_mode).strip().lower()
    if mode not in {"auto", "natural", "canonical"}:
        raise ValueError(f"Invalid prompt_mode={prompt_mode!r}; expected 'auto', 'natural', or 'canonical'")
    text = str(instruction or "").strip()
    if text.startswith(_UNLOCKED_PREFIX):
        text = text[len(_UNLOCKED_PREFIX):].strip()
    if not text:
        return "robot manipulation task"
    if mode == "natural":
        return text
    if mode == "canonical":
        return canonical_h3_prompt(text)
    if _is_robocasa_task_id(text):
        return canonical_h3_prompt(text)
    return text


def extract_history_features(client, histories, instructions, prompt_mode: str | None = None):
    """Extract 4-frame clean-latent MiniMax-H3 features for a batch of histories."""
    mode = prompt_mode or os.environ.get("VID_POLICY_PROMPT_MODE", "auto")
    merged = OrderedDict((f"blocks.{x}", []) for x in H3_SOURCES)
    for frames, instruction in zip(histories, instructions):
        if len(frames) != 4:
            raise RuntimeError(f"H3 history contract requires four frames, got {len(frames)}")
        resized = [frame.resize((256, 256)) for frame in frames]
        prompt = resolve_h3_prompt(instruction, prompt_mode=mode)
        outputs, _ = client.extract_block0_features_batch4(resized, prompt, height=256, width=256)
        for source in H3_SOURCES:
            key = f"blocks.{source}"
            merged[key].append(torch.cat([o[key] for o in outputs], dim=1)[0])
    return {k: torch.stack(v, dim=0) for k, v in merged.items()}
