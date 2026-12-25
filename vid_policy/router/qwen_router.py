"""Lightweight Qwen3.5-0.8B binary router with rank-8 LoRA (Appendix F).

Predicts at each action chunk whether to route execution to Native WALA (digit
``"0"``) or WALA + MiniMax-H3 (digit ``"1"``) from the current RGB image,
canonical task class, and normalized 47-D robot state.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn

ADAPTED_LAYERS = frozenset({3, 7, 11, 15, 19, 23})


class LoRALinear(nn.Module):
    """Low-rank adapter wrapped around a frozen ``nn.Linear`` projection."""

    def __init__(self, base: nn.Linear, rank: int = 8):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.a = nn.Parameter(torch.empty(self.rank, base.in_features, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original = self.base(x)
        delta = nn.functional.linear(nn.functional.linear(x.float(), self.a), self.b)
        return original + delta.to(original.dtype)


def load_router_model(
    model_path: str | Path,
    device: str | torch.device = "cpu",
    *,
    rank: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool = True,
) -> tuple[nn.Module, Any, torch.Tensor, list[str]]:
    """Load frozen Qwen3.5-0.8B and attach rank-8 LoRA on selected attention layers."""
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=local_files_only)
    processor.tokenizer.padding_side = "left"
    processor.image_processor.min_pixels = 256 * 256
    processor.image_processor.max_pixels = 256 * 256

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path),
        local_files_only=local_files_only,
        dtype=dtype,
        attn_implementation="eager",
    )
    model.requires_grad_(False)

    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and re.fullmatch(
            r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
            name,
        )
    ]
    if len(targets) != 24:
        raise RuntimeError(f"Expected 24 attention target modules, found {len(targets)}: {targets}")
    found_layers = {int(name.split(".")[3]) for name in targets}
    if found_layers != ADAPTED_LAYERS:
        raise RuntimeError(f"Expected adapted layers {sorted(ADAPTED_LAYERS)}, found {sorted(found_layers)}")

    for name in targets:
        parent_name, field = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, field, LoRALinear(getattr(parent, field), rank=rank))

    ids = [processor.tokenizer.encode(text, add_special_tokens=False) for text in ("0", "1")]
    if not all(len(value) == 1 for value in ids) or ids[0] == ids[1]:
        raise RuntimeError(f"Expected distinct single-token ids for '0'/'1', got {ids}")

    model.to(device)
    answer_ids = torch.tensor([value[0] for value in ids], device=device)
    return model, processor, answer_ids, targets


def format_router_prompt(
    processor: Any,
    rgb: np.ndarray,
    state: np.ndarray,
    task: str,
) -> tuple[str, Image.Image]:
    """Format current RGB observation, canonical task class, and 47-D robot state."""
    rgb = np.asarray(rgb)
    state = np.asarray(state, dtype=np.float32).reshape(47)
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image of shape (256, 256, 3), got {rgb.dtype} {rgb.shape}")
    if not np.isfinite(state).all():
        raise ValueError("Robot state contains non-finite values")

    text = (
        "Choose a robot policy from the current observation. "
        "Answer 0 for Native WALA or 1 for WALA with H3. "
        f"Task class: {task}. Normalized current robot state: "
        + ",".join(format(float(value), ".5g") for value in state)
        + ". Answer one digit only."
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return prompt, Image.fromarray(rgb)


class RouterDataset:
    """Episode-grouped dataset wrapper for training and validating the Qwen3.5 router."""

    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        self.rows = [json.loads(line) for line in (root / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
        self.rgb = np.load(root / "current_rgb.npy", mmap_mode="r")
        self.state = np.load(root / "state47.npy", mmap_mode="r")
        self.labels = np.asarray([int(row["h3_vs_native_label"]) for row in self.rows], dtype=np.int64)
        self.train_indices = np.asarray(
            [i for i, row in enumerate(self.rows) if row.get("split") == "train"], dtype=np.int64
        )
        self.val_indices = np.asarray(
            [i for i, row in enumerate(self.rows) if row.get("split") == "validation"], dtype=np.int64
        )

    def batch(self, indices: np.ndarray, processor: Any, device: str | torch.device) -> dict[str, Any]:
        prompts, images = zip(
            *(format_router_prompt(processor, self.rgb[int(i)], self.state[int(i)], self.rows[int(i)]["task"]) for i in indices)
        )
        encoded = processor(text=list(prompts), images=list(images), padding=True, return_tensors="pt")
        if not (encoded["attention_mask"][:, -1] == 1).all():
            raise RuntimeError("Final token position must be unpadded for binary logit extraction")
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded.items()
        }


def binary_logits(
    model: nn.Module,
    batch: dict[str, Any],
    answer_ids: torch.Tensor,
) -> torch.Tensor:
    """Return FP32 logits ``[B, 2]`` corresponding to ``(Native, H3)``."""
    output = model(**batch, use_cache=False, logits_to_keep=1)
    result = output.logits[:, -1].index_select(-1, answer_ids).float()
    if result.shape != (batch["input_ids"].shape[0], 2):
        raise RuntimeError(f"Unexpected binary logits shape {tuple(result.shape)}")
    return result


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract CPU copies of all trainable LoRA adapter tensors."""
    return {
        name: value.detach().cpu()
        for name, value in model.named_parameters()
        if value.requires_grad
    }


def restore_adapter(model: nn.Module, values: dict[str, torch.Tensor]) -> None:
    """Load saved LoRA adapter tensors strictly into matching trainable parameters."""
    parameters = dict(model.named_parameters())
    trainable_keys = {name for name, value in parameters.items() if value.requires_grad}
    if set(values) != trainable_keys:
        raise RuntimeError(
            f"Adapter key mismatch: missing={sorted(trainable_keys - set(values))}, "
            f"unexpected={sorted(set(values) - trainable_keys)}"
        )
    with torch.no_grad():
        for name, value in values.items():
            parameters[name].copy_(value.to(parameters[name].device))
