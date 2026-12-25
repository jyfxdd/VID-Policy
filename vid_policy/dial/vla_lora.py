"""Scoped LoRA adapter helpers for the DIAL receiver architecture."""
from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

_QWEN_ATTN = re.compile(
    r"(?:^|\.)backbone\.vlm_model(?:\.language_model)?(?:\.model)?\.layers\."
    r"(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
)
_ACTION_ATTN = re.compile(
    r"(?:^|\.)action_head\.(vl_self_attention|model)\.transformer_blocks\.\d+\."
    r"attn[12]\.(to_q|to_k|to_v|to_out\.0)$"
)


def discover_vla_lora_targets(
    model: nn.Module,
    *,
    dial_layers: tuple[int, ...] = tuple(range(24, 36)),
) -> dict[str, list[str]]:
    """Return Linear module names eligible for DIAL LoRA adaptation."""
    groups: dict[str, list[str]] = {
        "dial_deep_attention": [],
        "conditioning_attention": [],
        "action_attention": [],
    }
    allowed_layers = {int(layer) for layer in dial_layers}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        qwen_match = _QWEN_ATTN.search(name)
        if qwen_match and int(qwen_match.group(1)) in allowed_layers:
            groups["dial_deep_attention"].append(name)
            continue
        action_match = _ACTION_ATTN.search(name)
        if action_match:
            group = (
                "conditioning_attention"
                if action_match.group(1) == "vl_self_attention"
                else "action_attention"
            )
            groups[group].append(name)

    groups = {key: sorted(set(value)) for key, value in groups.items()}
    expected_deep = len(allowed_layers) * 4
    if len(groups["dial_deep_attention"]) != expected_deep:
        raise RuntimeError(
            f"DIAL attention target mismatch: expected={expected_deep}, "
            f"found={len(groups['dial_deep_attention'])}"
        )
    for group in ("conditioning_attention", "action_attention"):
        if not groups[group]:
            raise RuntimeError(f"Required LoRA target group is empty: {group}")
    return groups


def install_vla_lora(
    model: nn.Module,
    *,
    rank: int = 32,
    alpha: int = 32,
    dropout: float = 0.0,
    dial_layers: tuple[int, ...] = tuple(range(24, 36)),
    adapter_name: str = "vla_lora",
) -> dict[str, Any]:
    """Inject LoRA adapters into the registered DIAL attention projections."""
    if rank <= 0 or alpha <= 0 or not 0.0 <= dropout < 1.0:
        raise ValueError(f"Invalid LoRA config: rank={rank}, alpha={alpha}, dropout={dropout}")
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError as exc:
        raise RuntimeError("DIAL VLA-LoRA requires `peft`") from exc

    target_groups = discover_vla_lora_targets(model, dial_layers=dial_layers)
    targets = sorted(name for names in target_groups.values() for name in names)
    config = LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        target_modules=targets,
        lora_dropout=float(dropout),
        bias="none",
    )
    inject_adapter_in_model(config, model, adapter_name=adapter_name)

    trainable = []
    forbidden = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if ".lora_A." not in name and ".lora_B." not in name:
                forbidden.append(name)
            trainable.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "numel": int(parameter.numel()),
                }
            )
    if forbidden:
        raise RuntimeError(f"Non-LoRA DIAL parameters became trainable: {forbidden}")
    if not trainable:
        raise RuntimeError("VLA LoRA injection produced no trainable tensors")
    return {
        "adapter_name": adapter_name,
        "rank": int(rank),
        "alpha": int(alpha),
        "dropout": float(dropout),
        "target_groups": target_groups,
        "target_module_count": len(targets),
        "trainable": trainable,
        "trainable_numel": sum(item["numel"] for item in trainable),
    }


def vla_lora_named_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and (".lora_A." in name or ".lora_B." in name)
    ]


def vla_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    selected = {
        name: tensor.detach().cpu()
        for name, tensor in state.items()
        if ".lora_A." in name or ".lora_B." in name
    }
    if not selected:
        raise RuntimeError("Cannot save empty VLA LoRA state")
    return selected


def load_vla_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    runtime = {name for name in model.state_dict() if ".lora_A." in name or ".lora_B." in name}
    incoming = set(state)
    if runtime != incoming:
        raise RuntimeError(
            f"VLA LoRA key mismatch: missing={sorted(runtime - incoming)}, "
            f"unexpected={sorted(incoming - runtime)}"
        )
    result = model.load_state_dict(state, strict=False)
    unexpected = [name for name in result.unexpected_keys if name in incoming]
    missing_lora = [name for name in result.missing_keys if name in runtime]
    if unexpected or missing_lora:
        raise RuntimeError(
            f"VLA LoRA load failed: missing={missing_lora}, unexpected={unexpected}"
        )


def install_vla_lora_from_checkpoint(
    model: nn.Module,
    checkpoint: str | Path | dict[str, Any],
) -> dict[str, Any] | None:
    """Install and strictly load a saved DIAL VLA-LoRA payload."""
    ckpt = (
        torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    config = ckpt.get("vla_lora_config")
    state = ckpt.get("vla_lora_state_dict")
    if config is None and state is None:
        return None
    if not isinstance(config, dict) or not isinstance(state, dict) or not state:
        raise RuntimeError("Incomplete VLA-LoRA payload: both config and state are required")

    deep_targets = config.get("target_groups", {}).get("dial_deep_attention", [])
    dial_layers = sorted(
        {
            int(match.group(1))
            for name in deep_targets
            if (match := _QWEN_ATTN.search(str(name))) is not None
        }
    )
    if not dial_layers:
        raise RuntimeError("Checkpoint VLA-LoRA config has no valid DIAL layer targets")

    runtime = install_vla_lora(
        model,
        rank=int(config["rank"]),
        alpha=int(config["alpha"]),
        dropout=float(config["dropout"]),
        dial_layers=tuple(dial_layers),
        adapter_name=str(config.get("adapter_name", "vla_lora")),
    )
    for key in ("rank", "alpha", "dropout", "target_groups", "target_module_count"):
        if key in config and runtime.get(key) != config[key]:
            raise RuntimeError(
                f"VLA-LoRA config mismatch for {key}: "
                f"checkpoint={config[key]!r}, runtime={runtime.get(key)!r}"
            )
    load_vla_lora_state_dict(model, state)
    return {
        "adapter_name": runtime["adapter_name"],
        "dial_layers": dial_layers,
        "state_tensor_count": len(state),
        "trainable_numel": runtime["trainable_numel"],
    }


@contextlib.contextmanager
def disable_vla_lora(model: nn.Module) -> Iterator[None]:
    """Temporarily disable LoRA adapters (e.g., to evaluate the native DIAL baseline)."""
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
    except ImportError:
        yield
        return
    layers = [module for module in model.modules() if isinstance(module, BaseTunerLayer)]
    if not layers:
        yield
        return
    for layer in layers:
        layer.enable_adapters(enabled=False)
    try:
        yield
    finally:
        for layer in layers:
            layer.enable_adapters(enabled=True)
