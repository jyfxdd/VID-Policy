"""Utilities for loading, verifying, and saving compact VID-Policy delta checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: str | Path, chunk_size: int = 16 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu:0")
    except Exception:
        pass
    return torch.device("cpu")


def load_vid_policy_delta(
    native_wala_ckpt: str | Path,
    delta_ckpt: str | Path,
    config_path: str | Path,
    *,
    base_vlm_path: str | None = None,
    device: str = "auto",
    verify_hashes: bool = True,
    h3_work_dir: str | Path = "./outputs/h3_runtime",
    enable_h3: bool = True,
    enable_static_cache: bool = True,
    prompt_mode: str = "auto",
    rank: int = 32,
    alpha: int = 32,
) -> tuple[Any, dict]:
    """Load an upstream Native WALA checkpoint overlaid with a VID-Policy delta.

    The delta archive contains all 541 trainable tensors (81,395,724 params):
    - 504 ``language_lora`` tensors (66,060,288 params)
    - 25 projector tensors: ``shared_proj``, ``k_proj``, ``v_proj`` (15,335,424 params)
    - 12 scalar FP32 ``gate_raw`` tensors (12 params)
    """
    from accelerate import init_empty_weights
    from omegaconf import OmegaConf
    from wala.model.framework.base_framework import build_framework

    from vid_policy.h3_visual_fusion import build_h3_client
    from vid_policy.wala_patch import attach_vid_policy

    native_path = Path(native_wala_ckpt)
    delta_path = Path(delta_ckpt)
    sidecar_path = delta_path.with_suffix(".json")
    receipt: dict = {}

    if sidecar_path.is_file():
        receipt = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if verify_hashes:
            if "native_sha256" in receipt and sha256_file(native_path) != receipt["native_sha256"]:
                raise ValueError(f"Native WALA SHA-256 mismatch for {native_path}")
            expected_pkg_sha = receipt.get("sha256") or receipt.get("package_sha256")
            if expected_pkg_sha and sha256_file(delta_path) != expected_pkg_sha:
                raise ValueError(f"Delta checkpoint SHA-256 mismatch for {delta_path}")

    package = torch.load(str(delta_path), map_location="cpu", weights_only=True)
    state = torch.load(str(native_path), map_location="cpu", weights_only=True)
    for key, dtype_name in package.get("casts", {}).items():
        if key in state:
            state[key] = state[key].to(getattr(torch, dtype_name))
    state.update(package["delta"])

    cfg = OmegaConf.load(str(config_path))
    cfg.framework.obs_image_size = [256, 256]
    cfg.trainer.pretrained_checkpoint = None
    if base_vlm_path is not None:
        cfg.framework.qwenvl.base_vlm = str(base_vlm_path)

    target_device = detect_device(device)
    os.environ["VID_POLICY_PROMPT_MODE"] = prompt_mode
    os.environ.setdefault("H3_BLOCK_CAPTURE_INDICES", "12,14,16,19,21,23,25,27,29,32,34,36")
    os.environ.setdefault("H3_UNET_NAME", "minimax_h3_fl2va_int8_convrot.safetensors")

    h3_client = build_h3_client(str(h3_work_dir), enable_static_cache=enable_static_cache) if enable_h3 else None
    with init_empty_weights(include_buffers=False):
        model = build_framework(cfg)
        attach_vid_policy(
            model,
            rank=rank,
            alpha=alpha,
            h3_client=h3_client,
            prompt_mode=prompt_mode,
        )

    if "model_keys" in package:
        missing = sorted(set(package["model_keys"]) - set(state.keys()))
        if missing:
            raise ValueError(f"Merged state dict is missing {len(missing)} keys; first={missing[:5]}")
    model.load_state_dict(state, strict=True, assign=True)
    del state

    gates = {k: g.detach().clone().float() for k, g in model.h3_wala_injector.gate_raw.items()}
    model.to(device=target_device, dtype=torch.bfloat16).eval()
    model.action_model.float()
    model.h3_wala_injector.gate_raw.float()
    with torch.no_grad():
        for k, value in gates.items():
            model.h3_wala_injector.gate_raw[k].copy_(value.to(target_device))

    metadata = {
        "device": str(target_device),
        "global_step": int(package.get("global_step", receipt.get("global_step", -1))),
        "delta_tensors": len(package["delta"]),
        "trainable_params": sum(t.numel() for t in package["delta"].values()),
        "gates": {k: float(v.item()) for k, v in gates.items()},
        "receipt": receipt,
    }
    return model, metadata


def save_vid_policy_delta(
    model,
    native_wala_ckpt: str | Path,
    output_pt: str | Path,
    *,
    global_step: int,
    source_model_sha256: str = "",
) -> dict:
    """Save a compact 155.6 MB delta package containing only ``h3_wala_injector.*``."""
    output_pt = Path(output_pt)
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    delta = {k: v.detach().cpu().clone() for k, v in state.items() if k.startswith("h3_wala_injector.")}
    native_sha = sha256_file(native_wala_ckpt) if Path(native_wala_ckpt).is_file() else ""
    payload = {
        "global_step": int(global_step),
        "source_model_sha256": source_model_sha256,
        "native_sha256": native_sha,
        "casts": {},
        "model_keys": sorted(state.keys()),
        "delta": delta,
    }
    torch.save(payload, str(output_pt))
    return {
        "artifact": output_pt.name,
        "bytes": output_pt.stat().st_size,
        "sha256": sha256_file(output_pt),
        "global_step": int(global_step),
        "delta_tensors": len(delta),
        "total_params": sum(v.numel() for v in delta.values()),
    }
