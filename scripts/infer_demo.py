"""Minimal inference demo for VID-Policy (WALA + MiniMax-H3).

Example:
    python scripts/infer_demo.py \
        --native-ckpt /path/to/native_wala_gr1.pt \
        --delta-ckpt /path/to/vid_policy_wala_h3_step25400.pt \
        --config configs/wala_h3_r32_train.yaml \
        --base-vlm /path/to/Qwen3-VL-4B-Instruct \
        --frames f0.png f1.png f2.png f3.png \
        --instruction "pick up the milk, place it into the microwave and close the microwave" \
        --optimize-h3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from vid_policy.checkpoint_utils import load_vid_policy_delta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-chunk VID-Policy inference")
    parser.add_argument("--native-ckpt", type=Path, required=True)
    parser.add_argument("--delta-ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/wala_h3_r32_train.yaml"))
    parser.add_argument("--base-vlm", type=str, default=None)
    parser.add_argument("--frames", nargs=4, type=Path, required=True, help="4 history frames [t-6, t-4, t-2, t]")
    parser.add_argument("--instruction", type=str, required=True, help="Natural-language instruction or RoboCasa task ID")
    parser.add_argument("--prompt-mode", choices=("auto", "natural", "canonical"), default="auto")
    parser.add_argument("--optimize-h3", action="store_true", help="Enable 3.80x static-context caches")
    parser.add_argument("--video-off", action="store_true", help="Disable H3 video branch (ablation)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-verify-hash", action="store_true")
    args = parser.parse_args()

    model, meta = load_vid_policy_delta(
        args.native_ckpt,
        args.delta_ckpt,
        args.config,
        base_vlm_path=args.base_vlm,
        device=args.device,
        verify_hashes=not args.no_verify_hash,
        enable_h3=not args.video_off,
        enable_static_cache=args.optimize_h3,
        prompt_mode=args.prompt_mode,
    )
    model.h3_wala_injector.h3_enabled = not args.video_off
    print(f"Loaded step={meta['global_step']} device={meta['device']} params={meta['trainable_params']:,}")

    history = [Image.open(p).convert("RGB").resize((256, 256)) for p in args.frames]
    example = {
        "image": [[history, []]],
        "lang": args.instruction,
        "state": np.zeros((1, 47), dtype=np.float32),
    }

    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.predict_action([example])
    elapsed = time.perf_counter() - t0

    actions = np.asarray(output["normalized_actions"])
    executed = actions[..., :29]
    print(f"Predicted action chunk: full={actions.shape}, executed={executed.shape}, latency={elapsed:.3f}s")


if __name__ == "__main__":
    main()
