"""Clean training entry point for VID-Policy (WALA + MiniMax-H3, rank-32 VLM-LoRA).

Supports both CUDA GPUs and Ascend 910B NPUs via Hugging Face Accelerate.
Preserves WALA's exact original objective (action + alignment + decode losses)
while updating only the 81,395,724 VID-Policy parameters:
- 504 ``language_lora`` tensors (66,060,288 params, lr=5e-6)
- 25 projector tensors: ``shared_proj``, ``k_proj``, ``v_proj`` (15,335,424 params, lr=5e-5)
- 12 FP32 scalar ``gate_raw`` tensors (12 params, lr=5e-5, weight_decay=0.0, clamped to [0, 1])

Fixes the legacy hardcoded prompt mapping:
  ``--prompt-mode auto`` (default) passes natural-language instructions verbatim
  to MiniMax-H3 and only applies the legacy 24-task canonical map when given
  RoboCasa task class IDs (e.g., ``PosttrainPnPNovelFrom...SplitA``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin
from omegaconf import OmegaConf

from vid_policy.checkpoint_utils import save_vid_policy_delta, sha256_file
from vid_policy.h3_visual_fusion import build_h3_client
from vid_policy.wala_patch import attach_vid_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VID-Policy (WALA + MiniMax-H3, rank-32 VLM-LoRA)")
    parser.add_argument("--config", type=Path, default=Path("configs/wala_h3_r32_train.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--native-ckpt", type=Path, default=None, help="Override trainer.pretrained_checkpoint")
    parser.add_argument("--resume-delta", type=Path, default=None, help="Optional delta checkpoint to resume from")
    parser.add_argument("--prompt-mode", choices=("auto", "natural", "canonical"), default=None)
    parser.add_argument("--optimize-h3", action="store_true", help="Enable exact H3 static-context caches (3.80x)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--gc-mode", choices=("full", "h3_layers", "off"), default="full")
    return parser.parse_args()


def build_optimizer_and_scheduler(model, cfg, max_steps: int):
    lr_cfg = OmegaConf.to_container(cfg.trainer.learning_rate, resolve=True)
    opt_cfg = cfg.trainer.optimizer
    base_lr = float(lr_cfg.get("base", 5e-6))

    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    buckets: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {}
    for name, param in named_params:
        matched_name = "base"
        matched_lr = base_lr
        for prefix, val in lr_cfg.items():
            if prefix != "base" and (name == prefix or name.startswith(prefix + ".") or prefix in name):
                matched_name = prefix
                matched_lr = float(val)
        wd = 0.0 if "gate_raw" in name else float(opt_cfg.weight_decay)
        key = (matched_name, matched_lr, wd)
        buckets.setdefault(key, []).append(param)

    param_groups = [
        {"name": name, "params": params, "lr": lr, "weight_decay": wd}
        for (name, lr, wd), params in buckets.items()
    ]
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=tuple(opt_cfg.betas),
        eps=float(opt_cfg.eps),
    )

    warmup = int(cfg.trainer.get("num_warmup_steps", 0))
    min_lr_rate = float(cfg.trainer.get("scheduler_specific_kwargs", {}).get("min_lr_rate", 0.0))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, float(step - warmup) / float(max(1, max_steps - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_rate + (1.0 - min_lr_rate) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(str(args.config))

    output_dir = args.output_dir or Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    native_ckpt = args.native_ckpt or Path(cfg.trainer.pretrained_checkpoint)
    prompt_mode = args.prompt_mode or str(cfg.vid_policy.get("prompt_mode", "auto"))
    enable_cache = args.optimize_h3 or bool(cfg.vid_policy.get("enable_static_context_cache", False))
    max_steps = args.max_steps or int(cfg.trainer.max_train_steps)
    save_interval = args.save_interval or int(cfg.trainer.save_interval)
    grad_accum = args.grad_accum or int(cfg.trainer.gradient_accumulation_steps)

    os.environ["VID_POLICY_PROMPT_MODE"] = prompt_mode
    os.environ.setdefault("H3_BLOCK_CAPTURE_INDICES", "12,14,16,19,21,23,25,27,29,32,34,36")
    os.environ.setdefault(
        "H3_UNET_NAME",
        str(cfg.vid_policy.get("h3_unet_name", "minimax_h3_fl2va_int8_convrot.safetensors")),
    )

    ddp_kwargs = DistributedDataParallelKwargs(gradient_as_bucket_view=True)
    accelerator = Accelerator(
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=grad_accum, sync_with_dataloader=False
        ),
        mixed_precision="bf16",
        kwargs_handlers=[ddp_kwargs],
    )

    # Import upstream WALA framework and dataloader
    from wala.dataloader import build_dataloader
    from wala.model.framework.base_framework import build_framework

    if not native_ckpt.is_file():
        raise FileNotFoundError(
            f"Native WALA checkpoint not found: {native_ckpt}. "
            "Pass --native-ckpt or update trainer.pretrained_checkpoint in the YAML config."
        )

    cfg.trainer.pretrained_checkpoint = None
    model = build_framework(cfg)
    native_state = torch.load(str(native_ckpt), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(native_state, strict=False)
    del native_state
    if unexpected:
        raise RuntimeError(f"Unexpected keys while loading native WALA checkpoint: {unexpected[:10]}")
    if any(k.startswith("h3_wala_injector.") for k in missing):
        pass  # Expected before attaching VID-Policy

    h3_client = build_h3_client(str(output_dir / "h3_runtime"), enable_static_cache=enable_cache)
    injector = attach_vid_policy(
        model,
        rank=int(cfg.vid_policy.get("lora_rank", 32)),
        alpha=int(cfg.vid_policy.get("lora_alpha", 32)),
        h3_client=h3_client,
        prompt_mode=prompt_mode,
    )
    injector.set_gradient_checkpointing_mode(args.gc_mode)

    if args.resume_delta is not None:
        delta_pkg = torch.load(str(args.resume_delta), map_location="cpu", weights_only=True)
        model.load_state_dict(delta_pkg["delta"], strict=False)
        del delta_pkg

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    assert trainable_count == 81_395_724, f"Expected 81,395,724 trainable params, got {trainable_count:,}"

    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, max_steps=max_steps)
    dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )
    model.train()

    native_sha = sha256_file(native_ckpt) if accelerator.is_main_process else ""
    metrics_path = output_dir / "metrics.jsonl"
    data_iter = iter(dataloader)
    completed_steps = 0
    clip_norm = float(cfg.trainer.get("gradient_clipping", 1.0))

    if accelerator.is_main_process:
        print(
            f"[VID-Policy] started training: trainable={trainable_count:,} "
            f"prompt_mode={prompt_mode} optimize_h3={enable_cache} max_steps={max_steps}",
            flush=True,
        )

    while completed_steps < max_steps:
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)
            with accelerator.accumulate(model):
                outputs = model(batch)
                loss = outputs["loss"]
                accelerator.backward(loss)
                loss_accum += float(loss.detach().item()) / grad_accum

        if clip_norm > 0:
            grad_norm = float(accelerator.clip_grad_norm_(trainable, clip_norm).item())
        else:
            grad_norm = 0.0
        optimizer.step()
        scheduler.step()

        unwrapped = accelerator.unwrap_model(model)
        unwrapped.h3_wala_injector.project_gates_()
        completed_steps += 1

        if accelerator.is_main_process and (
            completed_steps == 1 or completed_steps % int(cfg.trainer.get("logging_frequency", 10)) == 0
        ):
            gates = {k: round(float(g.item()), 5) for k, g in unwrapped.h3_wala_injector.gate_raw.items()}
            record = {
                "step": completed_steps,
                "loss": loss_accum,
                "grad_norm": grad_norm,
                "lr": scheduler.get_last_lr(),
                "gates": gates,
            }
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            print(
                f"step={completed_steps}/{max_steps} loss={loss_accum:.5f} "
                f"grad={grad_norm:.4f} gate_mean={sum(gates.values())/len(gates):.5f}",
                flush=True,
            )

        if accelerator.is_main_process and (completed_steps % save_interval == 0 or completed_steps == max_steps):
            delta_out = output_dir / "checkpoints" / f"vid_policy_wala_h3_step{completed_steps}.pt"
            info = save_vid_policy_delta(
                unwrapped,
                native_ckpt,
                delta_out,
                global_step=completed_steps,
                source_model_sha256=native_sha,
            )
            delta_out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            print(f"[VID-Policy] saved delta checkpoint: {delta_out} ({info['bytes']:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
