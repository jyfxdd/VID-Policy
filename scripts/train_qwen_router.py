#!/usr/bin/env python3
"""Train the Qwen3.5-0.8B rank-8 LoRA dynamic router (Appendix F).

Supports single-device and distributed training on CUDA GPUs, Ascend NPUs, or CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from vid_policy.router.qwen_router import (
    RouterDataset,
    adapter_state,
    binary_logits,
    load_router_model,
    restore_adapter,
)


def _select_device(local_rank: int) -> tuple[torch.device, str | None]:
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}"), "nccl"
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}"), "hccl"
    return torch.device("cpu"), "gloo"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.manual_seed_all(seed)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    processor,
    answer_ids: torch.Tensor,
    dataset: RouterDataset,
    device: torch.device,
    micro_batch: int,
    class_weights: np.ndarray,
) -> dict:
    model.eval()
    indices = dataset.val_indices
    chunks = []
    for start in range(0, len(indices), micro_batch):
        batch = dataset.batch(indices[start : start + micro_batch], processor, device)
        chunks.append(binary_logits(model, batch, answer_ids).cpu().numpy())
    values = np.concatenate(chunks, axis=0)
    margin = values[:, 1] - values[:, 0] - math.log(class_weights[1] / class_weights[0])
    scores = 1.0 / (1.0 + np.exp(-np.clip(margin, -80.0, 80.0)))
    targets = dataset.labels[indices]
    choose_argmax = values[:, 1] > values[:, 0]
    choose_budget = scores > 0.5
    return {
        "count": int(len(targets)),
        "argmax_accuracy": float((choose_argmax == targets).mean()),
        "argmax_h3_fraction": float(choose_argmax.mean()),
        "score_0.5_accuracy": float((choose_budget == targets).mean()),
        "score_0.5_h3_fraction": float(choose_budget.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3.5-0.8B dynamic router with rank-8 LoRA.")
    parser.add_argument("--model", type=Path, required=True, help="Path to Qwen3.5-0.8B weights.")
    parser.add_argument("--data", type=Path, required=True, help="Path to episode-grouped router dataset.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for checkpoints & metrics.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--global-batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device, backend = _select_device(local_rank)
    if world > 1:
        dist.init_process_group(backend)

    args.output.mkdir(parents=True, exist_ok=True)
    _seed_all(args.seed)

    dataset = RouterDataset(args.data)
    model, processor, answer_ids, _ = load_router_model(args.model, device=device, rank=args.lora_rank)
    if args.resume is not None:
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        restore_adapter(model, ckpt["adapter"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    wrapped = DistributedDataParallel(model, device_ids=[local_rank]) if world > 1 else model

    train_idx = dataset.train_indices
    counts = np.bincount(dataset.labels[train_idx], minlength=2)
    class_weights = len(train_idx) / (2.0 * np.maximum(counts.astype(np.float64), 1.0))
    weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    if args.global_batch % (world * args.micro_batch) != 0:
        raise ValueError("global_batch must be divisible by world_size * micro_batch")

    total_updates = math.ceil(len(train_idx) / args.global_batch) * args.epochs
    warmup = max(1, math.ceil(0.05 * total_updates))
    update = 0
    started = time.time()

    for epoch in range(args.epochs):
        order = np.random.default_rng(args.seed + epoch).permutation(train_idx)
        for offset in range(0, len(order), args.global_batch):
            real = order[offset : offset + args.global_batch]
            n = len(real)
            padded = np.resize(real, args.global_batch)
            mask = np.arange(args.global_batch) < n
            denom = float(class_weights[dataset.labels[real]].sum())
            positions = np.arange(rank * args.micro_batch, args.global_batch, world * args.micro_batch)

            factor = (
                (update + 1) / warmup
                if update < warmup
                else 0.5 * (1.0 + math.cos(math.pi * (update + 1 - warmup) / max(1, total_updates - warmup)))
            )
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor

            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for start in positions:
                sel = np.arange(start, start + args.micro_batch)
                idx = padded[sel]
                batch = dataset.batch(idx, processor, device)
                labels = torch.tensor(dataset.labels[idx], device=device)
                active = torch.tensor(mask[sel], dtype=torch.float32, device=device)
                logits = binary_logits(wrapped, batch, answer_ids)
                per_sample = torch.nn.functional.cross_entropy(logits, labels, weight=weights_t, reduction="none")
                loss = (per_sample * active).sum() * world / denom
                loss.backward()
                loss_sum += (per_sample.detach() * active).sum()

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            update += 1

            if world > 1:
                dist.all_reduce(loss_sum)
            if rank == 0 and (update % 25 == 0 or update == total_updates):
                print(
                    f"[epoch {epoch + 1}/{args.epochs}] step={update}/{total_updates} "
                    f"loss={float(loss_sum) / denom:.4f} lr={args.lr * factor:.2e} "
                    f"elapsed={time.time() - started:.1f}s"
                )

    if rank == 0:
        ckpt_path = args.output / f"qwen_router_step{update:04d}.pt"
        torch.save({"adapter": adapter_state(model), "update": update, "lora_rank": args.lora_rank}, ckpt_path)
        metrics = evaluate(model, processor, answer_ids, dataset, device, args.micro_batch, class_weights)
        (args.output / "val_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Saved router adapter to {ckpt_path}")
        print(json.dumps(metrics, indent=2))

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
