"""Closed-loop RoboCasa-GR1-Tabletop evaluation harness (24 tasks x 50 episodes).

Matches the full-benchmark protocol reported in the VID-Policy paper:
- 24 RoboCasa-GR1-Tabletop tasks, fixed seeds 0..49 (1,200 episodes per run)
- 256x256 RGB observations, 4-frame history offsets (6, 4, 2, 0)
- 32-step predicted action chunk, executing the first 29 coordinates
- Use ``--prompt-mode canonical`` to reproduce the exact released step25400 (73.33%)
  and step12000 (72.33%) numbers, or ``--prompt-mode auto`` / ``natural`` for
  policies trained with natural-language instructions.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from vid_policy.checkpoint_utils import load_vid_policy_delta

ROBOCASA_GR1_TASKS = [
    "PnPMilkToMicrowaveClose",
    "PnPPotatoToMicrowaveClose",
    "PnPCanToDrawerClose",
    "PnPCupToDrawerClose",
    "PnPBottleToCabinetClose",
    "PnPWineToCabinetClose",
    "PosttrainPnPNovelFromCuttingboardToBasketSplitA",
    "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA",
    "PosttrainPnPNovelFromCuttingboardToPanSplitA",
    "PosttrainPnPNovelFromCuttingboardToPotSplitA",
    "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA",
    "PosttrainPnPNovelFromPlacematToBasketSplitA",
    "PosttrainPnPNovelFromPlacematToBowlSplitA",
    "PosttrainPnPNovelFromPlacematToPlateSplitA",
    "PosttrainPnPNovelFromPlacematToTieredshelfSplitA",
    "PosttrainPnPNovelFromPlateToBowlSplitA",
    "PosttrainPnPNovelFromPlateToCardboardboxSplitA",
    "PosttrainPnPNovelFromPlateToPanSplitA",
    "PosttrainPnPNovelFromPlateToPlateSplitA",
    "PosttrainPnPNovelFromTrayToCardboardboxSplitA",
    "PosttrainPnPNovelFromTrayToPlateSplitA",
    "PosttrainPnPNovelFromTrayToPotSplitA",
    "PosttrainPnPNovelFromTrayToTieredbasketSplitA",
    "PosttrainPnPNovelFromTrayToTieredshelfSplitA",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VID-Policy on RoboCasa-GR1-Tabletop")
    parser.add_argument("--native-ckpt", type=Path, required=True)
    parser.add_argument("--delta-ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/wala_h3_r32_train.yaml"))
    parser.add_argument("--base-vlm", type=str, default=None)
    parser.add_argument("--stats-json", type=Path, required=True, help="WALA dataset_statistics.json")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/eval_robocasa"))
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--prompt-mode", choices=("auto", "natural", "canonical"), default="canonical")
    parser.add_argument("--optimize-h3", action="store_true")
    parser.add_argument("--video-off", action="store_true")
    parser.add_argument("--replan-steps", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-verify-hash", action="store_true")
    return parser.parse_args()


def _unnormalize_action(norm_act: np.ndarray, action_stats: dict) -> np.ndarray:
    q01 = np.asarray(action_stats["q01"], dtype=np.float32)
    q99 = np.asarray(action_stats["q99"], dtype=np.float32)
    return 0.5 * (norm_act + 1.0) * (q99 - q01) + q01


def _normalize_state(raw_state: np.ndarray, state_stats: dict) -> np.ndarray:
    q01 = np.asarray(state_stats["q01"], dtype=np.float32)
    q99 = np.asarray(state_stats["q99"], dtype=np.float32)
    denom = np.where((q99 - q01) > 1e-6, q99 - q01, 1.0)
    return np.clip(2.0 * (raw_state - q01) / denom - 1.0, -1.0, 1.0)


def main() -> None:
    args = parse_args()
    import gymnasium as gym  # requires robocasa installed

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_all = json.loads(args.stats_json.read_text(encoding="utf-8"))
    stats = next(iter(stats_all.values()))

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

    results = []
    total_wins = 0
    for task_idx, task_name in enumerate(ROBOCASA_GR1_TASKS):
        env_id = f"robocasa_gr1/{task_name}"
        env = gym.make(env_id, render_mode="rgb_array")
        task_wins = 0
        try:
            for seed in range(args.episodes_per_task):
                obs, info = env.reset(seed=seed)
                # Keep 7 recent frames to slice offsets (6, 4, 2, 0)
                first_rgb = Image.fromarray(np.asarray(obs["video.ego_view"], dtype=np.uint8)).resize((256, 256))
                buf = deque([first_rgb] * 7, maxlen=7)
                done = False
                success = False
                steps = 0
                t0 = time.perf_counter()
                lang = info.get("lang", task_name) if args.prompt_mode == "natural" else task_name

                while not done and steps < args.max_steps:
                    hist = [buf[0], buf[2], buf[4], buf[6]]
                    raw_state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
                    norm_state = _normalize_state(raw_state, stats["state"])
                    ex = {"image": [[hist, []]], "lang": lang, "state": norm_state[None, :]}
                    with torch.inference_mode():
                        out = model.predict_action([ex])
                    chunk = np.asarray(out["normalized_actions"])[0]
                    actions = _unnormalize_action(chunk, stats["action"])[:, :29]
                    for act in actions[: args.replan_steps]:
                        obs, _, terminated, truncated, info = env.step(act)
                        rgb = Image.fromarray(np.asarray(obs["video.ego_view"], dtype=np.uint8)).resize((256, 256))
                        buf.append(rgb)
                        steps += 1
                        success = bool(info.get("success", False)) or success
                        done = bool(terminated or truncated or success)
                        if done or steps >= args.max_steps:
                            break

                wall = time.perf_counter() - t0
                task_wins += int(success)
                results.append(
                    {"task_index": task_idx, "task": task_name, "seed": seed, "success": success, "steps": steps, "wall_s": wall}
                )
        finally:
            env.close()
        total_wins += task_wins
        print(f"[{task_idx:02d}] {task_name}: {task_wins}/{args.episodes_per_task}", flush=True)

    total_eps = len(ROBOCASA_GR1_TASKS) * args.episodes_per_task
    summary = {
        "step": meta["global_step"],
        "prompt_mode": args.prompt_mode,
        "video_enabled": not args.video_off,
        "optimize_h3": args.optimize_h3,
        "completed": total_eps,
        "successes": total_wins,
        "success_rate": total_wins / max(1, total_eps),
        "episodes": results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {total_wins}/{total_eps} = {100.0 * summary['success_rate']:.2f}%")


if __name__ == "__main__":
    main()
