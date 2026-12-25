"""Unit tests for prompt routing, repository structure, results manifest, and core modules."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_CLOSED_TASK_PROMPTS = {
    "PnPMilkToMicrowaveClose": "pick up the milk, place it into the microwave and close the microwave",
    "PnPPotatoToMicrowaveClose": "pick up the potato, place it into the microwave and close the microwave",
    "PnPCanToDrawerClose": "pick up the can, place it into the drawer and close the drawer",
    "PnPCupToDrawerClose": "pick up the cup, place it into the drawer and close the drawer",
    "PnPBottleToCabinetClose": "pick up the bottled water, place it into the cabinet and close the cabinet",
    "PnPWineToCabinetClose": "pick up the wine, place it into the cabinet and close the cabinet",
}


def test_source_files_present() -> None:
    expected = [
        "README.md",
        "LICENSE",
        "configs/wala_h3_r32_train.yaml",
        "configs/dial_h3_train.yaml",
        "configs/qwen_router.yaml",
        "results/robocasa_gr1_24x50_results.json",
        "results/robocasa_gr1_24x50_results.csv",
        "vid_policy/__init__.py",
        "vid_policy/h3_language_fusion.py",
        "vid_policy/h3_visual_fusion.py",
        "vid_policy/mechanism_probe.py",
        "vid_policy/checkpoint_utils.py",
        "vid_policy/wala_patch.py",
        "vid_policy/dial/__init__.py",
        "vid_policy/dial/projector.py",
        "vid_policy/dial/inject.py",
        "vid_policy/dial/vla_lora.py",
        "vid_policy/router/__init__.py",
        "vid_policy/router/qwen_router.py",
        "vid_policy/router/routing_strategies.py",
        "vid_policy/h3_runtime/h3_features.py",
        "vid_policy/h3_runtime/h3_npu_quant_compat.py",
        "vid_policy/h3_runtime/static_context_cache.py",
        "vid_policy/h3_runtime/comfy_custom_node/dial_h3_feature_capture/__init__.py",
        "scripts/train_wala_h3.py",
        "scripts/train_qwen_router.py",
        "scripts/infer_demo.py",
        "scripts/eval_robocasa.py",
    ]
    for rel in expected:
        assert (ROOT / rel).is_file(), f"Missing file: {rel}"


def test_resolve_h3_prompt_behavior() -> None:
    try:
        from vid_policy.h3_visual_fusion import resolve_h3_prompt
    except ModuleNotFoundError:
        src = (ROOT / "vid_policy" / "h3_visual_fusion.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        keep_names = {
            "_CLOSED_TASK_PROMPTS",
            "_NOVEL_PNP_WORDS",
            "_UNLOCKED_PREFIX",
            "_is_robocasa_task_id",
            "canonical_h3_prompt",
            "resolve_h3_prompt",
        }
        ns = {"os": __import__("os"), "re": re}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in keep_names:
                exec(compile(ast.Module([node], []), "h3_visual_fusion.py", "exec"), ns)
            elif isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id in keep_names for t in node.targets):
                    exec(compile(ast.Module([node], []), "h3_visual_fusion.py", "exec"), ns)
        resolve_h3_prompt = ns["resolve_h3_prompt"]

    nl = "unlocked_waist: pick the bell pepper from the cutting board and place it in the basket"
    assert resolve_h3_prompt(nl, "auto") == "pick the bell pepper from the cutting board and place it in the basket"
    assert resolve_h3_prompt(nl, "natural") == "pick the bell pepper from the cutting board and place it in the basket"

    tid = "PosttrainPnPNovelFromCuttingboardToBasketSplitA"
    assert resolve_h3_prompt(tid, "auto") == "pick the can from the cutting board and place it in the basket"
    assert resolve_h3_prompt(tid, "canonical") == "pick the can from the cutting board and place it in the basket"
    assert resolve_h3_prompt("PnPMilkToMicrowaveClose", "auto") == _CLOSED_TASK_PROMPTS["PnPMilkToMicrowaveClose"]

    try:
        resolve_h3_prompt("pick the apple", "canonical")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError in strict canonical mode")


def test_robocasa_results_manifest() -> None:
    json_path = ROOT / "results" / "robocasa_gr1_24x50_results.json"
    csv_path = ROOT / "results" / "robocasa_gr1_24x50_results.csv"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["num_tasks"] == 24
    assert data["episodes_per_task"] == 50
    assert data["total_episodes"] == 1200
    assert data["seed_protocol"]["seeds_per_task"] == list(range(50))

    per_task = data["per_task"]
    assert len(per_task) == 24
    sum_native = sum(r["native_wala_successes"] for r in per_task)
    sum_20 = sum(r["vid_policy_20pct_successes"] for r in per_task)
    sum_50 = sum(r["vid_policy_50pct_successes"] for r in per_task)
    assert sum_native == 846
    assert sum_20 == 868
    assert sum_50 == 880
    assert sum(r["episodes"] for r in per_task) == 1200
    assert sum(1 for r in per_task if r["vid_policy_50pct_successes"] > r["native_wala_successes"]) == 16
    assert sum(1 for r in per_task if r["vid_policy_50pct_successes"] < r["native_wala_successes"]) == 6
    assert sum(1 for r in per_task if r["vid_policy_50pct_successes"] == r["native_wala_successes"]) == 2

    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 25  # 24 tasks + TOTAL row
    assert rows[-1]["task_id"] == "TOTAL"
    assert int(rows[-1]["native_wala_successes"]) == 846
    assert int(rows[-1]["vid_policy_20pct_successes"]) == 868
    assert int(rows[-1]["vid_policy_50pct_successes"]) == 880
    for i, row in enumerate(rows[:24]):
        assert int(row["task_id"]) == per_task[i]["task_id"]
        assert row["task_name"] == per_task[i]["task_name"]
        assert int(row["native_wala_successes"]) == per_task[i]["native_wala_successes"]
        assert int(row["vid_policy_20pct_successes"]) == per_task[i]["vid_policy_20pct_successes"]
        assert int(row["vid_policy_50pct_successes"]) == per_task[i]["vid_policy_50pct_successes"]


def test_mechanism_probe_modes() -> None:
    expected = (
        "on",
        "off",
        "gate_zero",
        "v_zero",
        "k_only_shuffle",
        "kv_joint_shuffle",
        "equal_rms_noise",
        "gate_half",
        "gate_double",
        "repeat_current",
        "wrong_prompt",
        "mismatch",
    )
    try:
        from vid_policy.mechanism_probe import MODES

        assert MODES == expected
    except ModuleNotFoundError:
        src = (ROOT / "vid_policy" / "mechanism_probe.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "MODES" for t in node.targets
            ):
                ns: dict = {}
                exec(compile(ast.Module([node], []), "mechanism_probe.py", "exec"), ns)
                assert ns["MODES"] == expected
                return
        raise AssertionError("MODES constant not found in mechanism_probe.py")


def test_router_strategies_cpu() -> None:
    try:
        from vid_policy.router.routing_strategies import (
            DynamicRouterScheduler,
            compute_h3_preference_score,
            normalize_router_state,
        )
    except ModuleNotFoundError:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "routing_strategies", ROOT / "vid_policy" / "router" / "routing_strategies.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["routing_strategies"] = mod
        spec.loader.exec_module(mod)
        DynamicRouterScheduler = mod.DynamicRouterScheduler
        compute_h3_preference_score = mod.compute_h3_preference_score
        normalize_router_state = mod.normalize_router_state

    try:
        import numpy as np
    except ModuleNotFoundError:
        np = None

    if np is not None:
        stats = {"min": np.zeros(47), "max": np.ones(47) * 2.0}
        norm = normalize_router_state(np.ones(47), stats)
        assert norm.shape == (1, 47) and np.allclose(norm, 0.0)

    assert abs(compute_h3_preference_score(0.0, 0.0) - 0.5) < 1e-6
    assert compute_h3_preference_score(0.0, 2.0) > 0.88

    # K1 queries every chunk
    calls = 0
    def q_alt():
        nonlocal calls
        calls += 1
        return (0.0, 1.0) if calls % 2 == 1 else (1.0, 0.0)

    s_k1 = DynamicRouterScheduler("k1")
    assert [s_k1.step(q_alt).choose_h3 for _ in range(3)] == [True, False, True]
    assert calls == 3

    # K3 queries on chunks 0 and 3, holds decision in between
    calls = 0
    s_k3 = DynamicRouterScheduler("k3")
    d = [s_k3.step(q_alt) for _ in range(4)]
    assert [x.queried_router for x in d] == [True, False, False, True]
    assert [x.choose_h3 for x in d] == [True, True, True, False]
    assert calls == 2

    # Score-Budget uses probability threshold
    s_budget = DynamicRouterScheduler("score_budget", threshold=0.8)
    assert s_budget.step(lambda: (0.0, 1.0)).choose_h3 is False  # sigmoid(1) ~ 0.731 < 0.8
    assert s_budget.step(lambda: (0.0, 2.0)).choose_h3 is True   # sigmoid(2) ~ 0.881 > 0.8


def test_dial_projector_cpu() -> None:
    try:
        import torch
        from vid_policy.dial import create_dial_h3_history4_projector
    except ModuleNotFoundError:
        return

    proj = create_dial_h3_history4_projector(block_index=36, enabled_layers=tuple(range(12, 24)))
    feats = {"blocks.36": torch.randn(1, 64, 5376)}
    kv_prefix, gates, _active = proj(feats, batch_size=1)
    assert sorted(kv_prefix.keys()) == list(range(12, 24))
    assert kv_prefix[12]["key_states"].shape == (1, 64, 2, 128)
    assert kv_prefix[12]["value_states"].shape == (1, 64, 2, 128)
    assert gates[12].shape == (1, 1)


if __name__ == "__main__":
    test_source_files_present()
    test_resolve_h3_prompt_behavior()
    test_robocasa_results_manifest()
    test_mechanism_probe_modes()
    test_router_strategies_cpu()
    test_dial_projector_cpu()
    print("ALL TESTS PASSED")
