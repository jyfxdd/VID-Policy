"""Unit tests verifying prompt resolution fixes and repository structure."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Test prompt logic directly without requiring PyTorch to be installed locally.
import re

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
        "vid_policy/__init__.py",
        "vid_policy/h3_language_fusion.py",
        "vid_policy/h3_visual_fusion.py",
        "vid_policy/checkpoint_utils.py",
        "vid_policy/wala_patch.py",
        "vid_policy/h3_runtime/h3_features.py",
        "vid_policy/h3_runtime/h3_npu_quant_compat.py",
        "vid_policy/h3_runtime/static_context_cache.py",
        "vid_policy/h3_runtime/comfy_custom_node/dial_h3_feature_capture/__init__.py",
        "scripts/train_wala_h3.py",
        "scripts/infer_demo.py",
        "scripts/eval_robocasa.py",
    ]
    for rel in expected:
        assert (ROOT / rel).is_file(), f"Missing file: {rel}"


def test_resolve_h3_prompt_behavior() -> None:
    # Import only if torch is available; otherwise exec pure function subset.
    try:
        from vid_policy.h3_visual_fusion import resolve_h3_prompt
    except ModuleNotFoundError:
        import ast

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

    # Real natural-language instructions pass through verbatim (no hardcoded "can"!)
    nl = "unlocked_waist: pick the bell pepper from the cutting board and place it in the basket"
    assert resolve_h3_prompt(nl, "auto") == "pick the bell pepper from the cutting board and place it in the basket"
    assert resolve_h3_prompt(nl, "natural") == "pick the bell pepper from the cutting board and place it in the basket"

    # Legacy RoboCasa class IDs map properly in auto and canonical modes
    tid = "PosttrainPnPNovelFromCuttingboardToBasketSplitA"
    assert resolve_h3_prompt(tid, "auto") == "pick the can from the cutting board and place it in the basket"
    assert resolve_h3_prompt(tid, "canonical") == "pick the can from the cutting board and place it in the basket"
    assert resolve_h3_prompt("PnPMilkToMicrowaveClose", "auto") == _CLOSED_TASK_PROMPTS["PnPMilkToMicrowaveClose"]

    # Canonical mode strictly rejects raw natural language
    try:
        resolve_h3_prompt("pick the apple", "canonical")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError in strict canonical mode")


if __name__ == "__main__":
    test_source_files_present()
    test_resolve_h3_prompt_behavior()
    print("ALL TESTS PASSED")
