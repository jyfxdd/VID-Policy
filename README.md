# VID-Policy: Scaling Vision-Language-Action Models with Video Generative Priors

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue.svg)](https://iclr.cc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation and released **WALA + MiniMax-H3** checkpoints for **VID-Policy** (*Scaling Vision-Language-Action Models with Video Generative Priors*, ICLR 2027).

**Authors:** Zhiyu Zhu\*†, Xu Dong Zhang\*  
**Affiliation:** City University of Hong Kong (Dongguan)  
*\* Equal contribution. † Corresponding author.*

<p align="center">
  <img src="assets/figure1_overview.png" width="96%" alt="VID-Policy Overview"/>
</p>

<p align="center">
  <img src="assets/figure2_method.png" width="96%" alt="VID-Policy Method"/>
</p>

---

## Highlights

- **Zero future-frame sampling:** Extracts clean-latent hidden states from 4 observed history frames `(t-6, t-4, t-2, t)` using a frozen MiniMax-H3 DiT (single partial forward, 0 denoising steps).
- **Gated additive attention:** Projects H3 blocks `(12, 14, 16, 19, 21, 23, 25, 27, 29, 32, 34, 36)` into keys/values for Qwen3-VL language layers `(12, 14, ..., 34)` with separately normalized attention and zero-initialized FP32 scalar gates in `[0, 1]`.
- **Compact delta weights (`155.6 MB`):** Only **81,395,724** trainable parameters (`66.06M` rank-32 VLM-LoRA + `15.34M` bottleneck projector + `12` scalar gates), distributed cleanly on top of the frozen upstream WALA checkpoint.
- **Exact `3.80×` H3 speedup:** Includes static-context caches (`adaln_proj`, `token_refiner`, RoPE table) that produce bitwise-identical actions (Appendix F.1).
- **Fixed natural-language prompt routing:** Fixes the legacy RoboCasa hardcoded `"can"` mapping by passing arbitrary natural-language instructions directly to MiniMax-H3 by default (`--prompt-mode auto` / `natural`), while preserving `--prompt-mode canonical` for exact reproduction of the released checkpoints.

---

## RoboCasa-GR1-Tabletop Results (24 Tasks × 50 Episodes)

| Policy Configuration | Trainable Params | H3 Prompt Mode | Success Rate (SR) |
| :--- | :---: | :---: | :---: |
| Native WALA (our re-implementation) | 0 | — | 70.50% (846 / 1,200) |
| + rank-32 LoRA only | 66.06M | — | 70.75% (849 / 1,200) |
| **VID-Policy (20% data, `step12000`)**, video OFF | 81.40M | `canonical` | 69.00% (828 / 1,200) |
| **VID-Policy (20% data, `step12000`)**, video ON | 81.40M | `canonical` | **72.33%** (868 / 1,200) |
| **VID-Policy (50% data, `step25400`)**, video ON | 81.40M | `canonical` | **73.33%** (880 / 1,200) |

In matched closed-loop timing (10 fixed task–seed episodes, Ascend 910B3), **Optimized VID-Policy** reduces mean H3 core latency from `1.171 s` to **`0.308 s` (`3.80×`)** and mean episode wall-clock time from `69.33 s` to **`55.55 s` (`−19.9%` vs. Native WALA)** with `10/10` success.

---

## Released Checkpoints

Both checkpoints are **complete delta packages** (`541` tensors = `81,395,724` trainable params: `504` LoRA + `25` projector + `12` gates, `163,131,962` bytes each) available in [GitHub Releases `v1.0.0`](https://github.com/jyfxdd/VID-Policy/releases/tag/v1.0.0):

| File | Step | Data | RoboCasa 24×50 SR | SHA-256 |
| :--- | :---: | :---: | :---: | :--- |
| `vid_policy_wala_h3_step25400.pt` | `25400` | 50% | **73.33%** | `819bcbca90a5cef991c20d8f7f2f3ca3d863366b05be4e6e0f9ff5dca128f88e` |
| `vid_policy_wala_h3_step12000.pt` | `12000` | 20% | **72.33%** | `d859aa3d92651a2b1cb5af673227d7d044131cb75ea3ec526980ee9cbe3634ad` |

> Each delta overlays on top of the frozen upstream **Native WALA GR1** checkpoint (`native_sha256: 3160da6fb886d4bea25595196927a554df3f0d40af84782694e18d0eea91f07d`). Verify downloads against `SHA256SUMS.txt`.

---

## Installation

```bash
git clone https://github.com/jyfxdd/VID-Policy.git
cd VID-Policy
pip install -e .
pip install -r requirements.txt
```

You also need:
1. **Upstream WALA** (`wala` package installed on `PYTHONPATH`) and the released **Native WALA GR1** checkpoint + `dataset_statistics.json`.
2. **Qwen3-VL-4B-Instruct** weights.
3. **MiniMax-H3** (`minimax_h3_fl2va_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, `minimax_h3_video_vae_fp16.safetensors`) and a local **ComfyUI** checkout.
   - Set environment variables:
     ```bash
     export COMFYUI_ROOT=/path/to/ComfyUI
     export H3_MODEL_ROOT=/path/to/MiniMax-H3
     ```
   - The bundled custom node at `vid_policy/h3_runtime/comfy_custom_node/dial_h3_feature_capture/` is loaded automatically if not already placed inside `$COMFYUI_ROOT/custom_nodes/`.

*(On Ascend 910B NPUs, `vid_policy/h3_runtime/h3_npu_quant_compat.py` is enabled automatically for INT8/FP8 weights. On CUDA GPUs, standard PyTorch/ComfyUI kernels are used.)*

---

## Prompt Handling Fix (`--prompt-mode`)

The original RoboCasa LeRobot datasets store **task class IDs** (e.g., `PosttrainPnPNovelFromCuttingboardToBasketSplitA`) in `example["lang"]`. To reuse cached H3 text conditionings across the 18 novel pick-and-place tasks, the historical training script mapped all of them with `"can"` as the object noun.

In this open-source release, `vid_policy.resolve_h3_prompt()` supports three explicit modes:

| Mode | Behavior | When to use |
| :--- | :--- | :--- |
| **`auto`** *(default)* | Passes any natural-language instruction straight through to MiniMax-H3 (stripping optional `"unlocked_waist: "`). Maps legacy RoboCasa class IDs via `canonical_h3_prompt()`. | Recommended default for both new tasks and legacy IDs |
| **`natural`** | Always passes cleaned natural-language instructions verbatim to MiniMax-H3. | Training or inference on new datasets with real object names |
| **`canonical`** | Strictly enforces the legacy 24-task RoboCasa mapping. | Exact reproduction of released `step12000` / `step25400` checkpoints |

---

## Usage

### 1. Single-Chunk Inference Demo

```bash
python scripts/infer_demo.py \
  --native-ckpt /path/to/native_wala_gr1.pt \
  --delta-ckpt /path/to/vid_policy_wala_h3_step25400.pt \
  --config configs/wala_h3_r32_train.yaml \
  --base-vlm /path/to/Qwen3-VL-4B-Instruct \
  --frames f0.png f1.png f2.png f3.png \
  --instruction "pick up the milk, place it into the microwave and close the microwave" \
  --optimize-h3
```

Add `--video-off` to run the same adapted policy with the H3 video branch disabled.

### 2. Training (Multi-GPU / Multi-NPU via Accelerate)

Edit placeholder paths in `configs/wala_h3_r32_train.yaml`, then launch:

```bash
accelerate launch --num_processes 8 scripts/train_wala_h3.py \
  --config configs/wala_h3_r32_train.yaml \
  --native-ckpt /path/to/native_wala_gr1.pt \
  --prompt-mode natural \
  --optimize-h3 \
  --max-steps 25400
```

Compact `155.6 MB` delta checkpoints are saved automatically under `output_dir/checkpoints/`.

### 3. RoboCasa-GR1-Tabletop Evaluation (24 × 50)

```bash
python scripts/eval_robocasa.py \
  --native-ckpt /path/to/native_wala_gr1.pt \
  --delta-ckpt /path/to/vid_policy_wala_h3_step25400.pt \
  --config configs/wala_h3_r32_train.yaml \
  --base-vlm /path/to/Qwen3-VL-4B-Instruct \
  --stats-json /path/to/dataset_statistics.json \
  --prompt-mode canonical \
  --optimize-h3
```

---

## Repository Structure

```text
VID-Policy/
├── assets/                       # Paper overview and method diagrams
├── configs/
│   └── wala_h3_r32_train.yaml    # Clean WALA+H3 rank-32 training config
├── vid_policy/
│   ├── h3_language_fusion.py     # 12-layer gated additive attention + 36-layer rank-32 LoRA (81.40M)
│   ├── h3_visual_fusion.py       # Visual-attention variant + fixed resolve_h3_prompt()
│   ├── checkpoint_utils.py       # Delta checkpoint save/load + SHA-256 verification
│   ├── wala_patch.py             # Non-invasive hook attaching VID-Policy to upstream WALA
│   └── h3_runtime/               # In-process MiniMax-H3 extractor, NPU compat, 3.80x static cache & ComfyUI node
├── scripts/
│   ├── train_wala_h3.py          # Clean Accelerate DDP training script
│   ├── infer_demo.py             # Minimal single-chunk inference demo
│   └── eval_robocasa.py          # RoboCasa-GR1-Tabletop 24x50 evaluation script
└── tests/
    └── test_prompt_and_structure.py
```

---

## Citation

```bibtex
@inproceedings{zhu2027vidpolicy,
  title     = {Scaling Vision-Language-Action Models with Video Generative Priors},
  author    = {Zhu, Zhiyu and Zhang, Xu Dong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
