<div align="center">

# Scaling Vision-Language-Action Models with Video Generative Priors

**Zhiyu Zhu**<sup>\*†</sup> &nbsp;&nbsp; **Xu Dong Zhang**<sup>\*</sup>

City University of Hong Kong (Dongguan)  
<sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-2563eb?style=flat-square)](https://iclr.cc/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-v1.0.0-059669?style=flat-square)](https://github.com/jyfxdd/VID-Policy/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

<br>

<img src="assets/figure1_overview.png" width="95%" alt="VID-Policy Overview"/>

*VID-Policy transfers history-conditioned representations from a frozen video generative model into a pretrained VLA via gated additive attention—without sampling future frames or replacing the action generator.*

</div>

---

## News

- **[2026.12]** *VID-Policy* has been accepted to **ICLR 2027**! We release the WALA + MiniMax-H3 training/evaluation code and pretrained checkpoints (`v1.0.0`).

---

## Method

<div align="center">
  <img src="assets/figure2_method.png" width="95%" alt="VID-Policy Architecture"/>
</div>

- **Single-pass video prior extraction:** Four observed history frames at offsets `(t-6, t-4, t-2, t)` are encoded by the frozen MiniMax-H3 VAE and passed through a single clean-latent DiT forward (`τ_diff = 1000.0`, zero denoising iterations), harvesting 12 intermediate blocks `(12, 14, 16, 19, 21, 23, 25, 27, 29, 32, 34, 36)`.
- **Gated additive attention:** A lightweight bottleneck (`5376 → 512`) and per-layer K/V heads (`512 → 1024`) inject video-derived keys and values into Qwen3-VL language layers `(12, 14, ..., 34)`. Separate softmax normalization preserves native attention mass, and zero-initialized FP32 scalar gates (`[0, 1]`) preserve the pretrained policy at step 0.
- **Parameter-efficient adaptation:** Only **81.40M** parameters are updated (`66.06M` rank-32 VLM-LoRA + `15.34M` projector & gates), keeping both the video generator and base VLA weights frozen.

---

## Main Results

Full **RoboCasa-GR1-Tabletop** evaluation across all 24 tasks × 50 fixed-seed episodes (`1,200` episodes per method):

| Method | Trainable Params | RoboCasa-GR1 SR (%) |
| :--- | :---: | :---: |
| Native WALA (re-implementation) | 0 | 70.50 (846 / 1,200) |
| + rank-32 VLM-LoRA only | 66.06M | 70.75 (849 / 1,200) |
| **VID-Policy (20% data)**, video OFF | 81.40M | 69.00 (828 / 1,200) |
| **VID-Policy (20% data)**, video ON | 81.40M | **72.33** (868 / 1,200) |
| **VID-Policy (50% data)**, video ON | 81.40M | **73.33** (880 / 1,200) |

> **Inference efficiency (Appendix F.1):** Combining 4-frame batching, vectorized indexing, and static-context caching (`--optimize-h3`) reduces MiniMax-H3 core latency from `1.171 s` to **`0.308 s` (`3.80×`)** and cuts mean closed-loop episode wall time by **`19.9%`** vs. Native WALA (`55.55 s` vs. `69.33 s`, `10/10` success on matched episodes).

---

## Model Zoo

We release compact **155.6 MB delta checkpoints** (`541` tensors = `81,395,724` trainable parameters) that overlay directly onto the frozen upstream **Native WALA GR1** checkpoint:

| Checkpoint | Data | RoboCasa 24×50 SR | Size | Download |
| :--- | :---: | :---: | :---: | :---: |
| `vid_policy_wala_h3_step25400.pt` | 50% | **73.33%** | 155.6 MB | [Release v1.0.0](https://github.com/jyfxdd/VID-Policy/releases/download/v1.0.0/vid_policy_wala_h3_step25400.pt) |
| `vid_policy_wala_h3_step12000.pt` | 20% | **72.33%** | 155.6 MB | [Release v1.0.0](https://github.com/jyfxdd/VID-Policy/releases/download/v1.0.0/vid_policy_wala_h3_step12000.pt) |

<details>
<summary>Checksums &amp; base checkpoint identity (click to expand)</summary>

- Base Native WALA GR1 checkpoint SHA-256: `3160da6fb886d4bea25595196927a554df3f0d40af84782694e18d0eea91f07d`
- `vid_policy_wala_h3_step25400.pt`: `819bcbca90a5cef991c20d8f7f2f3ca3d863366b05be4e6e0f9ff5dca128f88e`
- `vid_policy_wala_h3_step12000.pt`: `d859aa3d92651a2b1cb5af673227d7d044131cb75ea3ec526980ee9cbe3634ad`
- Full manifest: [`SHA256SUMS.txt`](https://github.com/jyfxdd/VID-Policy/releases/download/v1.0.0/SHA256SUMS.txt)

</details>

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/jyfxdd/VID-Policy.git
cd VID-Policy
pip install -e .
pip install -r requirements.txt
```

**External prerequisites:**
1. Upstream **WALA** (`wala` importable on `PYTHONPATH`) with its released **Native WALA GR1** checkpoint and `dataset_statistics.json`.
2. **Qwen3-VL-4B-Instruct** weights.
3. **MiniMax-H3** weights (`minimax_h3_fl2va_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, `minimax_h3_video_vae_fp16.safetensors`) and a local **ComfyUI** installation:
   ```bash
   export COMFYUI_ROOT=/path/to/ComfyUI
   export H3_MODEL_ROOT=/path/to/MiniMax-H3
   ```
   *(The bundled H3 capture node in `vid_policy/h3_runtime/comfy_custom_node/dial_h3_feature_capture/` is loaded automatically.)*

### 2. Inference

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

Pass `--video-off` to evaluate the same adapted checkpoint with the video branch disabled.

### 3. Training

Update the dataset and pretrained model paths in `configs/wala_h3_r32_train.yaml`, then launch with Accelerate (supports both CUDA GPUs and Ascend NPUs):

```bash
accelerate launch --num_processes 8 scripts/train_wala_h3.py \
  --config configs/wala_h3_r32_train.yaml \
  --native-ckpt /path/to/native_wala_gr1.pt \
  --prompt-mode natural \
  --optimize-h3 \
  --max-steps 25400
```

Compact delta checkpoints are saved periodically under `output_dir/checkpoints/`.

### 4. RoboCasa-GR1 Evaluation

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

> **Prompt mode note:** Use `--prompt-mode canonical` to reproduce the exact RoboCasa-GR1 24×50 benchmark scores of the released `step12000` / `step25400` checkpoints (matching their cached 24-task conditioning prompts). Use the default `auto` or `natural` mode when training or running inference with arbitrary natural-language instructions.

---

## Project Structure

```text
VID-Policy/
├── assets/                   # Overview and method figures
├── configs/                  # Training configuration (WALA + H3, rank-32 LoRA)
├── vid_policy/
│   ├── h3_language_fusion.py # 12-layer gated additive attention + rank-32 VLM-LoRA
│   ├── h3_visual_fusion.py   # Visual-attention variant & prompt routing
│   ├── checkpoint_utils.py   # Delta checkpoint loading, saving & SHA-256 verification
│   ├── wala_patch.py         # Non-invasive hook onto upstream WALA
│   └── h3_runtime/           # In-process H3 extractor, static-context cache & ComfyUI node
├── scripts/
│   ├── train_wala_h3.py      # Multi-GPU / Multi-NPU training script
│   ├── infer_demo.py         # Single-chunk inference demo
│   └── eval_robocasa.py      # RoboCasa-GR1-Tabletop 24×50 evaluation harness
└── tests/                    # Prompt & structure unit tests
```

---

## Acknowledgements

This codebase builds on [WALA](https://github.com/), [MiniMax-H3](https://huggingface.co/), [Qwen3-VL](https://huggingface.co/Qwen), [ComfyUI](https://github.com/comfyanonymous/ComfyUI), and [RoboCasa](https://robocasa.ai/). We thank the authors for open-sourcing their models and benchmarks.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhu2027vidpolicy,
  title     = {Scaling Vision-Language-Action Models with Video Generative Priors},
  author    = {Zhu, Zhiyu and Zhang, Xu Dong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE).
