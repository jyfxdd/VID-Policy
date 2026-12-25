from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
import comfy.model_management
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _resize


ALLOWED_ROOTS = tuple(
    Path(value).resolve()
    for value in (
        os.environ.get("DIAL_H3_FEATURE_ALLOWED_ROOT", ""),
        "./outputs/h3_features",
        "./h3_features",
    )
    if value
)
ALLOWED_ROOT = ALLOWED_ROOTS[0]
HOOK_LAYERS = (16, 33, 49)
BLOCK0_HOOK_LAYERS = (0,)


def _capture_block_indices() -> tuple[int, ...]:
    """Ordered block hooks for one clean-latent partial forward."""
    raw_many = os.environ.get("H3_BLOCK_CAPTURE_INDICES", "").strip()
    if raw_many:
        try:
            values = tuple(int(part.strip()) for part in raw_many.split(",") if part.strip())
        except ValueError as exc:
            raise RuntimeError(f"invalid H3_BLOCK_CAPTURE_INDICES={raw_many!r}") from exc
    else:
        raw_one = os.environ.get("H3_BLOCK_CAPTURE_INDEX", "0").strip()
        values = (int(raw_one) if raw_one else 0,)
    if not values or len(set(values)) != len(values) or tuple(sorted(values)) != values:
        raise RuntimeError(
            "H3_BLOCK_CAPTURE_INDICES must be a non-empty strictly increasing list, "
            f"got {values}"
        )
    if any(value < 0 or value > 49 for value in values):
        raise RuntimeError(f"H3 capture blocks out of range [0, 49]: {values}")
    return values


def _capture_block_index() -> int:
    """Early-exit block depth for the DIAL semantic capture path.

    Controlled by H3_BLOCK_CAPTURE_INDEX (default 0 = original block0
    behaviour, fully backward compatible). Blocks 0..index execute, then
    the patch raises the early-exit exception.
    """
    return _capture_block_indices()[-1]


def _capture_block_key() -> str:
    return f"blocks.{_capture_block_index()}"


def _capture_block_keys() -> tuple[str, ...]:
    return tuple(f"blocks.{value}" for value in _capture_block_indices())


def _capture_mode_and_feature_type() -> tuple[str, str]:
    indices = _capture_block_indices()
    if len(indices) == 1:
        value = indices[0]
        return (
            f"block{value}_partial_forward_no_sampler",
            f"h3_dit_block{value}_hidden_state",
        )
    joined = "_".join(str(value) for value in indices)
    return (
        f"multiblock{joined}_partial_forward_no_sampler",
        "h3_dit_multiblock_hidden_state",
    )


def _h3_reserve_memory_bytes() -> int:
    """GB of HBM to reserve on the NPU for non-H3 consumers (DIAL etc.).

    Controlled by H3_RESERVE_MEMORY_GB (default 0 = Comfy default behaviour).
    Passed as memory_required to load_models_gpu so Comfy keeps weights in
    LOWVRAM partial-load mode instead of staging the full model.
    """
    raw = os.environ.get("H3_RESERVE_MEMORY_GB", "0").strip()
    value = float(raw) if raw else 0.0
    return int(value * (1024 ** 3))


class _H3Block0EarlyExit(RuntimeError):
    def __init__(self, payload):
        super().__init__("H3 block0 feature captured; stopping before sampler/final layers")
        self.payload = payload


def _validated_output_path(value: str) -> Path:
    path = Path(value).resolve()
    if not any(path == root or root in path.parents for root in ALLOWED_ROOTS):
        roots = ", ".join(str(root) for root in ALLOWED_ROOTS)
        raise ValueError(f"feature path must stay below one of: {roots}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _block0_metadata(output_path: Path, hidden_size: int, grid_t: int, grid_h: int, grid_w: int):
    block_indices = _capture_block_indices()
    block_index = block_indices[-1]
    capture_mode, feature_type = _capture_mode_and_feature_type()
    return {
        "backbone": os.environ.get("H3_BACKBONE_LABEL", "MiniMax-H3-FL2VA-pruned-fp8-scaled"),
        "capture_mode": capture_mode,
        "feature_type": feature_type,
        "model_entrypoint": "diffusion_model_direct",
        "forward_passes": 1,
        "random_noise_used": False,
        "sampler_used": False,
        "denoise_updates": 0,
        "apply_model_used": False,
        "calculate_denoised_used": False,
        "sampling_preparation_used": False,
        "representation_timestep": 0.0,
        "latent_source": "h3_visual_vae_clean_encode",
        "conditioning_source": "qwen3vl_text_only_instruction",
        "visual_condition_tokens": 0,
        "executed_blocks": block_index + 1,
        "executed_block_indices": list(block_indices),
        "early_exit_after_block": block_index,
        "early_exit_caught": True,
        "final_layer_executed": False,
        "hook_layers": list(block_indices),
        "hidden_size": int(hidden_size),
        "source_grid_thw": [int(grid_t), int(grid_h), int(grid_w)],
        "selected_grid_thw": [1, 4, 4],
        "feature_path": str(output_path),
    }


def _select_first_frame_grid(hidden, *, grid_t: int, grid_h: int, grid_w: int):
    video_tokens = int(grid_t) * int(grid_h) * int(grid_w)
    if hidden.shape[0] < video_tokens:
        raise RuntimeError(f"H3 packed sequence too short: {hidden.shape[0]} < {video_tokens}")
    video = hidden[-video_tokens:].reshape(grid_t, grid_h, grid_w, hidden.shape[-1])
    t_index = torch.tensor([0], device=video.device)
    rows = torch.linspace(0, grid_h - 1, 4, device=video.device).round().long()
    cols = torch.linspace(0, grid_w - 1, 4, device=video.device).round().long()
    coords = torch.cartesian_prod(t_index, rows, cols)
    return video[coords[:, 0], coords[:, 1], coords[:, 2], :]


def _write_block0_payload(
    output_path: Path,
    selected_by_block: dict[int, torch.Tensor],
    *,
    grid_t: int,
    grid_h: int,
    grid_w: int,
):
    expected_indices = _capture_block_indices()
    if tuple(sorted(selected_by_block)) != expected_indices:
        raise RuntimeError(
            f"H3 multi-block capture incomplete: got={sorted(selected_by_block)} "
            f"expected={list(expected_indices)}"
        )
    first = selected_by_block[expected_indices[0]]
    payload = {
        f"blocks.{block_index}": selected_by_block[block_index]
        .detach()
        .to("cpu", torch.float32)
        .unsqueeze(0)
        for block_index in expected_indices
    }
    payload.update({
        "_grid_thw": torch.tensor([1, 4, 4], dtype=torch.int64),
        "_metadata": _block0_metadata(
            output_path,
            int(first.shape[-1]),
            grid_t,
            grid_h,
            grid_w,
        ),
    })
    tmp = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, output_path)
    return payload


def _latent_pair(samples, *, width: int, height: int, length: int):
    if isinstance(samples, dict):
        samples = samples["samples"]
    if getattr(samples, "is_nested", False):
        return tuple(samples.unbind())
    if not isinstance(samples, torch.Tensor):
        raise TypeError(f"expected H3 latent tensor or NestedTensor, got {type(samples)!r}")
    video = samples
    if video.ndim == 4:
        video = video.unsqueeze(2)
    if video.ndim != 5:
        raise ValueError(f"expected H3 video latent [B,C,T,H,W], got {tuple(video.shape)}")
    _, _, audio_t = __import__("comfy_extras.nodes_minimax_h3", fromlist=["temporal_shape"]).temporal_shape(length)
    audio = torch.zeros(
        [video.shape[0], 32, 2, audio_t],
        dtype=video.dtype,
        device=video.device,
    )
    return video, audio


def _conditioning_context(conditioning):
    if not conditioning:
        raise ValueError("conditioning is empty")
    context = conditioning[0][0]
    if not isinstance(context, torch.Tensor):
        raise TypeError(f"expected conditioning tensor, got {type(context)!r}")
    return context


def _run_block0_direct(model, conditioning, latent, feature_path: str, seed: int, width: int, height: int, length: int):
    output_path = _validated_output_path(feature_path)
    patched = model.clone()
    video, audio = _latent_pair(latent, width=width, height=height, length=length)
    grid_t, grid_h, grid_w = int(video.shape[2]), int(video.shape[3] // 2), int(video.shape[4] // 2)

    captures: dict[int, torch.Tensor] = {}

    def make_patch(block_index: int):
        def patch(args, extra_options):
            result = extra_options["original_block"](args)
            captures[block_index] = _select_first_frame_grid(
                result["img"],
                grid_t=grid_t,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            if block_index == _capture_block_index():
                payload = _write_block0_payload(
                    output_path,
                    captures,
                    grid_t=grid_t,
                    grid_h=grid_h,
                    grid_w=grid_w,
                )
                raise _H3Block0EarlyExit(payload)
            return result

        return patch

    for block_index in _capture_block_indices():
        patched.set_model_patch_replace(
            make_patch(block_index), "dit", "double_block", block_index
        )
    force_full_load = os.environ.get("H3_BLOCK0_FORCE_FULL_LOAD", "").strip() == "1"
    comfy.model_management.load_models_gpu([patched], force_full_load=force_full_load, memory_required=_h3_reserve_memory_bytes())
    device = comfy.model_management.get_torch_device()
    dtype = patched.model.get_dtype_inference()
    context = _conditioning_context(conditioning).to(device=device, dtype=dtype)
    video = video.to(device=device)
    audio = audio.to(device=device)
    timestep = torch.full((1,), 1000.0, device=device, dtype=torch.float32)
    x = (video, audio)
    try:
        patched.model.diffusion_model(
            x,
            timestep,
            context=context,
            transformer_options=patched.model_options.get("transformer_options", {}),
            minimax_payload={"seed": int(seed)},
        )
    except _H3Block0EarlyExit as exc:
        return exc.payload
    raise RuntimeError(
        f"H3 direct extraction did not reach final capture block {_capture_block_index()}"
    )


def _run_block0_batch_direct(model, conditioning, latents, feature_paths, seed: int, width: int, height: int, length: int):
    output_paths = [_validated_output_path(str(path)) for path in feature_paths]
    patched = model.clone()
    force_full_load = os.environ.get("H3_BLOCK0_FORCE_FULL_LOAD", "").strip() == "1"
    current = {}
    captures: dict[int, torch.Tensor] = {}

    def make_patch(block_index: int):
        def patch(args, extra_options):
            result = extra_options["original_block"](args)
            captures[block_index] = _select_first_frame_grid(
                result["img"],
                grid_t=current["grid_t"],
                grid_h=current["grid_h"],
                grid_w=current["grid_w"],
            )
            if block_index == _capture_block_index():
                payload = _write_block0_payload(
                    current["output_path"],
                    captures,
                    grid_t=current["grid_t"],
                    grid_h=current["grid_h"],
                    grid_w=current["grid_w"],
                )
                raise _H3Block0EarlyExit(payload)
            return result

        return patch

    for block_index in _capture_block_indices():
        patched.set_model_patch_replace(
            make_patch(block_index), "dit", "double_block", block_index
        )
    comfy.model_management.load_models_gpu([patched], force_full_load=force_full_load, memory_required=_h3_reserve_memory_bytes())
    device = comfy.model_management.get_torch_device()
    dtype = patched.model.get_dtype_inference()
    context = _conditioning_context(conditioning).to(device=device, dtype=dtype)
    timestep = torch.full((1,), 1000.0, device=device, dtype=torch.float32)
    payloads = []
    for idx, (latent, output_path) in enumerate(zip(latents, output_paths)):
        video, audio = _latent_pair(latent, width=width, height=height, length=length)
        current.clear()
        captures.clear()
        current.update(
            {
                "output_path": output_path,
                "grid_t": int(video.shape[2]),
                "grid_h": int(video.shape[3] // 2),
                "grid_w": int(video.shape[4] // 2),
            }
        )
        x = (video.to(device=device), audio.to(device=device))
        try:
            patched.model.diffusion_model(
                x,
                timestep,
                context=context,
                transformer_options=patched.model_options.get("transformer_options", {}),
                minimax_payload={"seed": int(seed) + idx},
            )
        except _H3Block0EarlyExit as exc:
            payloads.append(exc.payload)
            continue
        raise RuntimeError(
            f"H3 batch extraction did not reach final capture block "
            f"{_capture_block_index()} for {output_path}"
        )
    return payloads


class H3Block0FeatureExtract:
    """Run one clean H3 diffusion-model forward until block0, then stop."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "latent": ("LATENT",),
                "feature_path": ("STRING", {"default": str(ALLOWED_ROOT / "block0_feature.pt")}),
                "seed": ("INT", {"default": 20260730, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "width": ("INT", {"default": 256, "min": 32, "max": 16384, "step": 32}),
                "height": ("INT", {"default": 256, "min": 32, "max": 16384, "step": 32}),
                "length": ("INT", {"default": 5, "min": 5, "max": 362, "step": 17}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("feature_path",)
    FUNCTION = "extract"
    CATEGORY = "DIAL/H3"
    OUTPUT_NODE = True

    def extract(self, model, conditioning, latent, feature_path: str, seed: int, width: int, height: int, length: int):
        payload = _run_block0_direct(
            model,
            conditioning,
            latent,
            feature_path,
            int(seed),
            int(width),
            int(height),
            int(length),
        )
        metadata = payload.get("_metadata", {})
        text = [
            str(feature_path),
            f"shapes={{{', '.join(f'{key}: {tuple(payload[key].shape)}' for key in _capture_block_keys())}}}",
            f"executed_blocks={metadata.get('executed_blocks')}",
            f"sampler_used={metadata.get('sampler_used')}",
            f"denoise_updates={metadata.get('denoise_updates')}",
        ]
        return {"ui": {"text": text}, "result": (str(feature_path),)}


class H3Block0BatchFeatureExtract:
    """Extract four frame-level block0 features with one prompt graph.

    The four latents are processed sequentially inside the node. This keeps the
    output contract simple and avoids invoking sampler or denoise code paths.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "latent_0": ("LATENT",),
                "latent_1": ("LATENT",),
                "latent_2": ("LATENT",),
                "latent_3": ("LATENT",),
                "feature_paths_json": ("STRING", {"multiline": True, "default": "[]"}),
                "seed": ("INT", {"default": 20260730, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "width": ("INT", {"default": 256, "min": 32, "max": 16384, "step": 32}),
                "height": ("INT", {"default": 256, "min": 32, "max": 16384, "step": 32}),
                "length": ("INT", {"default": 5, "min": 5, "max": 362, "step": 17}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("feature_paths_json",)
    FUNCTION = "extract"
    CATEGORY = "DIAL/H3"
    OUTPUT_NODE = True

    def extract(
        self,
        model,
        conditioning,
        latent_0,
        latent_1,
        latent_2,
        latent_3,
        feature_paths_json: str,
        seed: int,
        width: int,
        height: int,
        length: int,
    ):
        import json

        paths = json.loads(feature_paths_json)
        if len(paths) != 4:
            raise ValueError(f"feature_paths_json must contain 4 paths, got {len(paths)}")
        latents = [latent_0, latent_1, latent_2, latent_3]
        shapes = []
        payloads = _run_block0_batch_direct(
            model,
            conditioning,
            latents,
            paths,
            int(seed),
            int(width),
            int(height),
            int(length),
        )
        for path, payload in zip(paths, payloads):
            metadata = payload.get("_metadata", {})
            if metadata.get("sampler_used") or metadata.get("denoise_updates") != 0:
                raise RuntimeError(f"unexpected sampler/denoise metadata for {path}: {metadata}")
            shapes.append({key: tuple(payload[key].shape) for key in _capture_block_keys()})
        text = [json.dumps(paths), f"shapes={shapes}", f"executed_blocks={_capture_block_index() + 1}"]
        return {"ui": {"text": text}, "result": (json.dumps(paths),)}


class H3FeatureCapture:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "feature_path": ("STRING", {"default": str(ALLOWED_ROOT / "feature.pt")}),
                "width": ("INT", {"default": 832, "min": 32, "max": 16384, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 16384, "step": 32}),
                "length": ("INT", {"default": 5, "min": 5, "max": 362, "step": 17}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "DIAL/H3"

    def apply(self, model, feature_path: str, width: int, height: int, length: int):
        output_path = _validated_output_path(feature_path)
        patched = model.clone()
        capture = {}

        latent_t = 2 if length <= 5 else ((length - 5) // 17) * 5 + 2
        grid_t = latent_t
        grid_h = height // 32
        grid_w = width // 32
        video_tokens = grid_t * grid_h * grid_w

        def make_patch(layer_index: int):
            def patch(args, extra_options):
                result = extra_options["original_block"](args)
                hidden = result["img"]
                if hidden.shape[0] < video_tokens:
                    raise RuntimeError(
                        f"H3 packed sequence too short: {hidden.shape[0]} < {video_tokens}"
                    )
                video = hidden[-video_tokens:].reshape(grid_t, grid_h, grid_w, hidden.shape[-1])
                t_index = torch.tensor([0], device=video.device)
                rows = torch.linspace(0, grid_h - 1, 4, device=video.device).round().long()
                cols = torch.linspace(0, grid_w - 1, 4, device=video.device).round().long()
                coords = torch.cartesian_prod(t_index, rows, cols)
                selected = video[coords[:, 0], coords[:, 1], coords[:, 2], :]
                # H3 hidden activations are bfloat16 and can exceed float16's
                # finite range. Persist float32 so feature capture cannot turn
                # a finite activation into +/-inf before the projector sees it.
                capture[f"blocks.{layer_index}"] = selected.detach().to("cpu", torch.float32).unsqueeze(0)
                if layer_index == HOOK_LAYERS[-1]:
                    payload = dict(capture)
                    payload["_grid_thw"] = torch.tensor([1, 4, 4], dtype=torch.int64)
                    payload["_metadata"] = {
                        "backbone": "MiniMax-H3-FL2VA-pruned-fp8-scaled",
                        "hook_layers": list(HOOK_LAYERS),
                        "hidden_size": int(hidden.shape[-1]),
                        "source_grid_thw": [grid_t, grid_h, grid_w],
                        "selected_grid_thw": [1, 4, 4],
                        "feature_path": str(output_path),
                    }
                    tmp = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
                    torch.save(payload, tmp)
                    os.replace(tmp, output_path)
                return result

            return patch

        for layer_index in HOOK_LAYERS:
            patched.set_model_patch_replace(
                make_patch(layer_index), "dit", "double_block", layer_index
            )
        return (patched,)


class H3VisualConditioningNoVAE:
    """Use Qwen3-VL image tokens without an H3 video-VAE keyframe anchor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": "robot manipulation task"}),
                "width": ("INT", {"default": 256, "min": 32, "max": 16384, "step": 32}),
                "height": ("INT", {"default": 256, "min": 32, "max": 16384, "step": 32}),
                "length": ("INT", {"default": 5, "min": 5, "max": 362, "step": 17}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("conditioning", "latent")
    FUNCTION = "encode"
    CATEGORY = "DIAL/H3"

    def encode(self, clip, image, prompt: str, width: int, height: int, length: int):
        latent, _ = _empty_av_latent(width, height, length)
        visual = _resize(image[:1], width, height, "disabled")
        tokens = clip.tokenize(prompt, images=[visual])
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return conditioning, latent


class H3FeatureSink:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "feature_path": ("STRING", {"default": str(ALLOWED_ROOT / "feature.pt")}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("feature_path",)
    FUNCTION = "finish"
    CATEGORY = "DIAL/H3"
    OUTPUT_NODE = True

    def finish(self, samples, feature_path: str):
        path = _validated_output_path(feature_path)
        if not path.is_file():
            raise RuntimeError(f"H3 feature capture did not create {path}")
        return {"ui": {"text": [str(path)]}, "result": (str(path),)}


class H3VAEFeatureCapture:
    """Persist the frozen H3 VisualVAE latent as 16 spatial tokens."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "feature_path": ("STRING", {"default": str(ALLOWED_ROOT / "vae_feature.pt")}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("feature_path",)
    FUNCTION = "save"
    CATEGORY = "DIAL/H3"
    OUTPUT_NODE = True

    def save(self, samples, feature_path: str):
        path = _validated_output_path(feature_path)
        latent = samples["samples"]
        if not isinstance(latent, torch.Tensor):
            raise TypeError(f"expected tensor H3 VAE latent, got {type(latent)!r}")
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)
        if latent.ndim != 5:
            raise ValueError(f"expected H3 VAE latent [B,C,T,H,W], got {tuple(latent.shape)}")
        batch, channels, _, height, width = latent.shape
        rows = torch.linspace(0, height - 1, 4, device=latent.device).round().long()
        cols = torch.linspace(0, width - 1, 4, device=latent.device).round().long()
        coords = torch.cartesian_prod(rows, cols)
        frame = latent[:, :, 0]
        selected = frame[:, :, coords[:, 0], coords[:, 1]].transpose(1, 2)
        if list(selected.shape) != [batch, 16, channels]:
            raise RuntimeError(f"unexpected H3 VAE token shape {tuple(selected.shape)}")
        payload = {
            "h3_vae.latent": selected.detach().to("cpu", torch.float32),
            "_grid_thw": torch.tensor([1, 4, 4], dtype=torch.int64),
            "_metadata": {
                "backbone": "MiniMax-H3-VisualVAE-fp16",
                "hidden_size": int(channels),
                "source_grid_thw": [1, int(height), int(width)],
                "selected_grid_thw": [1, 4, 4],
                "feature_path": str(path),
            },
        }
        tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return {"ui": {"text": [str(path)]}, "result": (str(path),)}


class H3ConditioningCacheLoad:
    """Load an exact pre-encoded MiniMax-H3 text conditioning from disk.

    Cache keys intentionally match scripts/precondition_instructions.py:
    SHA1 of the stripped UTF-8 instruction. A miss is fatal so an experiment
    cannot silently fall back to the multi-minute 32B text-encoder cold path.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "dynamicPrompts": False}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "load"
    CATEGORY = "conditioning"

    def load(self, text: str):
        cache_root = os.environ.get("DIAL_H3_CONDITIONING_CACHE_DIR", "").strip()
        if not cache_root:
            raise RuntimeError("DIAL_H3_CONDITIONING_CACHE_DIR is required")
        normalized = str(text).strip()
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        path = Path(cache_root).resolve() / f"cond_{digest}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"H3 conditioning cache miss sha1={digest} path={path} text={normalized!r}"
            )
        conditioning = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise RuntimeError(f"invalid H3 conditioning cache object: {path}")
        context = conditioning[0][0]
        if not isinstance(context, torch.Tensor) or not torch.isfinite(context.float()).all():
            raise RuntimeError(f"invalid/non-finite H3 conditioning tensor: {path}")
        print(
            f"[DIAL-H3-CONDITIONING-CACHE] hit sha1={digest} "
            f"shape={tuple(context.shape)} dtype={context.dtype}",
            flush=True,
        )
        return (conditioning,)


NODE_CLASS_MAPPINGS = {
    "H3ConditioningCacheLoad": H3ConditioningCacheLoad,
    "H3Block0FeatureExtract": H3Block0FeatureExtract,
    "H3Block0BatchFeatureExtract": H3Block0BatchFeatureExtract,
    "H3FeatureCapture": H3FeatureCapture,
    "H3VisualConditioningNoVAE": H3VisualConditioningNoVAE,
    "H3FeatureSink": H3FeatureSink,
    "H3VAEFeatureCapture": H3VAEFeatureCapture,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ConditioningCacheLoad": "Load MiniMax H3 Conditioning Cache",
    "H3Block0FeatureExtract": "Extract MiniMax H3 Block0 Feature",
    "H3Block0BatchFeatureExtract": "Extract MiniMax H3 Block0 Features Batch4",
    "H3FeatureCapture": "Capture MiniMax H3 Features",
    "H3VisualConditioningNoVAE": "MiniMax H3 Visual Conditioning (No VAE)",
    "H3FeatureSink": "Finalize MiniMax H3 Features",
    "H3VAEFeatureCapture": "Capture MiniMax H3 VisualVAE Features",
}
