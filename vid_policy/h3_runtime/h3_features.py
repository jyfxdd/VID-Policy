from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch


def _capture_block_indices() -> tuple[int, ...]:
    """Return the ordered H3 blocks captured by one clean partial forward.

    ``H3_BLOCK_CAPTURE_INDICES`` is the multi-block protocol.  The legacy
    scalar remains supported so existing block0/block16 runs keep their exact
    behavior when the new variable is absent.
    """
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

    Mirrors dial_h3_feature_capture._capture_block_index: controlled by
    H3_BLOCK_CAPTURE_INDEX (default 0 keeps the original block0 behaviour).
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


class H3FeatureClient:
    """Frozen MiniMax-H3 feature service used by DIAL training."""

    def __init__(
        self,
        server_url: str,
        input_dir: str,
        feature_dir: str,
        timeout_seconds: float = 1200.0,
        model_seed: int = 20260718,
        mode: str = "transformer_direct",
    ):
        self.server_url = server_url.rstrip("/")
        self.input_dir = Path(input_dir).resolve()
        self.feature_dir = Path(feature_dir).resolve()
        self.timeout_seconds = float(timeout_seconds)
        self.model_seed = int(model_seed)
        self.mode = str(mode)
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.feature_dir.mkdir(parents=True, exist_ok=True)
        self.wan_lora_trainable = False
        self.lora_adapter_dir = ""
        default_unet_name = "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
        if os.environ.get("DIAL_ACCELERATOR", "").strip().lower() == "npu":
            default_unet_name = "minimax_h3_fl2va_bf16.safetensors"
        self.unet_name = os.environ.get(
            "H3_UNET_NAME",
            default_unet_name,
        )
        self.clip_name = os.environ.get(
            "H3_CLIP_NAME",
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        )
        self.video_vae_name = os.environ.get(
            "H3_VIDEO_VAE_NAME",
            "minimax_h3_video_vae_fp16.safetensors",
        )

    def _text_conditioning_node(self, instruction: str) -> dict:
        text = str(instruction or "robot manipulation task").strip()
        if os.environ.get("DIAL_H3_CONDITIONING_CACHE_DIR", "").strip():
            return {
                "class_type": "H3ConditioningCacheLoad",
                "inputs": {"text": text},
            }
        return {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": text, "clip": ["3", 0]},
        }

    def _submit(self, prompt: dict) -> str:
        body = json.dumps({"prompt": prompt, "client_id": "dial-h3-train"}).encode()
        request = urllib.request.Request(
            f"{self.server_url}/prompt", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)
        if result.get("node_errors"):
            raise RuntimeError(f"H3 prompt validation failed: {result['node_errors']}")
        return str(result["prompt_id"])

    def _wait(self, prompt_id: str) -> dict:
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            with urllib.request.urlopen(
                f"{self.server_url}/history/{prompt_id}", timeout=30
            ) as response:
                result = json.load(response)
            if prompt_id in result:
                record = result[prompt_id]
                status = record.get("status", {})
                if status.get("status_str") != "success":
                    raise RuntimeError(f"H3 feature request failed: {status}")
                return record
            time.sleep(0.2)
        raise TimeoutError(f"H3 feature request {prompt_id} exceeded {self.timeout_seconds}s")

    def extract_features(
        self,
        image,
        instruction: str = "",
        *,
        height: int = 256,
        width: int = 256,
        num_frames: int = 1,
        num_inference_steps: int = 1,
    ):
        if num_frames != 1:
            raise ValueError("H3 DIAL contract is one current frame per feature request")
        if self.mode == "transformer_sampler" and num_inference_steps != 1:
            raise ValueError("H3 sampler compatibility mode requires one denoising step")
        if self.mode != "transformer_sampler" and num_inference_steps not in (0, 1):
            raise ValueError("H3 direct feature extraction runs one forward pass, not a denoising loop")
        request_id = uuid.uuid4().hex
        image_name = f"dial_h3_{os.getpid()}_{request_id}.png"
        image_path = self.input_dir / image_name
        feature_path = self.feature_dir / f"{request_id}.pt"
        image.resize((width, height)).convert("RGB").save(image_path)
        if self.mode == "visual_vae":
            prompt = {
                "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
                "4": {"class_type": "VAELoader", "inputs": {
                    "vae_name": self.video_vae_name,
                }},
                "5": {"class_type": "VAEEncode", "inputs": {
                    "pixels": ["1", 0], "vae": ["4", 0],
                }},
                "6": {"class_type": "H3VAEFeatureCapture", "inputs": {
                    "samples": ["5", 0], "feature_path": str(feature_path),
                }},
            }
        elif self.mode == "transformer_sampler":
            prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "2": {"class_type": "UNETLoader", "inputs": {
                "unet_name": self.unet_name,
                "weight_dtype": "default",
            }},
            "3": {"class_type": "CLIPLoader", "inputs": {
                "clip_name": self.clip_name,
                "type": "minimax", "device": "cpu",
            }},
            "5": {"class_type": "H3FeatureCapture", "inputs": {
                "model": ["2", 0], "feature_path": str(feature_path),
                "width": width, "height": height, "length": 5,
            }},
            "6": {"class_type": "H3VisualConditioningNoVAE", "inputs": {
                "clip": ["3", 0], "image": ["1", 0],
                "prompt": instruction or "robot manipulation task",
                "width": width, "height": height, "length": 5,
            }},
            "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": self.model_seed}},
            "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
            "9": {"class_type": "BasicScheduler", "inputs": {
                "model": ["5", 0], "scheduler": "simple", "steps": 1, "denoise": 1.0,
            }},
            "10": {"class_type": "BasicGuider", "inputs": {
                "model": ["5", 0], "conditioning": ["6", 0],
            }},
            "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
                "noise": ["7", 0], "guider": ["10", 0], "sampler": ["8", 0],
                "sigmas": ["9", 0], "latent_image": ["6", 1],
            }},
            "12": {"class_type": "H3FeatureSink", "inputs": {
                "samples": ["11", 0], "feature_path": str(feature_path),
            }},
            }
        elif self.mode == "block0_clean":
            prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "2": {"class_type": "UNETLoader", "inputs": {
                "unet_name": self.unet_name,
                "weight_dtype": "default",
            }},
            "3": {"class_type": "CLIPLoader", "inputs": {
                "clip_name": self.clip_name,
                "type": "minimax", "device": "cpu",
            }},
            "4": {"class_type": "VAELoader", "inputs": {
                "vae_name": self.video_vae_name,
            }},
            "5": {"class_type": "VAEEncode", "inputs": {
                "pixels": ["1", 0], "vae": ["4", 0],
            }},
            "6": self._text_conditioning_node(instruction),
            "13": {"class_type": "H3Block0FeatureExtract", "inputs": {
                "model": ["2", 0], "conditioning": ["6", 0], "latent": ["5", 0],
                "feature_path": str(feature_path), "seed": self.model_seed,
                "width": width, "height": height, "length": 5,
            }},
            }
        else:
            prompt = {
            "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
            "2": {"class_type": "UNETLoader", "inputs": {
                "unet_name": self.unet_name,
                "weight_dtype": "default",
            }},
            "3": {"class_type": "CLIPLoader", "inputs": {
                "clip_name": self.clip_name,
                "type": "minimax", "device": "cpu",
            }},
            "6": {"class_type": "H3VisualConditioningNoVAE", "inputs": {
                "clip": ["3", 0], "image": ["1", 0],
                "prompt": instruction or "robot manipulation task",
                "width": width, "height": height, "length": 5,
            }},
            "13": {"class_type": "H3DirectFeatureExtract", "inputs": {
                "model": ["2", 0], "conditioning": ["6", 0], "latent": ["6", 1],
                "feature_path": str(feature_path),
                "width": width, "height": height, "length": 5,
                "seed": self.model_seed,
            }},
            }
        started = time.perf_counter()
        try:
            prompt_id = self._submit(prompt)
            self._wait(prompt_id)
            features = torch.load(feature_path, map_location="cpu", weights_only=False)
            metadata = features.get("_metadata")
            if not isinstance(metadata, dict):
                raise RuntimeError("H3 feature result is missing provenance metadata")
            expected_hidden = 24 if self.mode == "visual_vae" else 5376
            if metadata.get("hidden_size") != expected_hidden:
                raise RuntimeError(f"unexpected H3 hidden size: {metadata}")
            if self.mode == "block0_clean":
                block_indices = _capture_block_indices()
                block_index = block_indices[-1]
                capture_mode, feature_type = _capture_mode_and_feature_type()
                direct_contract = {
                    "capture_mode": capture_mode,
                    "feature_type": feature_type,
                    "model_entrypoint": "diffusion_model_direct",
                    "forward_passes": 1,
                    "executed_blocks": block_index + 1,
                    "executed_block_indices": list(block_indices),
                    "early_exit_after_block": block_index,
                    "early_exit_caught": True,
                    "final_layer_executed": False,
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
                    "hook_layers": list(block_indices),
                    "selected_grid_thw": [1, 4, 4],
                }
            elif self.mode not in ("visual_vae", "transformer_sampler"):
                direct_contract = {
                    "capture_mode": "direct_forward_no_sampler",
                    "feature_type": "h3_transformer_hidden_state",
                    "model_entrypoint": "diffusion_model_direct",
                    "forward_passes": 1,
                    "random_noise_used": False,
                    "sampler_used": False,
                    "denoise_updates": 0,
                    "apply_model_used": False,
                    "calculate_denoised_used": False,
                    "sampling_preparation_used": False,
                    "representation_timestep": 0.0,
                    "latent_source": "zero_empty_av",
                    "conditioning_source": "qwen3vl_image_and_instruction",
                }
            else:
                direct_contract = {}
            if direct_contract:
                mismatched = {
                    key: {"expected": expected, "actual": metadata.get(key)}
                    for key, expected in direct_contract.items()
                    if metadata.get(key) != expected
                }
                if mismatched:
                    raise RuntimeError(f"unexpected H3 capture mode: {metadata}")
            feature_keys = (
                ("h3_vae.latent",)
                if self.mode == "visual_vae"
                else (_capture_block_keys() if self.mode == "block0_clean" else ("blocks.16", "blocks.33", "blocks.49"))
            )
            expected = set(feature_keys) | {"_grid_thw", "_metadata"}
            if set(features) != expected:
                raise RuntimeError(f"unexpected H3 feature keys: {sorted(features)}")
            for key in feature_keys:
                if list(features[key].shape) != [1, 16, expected_hidden]:
                    raise RuntimeError(f"unexpected H3 feature shape {key}={features[key].shape}")
                if not torch.isfinite(features[key].float()).all():
                    raise RuntimeError(f"non-finite H3 features at {key}")
            return features, time.perf_counter() - started
        finally:
            image_path.unlink(missing_ok=True)
            feature_path.unlink(missing_ok=True)

    def extract_block0_features_batch4(
        self,
        images,
        instruction: str = "",
        *,
        height: int = 256,
        width: int = 256,
        num_frames: int = 1,
        num_inference_steps: int = 0,
    ):
        """Extract four block0 clean-frame features in one Comfy prompt."""
        if self.mode != "block0_clean":
            raise ValueError("batch4 extraction is only valid for block0_clean mode")
        if num_frames != 1 or num_inference_steps not in (0, 1):
            raise ValueError("block0 batch extraction is representation-only, not a denoising loop")
        images = list(images)
        if len(images) != 4:
            raise ValueError(f"block0 batch extraction requires exactly 4 images, got {len(images)}")

        request_id = uuid.uuid4().hex
        image_names = []
        image_paths = []
        feature_paths = []
        for index, image in enumerate(images):
            image_name = f"dial_h3_{os.getpid()}_{request_id}_{index}.png"
            image_path = self.input_dir / image_name
            feature_path = self.feature_dir / f"{request_id}_{index}.pt"
            image.resize((width, height)).convert("RGB").save(image_path)
            image_names.append(image_name)
            image_paths.append(image_path)
            feature_paths.append(feature_path)

        prompt = {
            "2": {"class_type": "UNETLoader", "inputs": {
                "unet_name": self.unet_name,
                "weight_dtype": "default",
            }},
            "3": {"class_type": "CLIPLoader", "inputs": {
                "clip_name": self.clip_name,
                "type": "minimax", "device": "cpu",
            }},
            "4": {"class_type": "VAELoader", "inputs": {
                "vae_name": self.video_vae_name,
            }},
            "6": self._text_conditioning_node(instruction),
            "13": {"class_type": "H3Block0BatchFeatureExtract", "inputs": {
                "model": ["2", 0],
                "conditioning": ["6", 0],
                "latent_0": ["5", 0],
                "latent_1": ["15", 0],
                "latent_2": ["25", 0],
                "latent_3": ["35", 0],
                "feature_paths_json": json.dumps([str(path) for path in feature_paths]),
                "seed": self.model_seed,
                "width": width, "height": height, "length": 5,
            }},
        }
        for index, image_name in enumerate(image_names):
            load_node = str(1 + index * 10)
            vae_node = str(5 + index * 10)
            prompt[load_node] = {
                "class_type": "LoadImage",
                "inputs": {"image": image_name},
            }
            prompt[vae_node] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": [load_node, 0], "vae": ["4", 0]},
            }

        started = time.perf_counter()
        try:
            prompt_id = self._submit(prompt)
            self._wait(prompt_id)
            block_indices = _capture_block_indices()
            block_index = block_indices[-1]
            block_keys = _capture_block_keys()
            capture_mode, feature_type = _capture_mode_and_feature_type()
            results = []
            for feature_path in feature_paths:
                features = torch.load(feature_path, map_location="cpu", weights_only=False)
                metadata = features.get("_metadata")
                if not isinstance(metadata, dict):
                    raise RuntimeError("H3 block0 batch result is missing provenance metadata")
                direct_contract = {
                    "capture_mode": capture_mode,
                    "feature_type": feature_type,
                    "model_entrypoint": "diffusion_model_direct",
                    "forward_passes": 1,
                    "executed_blocks": block_index + 1,
                    "executed_block_indices": list(block_indices),
                    "early_exit_after_block": block_index,
                    "early_exit_caught": True,
                    "final_layer_executed": False,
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
                    "hook_layers": list(block_indices),
                    "selected_grid_thw": [1, 4, 4],
                }
                mismatched = {
                    key: {"expected": expected, "actual": metadata.get(key)}
                    for key, expected in direct_contract.items()
                    if metadata.get(key) != expected
                }
                if mismatched:
                    raise RuntimeError(f"unexpected H3 block0 batch capture metadata: {mismatched}")
                expected = set(block_keys) | {"_grid_thw", "_metadata"}
                if set(features) != expected:
                    raise RuntimeError(f"unexpected H3 block0 batch feature keys: {sorted(features)}")
                for block_key in block_keys:
                    if list(features[block_key].shape) != [1, 16, 5376]:
                        raise RuntimeError(
                            f"unexpected H3 block batch feature shape "
                            f"{block_key}={features[block_key].shape}"
                        )
                    if not torch.isfinite(features[block_key].float()).all():
                        raise RuntimeError(f"non-finite H3 block features at {block_key}")
                results.append(features)
            return results, time.perf_counter() - started
        finally:
            for path in image_paths:
                path.unlink(missing_ok=True)
            for path in feature_paths:
                path.unlink(missing_ok=True)


class H3InProcessBlock0Client:
    """In-process MiniMax-H3 clean-latent feature extractor."""

    def __init__(
        self,
        input_dir: str,
        feature_dir: str,
        *,
        model_seed: int = 20260730,
    ):
        self.input_dir = Path(input_dir).resolve()
        self.feature_dir = Path(feature_dir).resolve()
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.feature_dir.mkdir(parents=True, exist_ok=True)
        self.model_seed = int(model_seed)
        self.wan_lora_trainable = False
        self.lora_adapter_dir = ""
        self.unet_name = os.environ.get("H3_UNET_NAME", "minimax_h3_fl2va_bf16.safetensors")
        self.clip_name = os.environ.get(
            "H3_CLIP_NAME",
            "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        )
        self.video_vae_name = os.environ.get(
            "H3_VIDEO_VAE_NAME",
            "minimax_h3_video_vae_fp16.safetensors",
        )
        self.comfy_root = Path(os.environ.get("COMFYUI_ROOT", "./ComfyUI")).resolve()
        self.model_root = Path(
            os.environ.get("H3_MODEL_ROOT", "./models/MiniMax-H3")
        ).resolve()
        self._conditioning_cache: dict[str, object] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        for path in (
            self.model_root / "diffusion_models" / self.unet_name,
            self.model_root / "text_encoders" / self.clip_name,
            self.model_root / "vae" / self.video_vae_name,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"missing H3 in-process model file: {path}")
        if str(self.comfy_root) not in sys.path:
            sys.path.insert(0, str(self.comfy_root))
        if self.unet_name == "minimax_h3_fl2va_int8_convrot.safetensors":
            if hasattr(torch, "npu") and torch.npu.is_available():
                from vid_policy.h3_runtime.h3_npu_quant_compat import install

                self._quant_kernel_counts = install()
        os.environ.setdefault("DIAL_H3_FEATURE_ALLOWED_ROOT", str(self.feature_dir))
        os.environ.setdefault("H3_BACKBONE_LABEL", "MiniMax-H3-FL2VA-INT8" if "int8" in self.unet_name else "MiniMax-H3-FL2VA-bf16")
        old_argv = list(sys.argv)
        sys.argv = [old_argv[0]]
        try:
            import folder_paths
            from nodes import CLIPLoader, CLIPTextEncode, UNETLoader, VAEEncode, VAELoader
        finally:
            sys.argv = old_argv
        folder_paths.add_model_folder_path(
            "diffusion_models",
            str(self.model_root / "diffusion_models"),
            is_default=True,
        )
        folder_paths.add_model_folder_path(
            "text_encoders",
            str(self.model_root / "text_encoders"),
            is_default=True,
        )
        folder_paths.add_model_folder_path("vae", str(self.model_root / "vae"), is_default=True)
        from importlib import util

        capture_path = self.comfy_root / "custom_nodes" / "dial_h3_feature_capture" / "__init__.py"
        if not capture_path.is_file():
            capture_path = Path(__file__).resolve().parent / "comfy_custom_node" / "dial_h3_feature_capture" / "__init__.py"
        spec = util.spec_from_file_location("dial_h3_feature_capture_inprocess", capture_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot import H3 block0 capture node from {capture_path}")
        module = util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self._torch = torch
        self._vae_encode_cls = VAEEncode
        self._text_encode_cls = CLIPTextEncode
        self._capture_cls = module.H3Block0FeatureExtract
        self._batch_capture_cls = module.H3Block0BatchFeatureExtract
        self._model = UNETLoader().load_unet(self.unet_name, "default")[0]
        # qwen3vl-32B text encoder is lazy. Strict training runs must provide
        # a complete conditioning cache and therefore never enter this path.
        self._clip = None
        self._vae = VAELoader().load_vae(self.video_vae_name)[0]
        self._loaded = True

    def _ensure_clip_loaded(self):
        if self._clip is None:
            from nodes import CLIPLoader

            self._clip = CLIPLoader().load_clip(self.clip_name, "minimax", "cpu")[0]
        return self._clip

    def _conditioning(self, instruction: str):
        text = instruction or "robot manipulation task"
        strict_cache = os.environ.get("DIAL_H3_CONDITIONING_REQUIRE_HIT", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        cached = self._conditioning_cache.get(text)
        if cached is not None:
            return cached
        disk_path = self._conditioning_disk_path(text)
        if disk_path is not None and disk_path.exists():
            try:
                conditioning = torch.load(disk_path, map_location="cpu", weights_only=False)
                if strict_cache:
                    self._validate_conditioning_cache_payload(conditioning, disk_path)
                self._conditioning_cache[text] = conditioning
                return conditioning
            except Exception as exc:
                if strict_cache:
                    raise RuntimeError(
                        f"strict H3 conditioning cache entry is invalid: {disk_path}: {exc}"
                    ) from exc
                # corrupt/partial cache entry: re-encode below and overwrite
                disk_path.unlink(missing_ok=True)
        if strict_cache:
            location = str(disk_path) if disk_path is not None else "disabled (DIAL_H3_CONDITIONING_DISK_CACHE=0)"
            digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
            raise RuntimeError(
                "strict H3 conditioning cache miss; refusing to load the 32B text encoder: "
                f"sha1={digest} path={location}"
            )
        with torch.inference_mode():
            conditioning = self._text_encode_cls().encode(self._ensure_clip_loaded(), text)[0]
        self._conditioning_cache[text] = conditioning
        if disk_path is not None:
            try:
                tmp = disk_path.with_suffix(disk_path.suffix + f".tmp.{os.getpid()}")
                torch.save(conditioning, tmp)
                os.replace(tmp, disk_path)
            except OSError:
                pass
        return conditioning

    @staticmethod
    def _validate_conditioning_cache_payload(conditioning, path: Path) -> None:
        """Fail closed on a malformed or non-finite cached MiniMax-H3 prompt."""
        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise RuntimeError(f"expected a non-empty conditioning sequence, got {type(conditioning).__name__}")
        entry = conditioning[0]
        if not isinstance(entry, (list, tuple)) or not entry:
            raise RuntimeError(f"expected conditioning[0] to be a non-empty sequence in {path}")
        context = entry[0]
        if not isinstance(context, torch.Tensor):
            raise RuntimeError(f"expected conditioning[0][0] Tensor in {path}, got {type(context).__name__}")
        if context.ndim != 3 or context.shape[0] != 1 or context.shape[-1] != 5120:
            raise RuntimeError(f"unexpected conditioning tensor shape in {path}: {tuple(context.shape)}")
        if not torch.isfinite(context).all().item():
            raise RuntimeError(f"conditioning tensor is non-finite in {path}")

    def _conditioning_disk_path(self, text: str):
        if os.environ.get("DIAL_H3_CONDITIONING_DISK_CACHE", "1").strip() in ("", "0"):
            return None
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        cache_root = os.environ.get("DIAL_H3_CONDITIONING_CACHE_DIR", "").strip()
        cache_dir = Path(cache_root) if cache_root else self.feature_dir / "conditioning_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"cond_{digest}.pt"

    @staticmethod
    def _pil_to_tensor(image, *, height: int, width: int) -> torch.Tensor:
        arr = np.asarray(image.resize((width, height)).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).contiguous()

    @staticmethod
    def _validate_block0_payload(features: dict) -> None:
        block_indices = _capture_block_indices()
        block_index = block_indices[-1]
        block_keys = _capture_block_keys()
        capture_mode, feature_type = _capture_mode_and_feature_type()
        expected = set(block_keys) | {"_grid_thw", "_metadata"}
        if set(features) != expected:
            raise RuntimeError(f"H3 in-process block{block_index} keys={sorted(features)}, expected={sorted(expected)}")
        metadata = features.get("_metadata")
        if not isinstance(metadata, dict):
            raise RuntimeError("H3 in-process block0 result is missing metadata")
        for key, expected_value in {
            "capture_mode": capture_mode,
            "feature_type": feature_type,
            "model_entrypoint": "diffusion_model_direct",
            "forward_passes": 1,
            "executed_blocks": block_index + 1,
            "executed_block_indices": list(block_indices),
            "early_exit_after_block": block_index,
            "early_exit_caught": True,
            "final_layer_executed": False,
            "random_noise_used": False,
            "sampler_used": False,
            "denoise_updates": 0,
            "apply_model_used": False,
            "calculate_denoised_used": False,
            "sampling_preparation_used": False,
            "latent_source": "h3_visual_vae_clean_encode",
            "conditioning_source": "qwen3vl_text_only_instruction",
            "visual_condition_tokens": 0,
            "hook_layers": list(block_indices),
            "selected_grid_thw": [1, 4, 4],
        }.items():
            if metadata.get(key) != expected_value:
                raise RuntimeError(
                    f"H3 in-process block{block_index} metadata mismatch {key}: "
                    f"expected={expected_value!r} actual={metadata.get(key)!r}"
                )
        grid = features["_grid_thw"]
        if [int(x) for x in grid.reshape(-1).tolist()] != [1, 4, 4]:
            raise RuntimeError(f"H3 in-process block0 grid mismatch: {grid}")
        for block_key in block_keys:
            tensor = features[block_key]
            if list(tensor.shape) != [1, 16, 5376]:
                raise RuntimeError(
                    f"H3 in-process {block_key} shape mismatch: {list(tensor.shape)}"
                )
            if not torch.isfinite(tensor.float()).all():
                raise RuntimeError(f"H3 in-process {block_key} produced non-finite features")

    def extract_features(
        self,
        image,
        instruction: str = "",
        *,
        height: int = 256,
        width: int = 256,
        num_frames: int = 1,
        num_inference_steps: int = 0,
    ):
        if num_frames != 1 or num_inference_steps not in (0, 1):
            raise ValueError("H3 in-process block0 is one clean representation forward, not sampling")
        self._load()
        started = time.perf_counter()
        feature_path = self.feature_dir / f"inprocess_{os.getpid()}_{uuid.uuid4().hex}.pt"
        try:
            pixels = self._pil_to_tensor(image, height=height, width=width)
            conditioning = self._conditioning(instruction)
            with torch.inference_mode():
                latent = self._vae_encode_cls().encode(self._vae, pixels)[0]
                self._capture_cls().extract(
                    self._model,
                    conditioning,
                    latent,
                    str(feature_path),
                    self.model_seed,
                    int(width),
                    int(height),
                    5,
                )
            features = torch.load(feature_path, map_location="cpu", weights_only=False)
            self._validate_block0_payload(features)
            return features, time.perf_counter() - started
        finally:
            feature_path.unlink(missing_ok=True)

    def extract_block0_features_batch4(
        self,
        images,
        instruction: str = "",
        *,
        height: int = 256,
        width: int = 256,
        num_frames: int = 1,
        num_inference_steps: int = 0,
    ):
        images = list(images)
        if len(images) != 4:
            raise ValueError(f"H3 in-process block0 history requires 4 images, got {len(images)}")
        if num_frames != 1 or num_inference_steps not in (0, 1):
            raise ValueError("H3 in-process block0 history is representation-only, not sampling")
        self._load()
        started = time.perf_counter()
        conditioning = self._conditioning(instruction)
        feature_paths = [
            self.feature_dir / f"inprocess_{os.getpid()}_{uuid.uuid4().hex}_{idx}.pt"
            for idx in range(4)
        ]
        results = []
        try:
            latents = []
            with torch.inference_mode():
                for image in images:
                    pixels = self._pil_to_tensor(image, height=height, width=width)
                    latents.append(self._vae_encode_cls().encode(self._vae, pixels)[0])
                self._batch_capture_cls().extract(
                    self._model,
                    conditioning,
                    latents[0],
                    latents[1],
                    latents[2],
                    latents[3],
                    json.dumps([str(path) for path in feature_paths]),
                    self.model_seed,
                    int(width),
                    int(height),
                    5,
                )
            for feature_path in feature_paths:
                features = torch.load(feature_path, map_location="cpu", weights_only=False)
                self._validate_block0_payload(features)
                results.append(features)
        finally:
            for feature_path in feature_paths:
                feature_path.unlink(missing_ok=True)
        return results, time.perf_counter() - started


def load_deterministic_h3(server_url: str, input_dir: str, feature_dir: str):
    return H3FeatureClient(server_url, input_dir, feature_dir)


def load_deterministic_h3_vae(server_url: str, input_dir: str, feature_dir: str):
    return H3FeatureClient(server_url, input_dir, feature_dir, mode="visual_vae")


def load_deterministic_h3_block0(server_url: str, input_dir: str, feature_dir: str):
    if os.environ.get("H3_BLOCK0_INPROCESS", "").strip() == "1":
        return H3InProcessBlock0Client(input_dir, feature_dir)

    # A comma-separated value assigns one frozen H3 service and its private
    # input/output directories to each DDP local rank. This keeps every DIAL
    # rank paired with exactly one H3 NPU without a shared proxy or cross-rank
    # feature handoff. A scalar value preserves the original single-service API.
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    def rank_value(value: str, label: str) -> str:
        values = [item.strip() for item in value.split(",") if item.strip()]
        if len(values) == 1:
            return values[0]
        if local_rank >= len(values):
            raise RuntimeError(
                f"{label} has {len(values)} rank entries but LOCAL_RANK={local_rank}"
            )
        return values[local_rank]

    return H3FeatureClient(
        rank_value(server_url, "h3_server_url"),
        rank_value(input_dir, "h3_input_dir"),
        rank_value(feature_dir, "h3_feature_dir"),
        mode="block0_clean",
    )
