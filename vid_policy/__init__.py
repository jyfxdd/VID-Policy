"""VID-Policy: Scaling Vision-Language-Action Models with Video Generative Priors (ICLR 2027)."""

from vid_policy.h3_visual_fusion import (
    H3_SOURCES,
    WALA_TARGETS,
    H3WALAVisualor,
    LoRABranch,
    VisionLoRAOnly,
    canonical_h3_prompt,
    extract_history_features,
    resolve_h3_prompt,
)
from vid_policy.h3_language_fusion import (
    MODULES as LANGUAGE_LORA_MODULES,
    TARGETS as LANGUAGE_TARGETS,
    H3WALALanguage,
)
from vid_policy.checkpoint_utils import load_vid_policy_delta, sha256_file
from vid_policy.mechanism_probe import MODES as PROBE_MODES, instrument as instrument_probe, paired as run_paired_probe
from vid_policy.wala_patch import attach_vid_policy

__all__ = [
    "H3_SOURCES",
    "WALA_TARGETS",
    "LANGUAGE_TARGETS",
    "LANGUAGE_LORA_MODULES",
    "LoRABranch",
    "VisionLoRAOnly",
    "H3WALAVisualor",
    "H3WALALanguage",
    "canonical_h3_prompt",
    "resolve_h3_prompt",
    "extract_history_features",
    "load_vid_policy_delta",
    "sha256_file",
    "attach_vid_policy",
    "PROBE_MODES",
    "instrument_probe",
    "run_paired_probe",
]
