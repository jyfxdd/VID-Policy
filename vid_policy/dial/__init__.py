"""DIAL (Qwen2.5-VL-3B) receiver modules for VID-Policy (Section 4.1 / Table 1)."""

from vid_policy.dial.inject import (
    DialQwenKVContext,
    clear_dial_qwen_kv_prefix,
    get_dial_qwen_kv_context,
    install_dial_qwen_kv_injection,
    set_dial_qwen_kv_prefix,
    uninstall_dial_qwen_kv_injection,
)
from vid_policy.dial.projector import (
    ConditionalGate,
    DIALVideoKVProjector,
    create_dial_h3_history4_projector,
    create_dial_h3_projector,
)
from vid_policy.dial.vla_lora import (
    disable_vla_lora,
    discover_vla_lora_targets,
    install_vla_lora,
    install_vla_lora_from_checkpoint,
    load_vla_lora_state_dict,
    vla_lora_named_parameters,
    vla_lora_state_dict,
)

__all__ = [
    "ConditionalGate",
    "DIALVideoKVProjector",
    "create_dial_h3_projector",
    "create_dial_h3_history4_projector",
    "DialQwenKVContext",
    "get_dial_qwen_kv_context",
    "set_dial_qwen_kv_prefix",
    "clear_dial_qwen_kv_prefix",
    "install_dial_qwen_kv_injection",
    "uninstall_dial_qwen_kv_injection",
    "discover_vla_lora_targets",
    "install_vla_lora",
    "vla_lora_named_parameters",
    "vla_lora_state_dict",
    "load_vla_lora_state_dict",
    "install_vla_lora_from_checkpoint",
    "disable_vla_lora",
]
