"""Process-local exact Ascend NPU kernel substitutions for INT8/FP8 H3 weights.

INT8: replace CPU-fallback ``torch._int_mm`` with NPU INT8->INT32 accumulation.
FP8: decode all 256 raw E4M3/E5M2 codes via an exact NPU lookup table.
No model weights or global library files are modified.
"""
from __future__ import annotations

import json
import sys


def install() -> dict[str, int]:
    import comfy_kitchen as ck
    import torch
    import torch_npu

    original_mm = torch._int_mm
    original_decode = ck.dequantize_per_tensor_fp8
    tables: dict[tuple, torch.Tensor] = {}
    scales: dict[tuple, torch.Tensor] = {}
    counts = {"int8": 0, "fp8": 0}

    def npu_int_mm(lhs, rhs):
        if lhs.device.type != "npu":
            return original_mm(lhs, rhs)
        assert lhs.dtype == rhs.dtype == torch.int8
        assert lhs.ndim == rhs.ndim == 2 and lhs.shape[1] == rhs.shape[0]
        if lhs.shape[1] > 65535:
            raise ValueError("NPU INT8 K exceeds 65535; reduction splitting is not supported")
        if rhs.shape[1] > 65535:
            return torch.cat(
                [npu_int_mm(lhs, rhs[:, start:start + 32768].contiguous())
                 for start in range(0, rhs.shape[1], 32768)],
                dim=1,
            )
        key = (str(lhs.device), rhs.shape[-1])
        if key not in scales:
            scales[key] = torch.ones(rhs.shape[-1], device=lhs.device, dtype=torch.float32)
        result = torch_npu.npu_quant_matmul(lhs, rhs, scales[key], output_dtype=torch.int32)
        counts["int8"] += 1
        return result

    def npu_decode_fp8(x, scale, output_type=torch.bfloat16):
        if x.device.type != "npu":
            return original_decode(x, scale, output_type)
        if x.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise TypeError(str(x.dtype))
        key = (str(x.device), x.dtype, output_type)
        if key not in tables:
            tables[key] = torch.arange(256, dtype=torch.uint8).view(x.dtype).to(output_type).to(x.device)
        decoded = tables[key][x.view(torch.uint8).long()]
        result = decoded * scale.to(device=x.device, dtype=output_type)
        counts["fp8"] += 1
        return result

    torch._int_mm = npu_int_mm
    if hasattr(torch, "int8_mm"):
        original_int8_mm = torch.int8_mm
        torch.int8_mm = lambda a, b: npu_int_mm(a, b) if a.device.type == "npu" else original_int8_mm(a, b)
    ck.dequantize_per_tensor_fp8 = npu_decode_fp8
    return counts


def self_test() -> None:
    import comfy_kitchen as ck
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device("npu:0")
    torch.manual_seed(20260904)
    counts = install()
    rows = []
    for k in (32, 5376, 14336):
        for transpose in (False, True):
            a = torch.randint(-128, 128, (8, k), dtype=torch.int8)
            wt = torch.randint(-128, 128, (64, k), dtype=torch.int8)
            b = wt.t() if transpose else wt.t().contiguous()
            expected = a.to(torch.int32) @ b.to(torch.int32)
            result = torch._int_mm(a.npu(), b.npu()).cpu()
            assert torch.equal(expected, result)
            rows.append({"k": k, "transposed": transpose, "int32_max_abs_diff": 0})
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        for target in (torch.bfloat16, torch.float16, torch.float32):
            for value in (0.001, 0.37, 1.0, 17.0):
                raw = torch.arange(256, dtype=torch.uint8).view(dtype)
                scale = torch.tensor(value, dtype=torch.float32)
                expected = raw.to(target) * scale.to(target)
                actual = ck.dequantize_per_tensor_fp8(raw.npu(), scale.npu(), target).cpu()
                assert torch.all((actual == expected) | (torch.isnan(actual) & torch.isnan(expected)))
    print(json.dumps({"status": "PASS", "int8_tests": rows, "calls": counts}, indent=2))


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
