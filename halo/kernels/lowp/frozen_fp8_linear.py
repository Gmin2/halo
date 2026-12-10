"""A frozen bf16 ``nn.Linear`` swapped in place for e4m3: the weight kept once in float8 with one fp32 scale an output
row, the forward a rowwise-scaled ``torch._scaled_mm`` on the input cast a row at a time, the input gradient a bf16
GEMM on the weight dequantized for the call. The weight takes no gradient: it is the frozen base under LoRA. Half the
weight's memory; on an RTX PRO 6000 Muse Glimmer's base GEMMs forward run 1.6x bf16's at 1k tokens, 1.75x at 4k."""

import types

import torch
import torch.nn.functional as F
from torch import nn

E4M3 = torch.float8_e4m3fn
E4M3_MAX = torch.finfo(E4M3).max
_AMAX_FLOOR = 1e-12
# _scaled_mm needs both weight dims a multiple of 16; Glimmer's k and v projections (256 wide) run no faster in fp8.
_ALIGN = 16
MIN_FP8_OUT_FEATURES = 1024


def _cast_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = t.abs().amax(dim=-1, keepdim=True).float().clamp(min=_AMAX_FLOOR) / E4M3_MAX
    return (t.float() / scale).to(E4M3), scale


def _dequantize(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (weight.float() * scale.t()).to(dtype)


# One fused pass each; eager runs four kernels over fp32 copies, as slow as the GEMM it feeds.
_cast_rows_compiled = torch.compile(_cast_rows, dynamic=True)
_dequantize_compiled = torch.compile(_dequantize, dynamic=True)


class _Fp8FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        xq, x_scale = _cast_rows_compiled(rows)
        out = torch._scaled_mm(xq, weight.t(), scale_a=x_scale, scale_b=scale, out_dtype=x.dtype)
        ctx.save_for_backward(weight, scale)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        weight, scale = ctx.saved_tensors
        return grad @ _dequantize_compiled(weight, scale, grad.dtype), None, None


def _fp8_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        return F.linear(x, _dequantize(self.weight, self.weight_scale, x.dtype))
    return _Fp8FrozenLinear.apply(x, self.weight, self.weight_scale)


def supports_fp8_shape(out_features: int, in_features: int) -> bool:
    return out_features >= MIN_FP8_OUT_FEATURES and not out_features % _ALIGN and not in_features % _ALIGN


def supports_fp8_weight(linear: nn.Module) -> bool:
    """A plain frozen bf16 CUDA linear, no bias, wide enough to gain, on a GPU with fp8 tensor cores (sm_89 on)."""
    if type(linear) is not nn.Linear or linear.bias is not None:
        return False
    weight = linear.weight
    if (
        type(weight) is not nn.Parameter
        or weight.requires_grad
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
    ):
        return False
    return supports_fp8_shape(*weight.shape) and torch.cuda.get_device_capability(weight.device) >= (8, 9)


def apply_fp8_weight(linear: nn.Linear) -> None:
    """Replaces the weight with its e4m3 rows and a per-row scale, and the module's forward with the fp8 GEMM, so any
    caller of ``linear(x)`` takes it. Idempotent and one-way: the bf16 weight is freed."""
    if linear.weight.dtype == E4M3:
        return
    with torch.no_grad():
        weight, scale = _cast_rows(linear.weight)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    linear.register_buffer("weight_scale", scale.t().contiguous(), persistent=False)
    linear.forward = types.MethodType(_fp8_forward, linear)


def warm_fp8_kernels(shapes: set[tuple[int, int]], device: torch.device) -> None:
    """Compiles the cast and the dequantize for every ``(out, in)`` weight shape, at a row count divisible by 16 and
    one that is not, so no step compiles one."""
    for out_features, in_features in sorted(shapes):
        linear = nn.Linear(in_features, out_features, bias=False, device=device, dtype=torch.bfloat16)
        linear.weight.requires_grad_(False)
        apply_fp8_weight(linear)
        for rows in (16, 17):
            x = torch.zeros(rows, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
            linear(x).sum().backward()
