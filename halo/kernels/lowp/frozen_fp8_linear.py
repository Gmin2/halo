"""A frozen bf16 ``nn.Linear`` swapped in place for e4m3: the weight kept in float8 with one fp32 scale an output row
(and its transpose, one scale an input column, for an fp8 input gradient), each GEMM a rowwise-scaled
``torch._scaled_mm`` on its left operand cast a row at a time by one Triton kernel; without the transpose the input
gradient is a bf16 GEMM on the weight dequantized for the call. The weight, the frozen base under LoRA, takes no
gradient."""

import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from halo.kernels.lowp.fake_quant_triton import mul_rn

E4M3 = torch.float8_e4m3fn
E4M3_MAX = torch.finfo(E4M3).max
_AMAX_FLOOR = 1e-12
# _scaled_mm needs both weight dims a multiple of 16; Glimmer's k and v projections (256 wide) run no faster in fp8.
_ALIGN = 16
MIN_FP8_OUT_FEATURES = 1024
_CAST_BLOCK = 1024
_DEQUANT_BLOCK = 1024
# A kernel reads a module-level value only as a constexpr.
_E4M3_MAX = tl.constexpr(E4M3_MAX)
_AMAX_FLOOR_C = tl.constexpr(_AMAX_FLOOR)


def _cast_rows_eager(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = t.abs().amax(dim=-1, keepdim=True).float().clamp(min=_AMAX_FLOOR) / E4M3_MAX
    return (t.float() / scale).to(E4M3), scale


def _dequantize_eager(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (weight.float() * scale.t()).to(dtype)


# One binary per width: a view's row stride or offset (a one-row slice, a sliced batch) compiles no other.
@triton.jit(do_not_specialize=["stride"], do_not_specialize_on_alignment=["x_ptr"])
def _cast_rows_kernel(x_ptr, q_ptr, scale_ptr, stride, K: tl.constexpr, BLOCK: tl.constexpr):
    """Row ``row``: its amax, one pass, then every element over ``amax / 448`` to e4m3, a second pass the L2 holds."""
    row = tl.program_id(0).to(tl.int64)
    src = x_ptr + row * stride
    cols = tl.arange(0, BLOCK)
    amax = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, K, BLOCK):
        v = tl.load(src + start + cols, mask=start + cols < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(v))
    scale = tl.math.div_rn(tl.maximum(tl.max(amax, 0), _AMAX_FLOOR_C), _E4M3_MAX)
    tl.store(scale_ptr + row, scale)
    for start in tl.range(0, K, BLOCK):
        mask = start + cols < K
        v = tl.load(src + start + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(q_ptr + row * K + start + cols, tl.math.div_rn(v, scale).to(tl.float8e4nv), mask=mask)


@triton.jit
def _dequantize_kernel(w_ptr, scale_ptr, out_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < K
    w = tl.load(w_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    out = mul_rn(w, tl.load(scale_ptr + row))
    tl.store(out_ptr + row * K + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def _cast_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(e4m3 [rows, K], fp32 scale [rows, 1])`` of a 2-D ``t`` whose rows are contiguous."""
    if not t.is_cuda:
        return _cast_rows_eager(t)
    rows, k = t.shape
    q = torch.empty(rows, k, dtype=E4M3, device=t.device)
    scale = torch.empty(rows, 1, dtype=torch.float32, device=t.device)
    if rows:
        _cast_rows_kernel[(rows,)](t, q, scale, t.stride(0), K=k, BLOCK=_CAST_BLOCK)
    return q, scale


def _dequantize(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if not weight.is_cuda:
        return _dequantize_eager(weight, scale, dtype)
    n, k = weight.shape
    out = torch.empty(n, k, dtype=dtype, device=weight.device)
    _dequantize_kernel[(n, triton.cdiv(k, _DEQUANT_BLOCK))](weight, scale, out, K=k, BLOCK=_DEQUANT_BLOCK)
    return out


def _scaled_rows_mm(x: torch.Tensor, weight_t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x @ weight_t`` for ``x`` cast a row at a time and an e4m3 ``weight_t`` column-major, one fp32 scale a column;
    leading dims of ``x`` kept."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    xq, x_scale = _cast_rows(rows)
    out = torch._scaled_mm(xq, weight_t, scale_a=x_scale, scale_b=scale, out_dtype=x.dtype)
    return out.reshape(*x.shape[:-1], weight_t.shape[1])


class _Fp8FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, weight_t, weight_t_scale) -> torch.Tensor:
        ctx.save_for_backward(weight, scale, weight_t, weight_t_scale)
        return _scaled_rows_mm(x, weight.t(), scale)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        weight, scale, weight_t, weight_t_scale = ctx.saved_tensors
        if weight_t is None:
            return grad @ _dequantize(weight, scale, grad.dtype), None, None, None, None
        # The gradient cast a row (token) at a time, as the forward casts its input.
        return _scaled_rows_mm(grad, weight_t.t(), weight_t_scale), None, None, None, None


def _fp8_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        return F.linear(x, _dequantize_eager(self.weight, self.weight_scale, x.dtype))
    return _Fp8FrozenLinear.apply(x, self.weight, self.weight_scale, self.weight_t, self.weight_t_scale)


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


def apply_fp8_weight(linear: nn.Linear, fp8_backward: bool = True) -> None:
    """Replaces the weight with its e4m3 rows and a per-row scale, and the module's forward with the fp8 GEMM, so any
    caller of ``linear(x)`` takes it. ``fp8_backward`` also keeps the weight's transpose in e4m3, one scale an input
    column, for an fp8 input gradient: the weights then take bf16's memory, not half. Idempotent and one-way: the
    bf16 weight is freed."""
    if linear.weight.dtype == E4M3:
        return
    with torch.no_grad():
        weight, scale = _cast_rows(linear.weight)
        weight_t, weight_t_scale = _cast_rows(linear.weight.t().contiguous()) if fp8_backward else (None, None)
    linear.weight = nn.Parameter(weight, requires_grad=False)
    linear.register_buffer("weight_scale", scale.t().contiguous(), persistent=False)
    linear.register_buffer("weight_t", weight_t, persistent=False)
    linear.register_buffer(
        "weight_t_scale", None if weight_t_scale is None else weight_t_scale.t().contiguous(), persistent=False
    )
    linear.forward = types.MethodType(_fp8_forward, linear)


def warm_fp8_kernels(shapes: set[tuple[int, int]], device: torch.device, fp8_backward: bool = True) -> None:
    """Compiles the cast and the dequantize for every ``(out, in)`` weight shape, so no step compiles one: a kernel
    keys on the width alone."""
    for out_features, in_features in sorted(shapes):
        linear = nn.Linear(in_features, out_features, bias=False, device=device, dtype=torch.bfloat16)
        linear.weight.requires_grad_(False)
        apply_fp8_weight(linear, fp8_backward)
        for rows in (16, 17):
            x = torch.zeros(rows, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
            linear(x).sum().backward()
