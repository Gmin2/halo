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
def _kept(seed, offsets, drop_below):
    """An element survives dropout when the top 31 bits of its offset's Philox word are at least ``drop_below``
    (``p * 2^31``): an integer compare, so the forward and the backward's redraw agree bit for bit."""
    return (tl.randint(seed, offsets.to(tl.uint32)).to(tl.uint32) >> 1).to(tl.int32) >= drop_below


# The dropout mask is never stored: the backward draws it again from the seed and each element's flat offset.
@triton.jit(do_not_specialize=["stride", "seed", "drop_below"], do_not_specialize_on_alignment=["x_ptr"])
def _cast_rows_dropout_kernel(
    x_ptr, q_ptr, scale_ptr, y_ptr, stride, seed, drop_below, keep_scale, K: tl.constexpr, BLOCK: tl.constexpr
):
    """:func:`_cast_rows_kernel`'s two passes over row ``row``, the second also writing ``dropout(x)`` in ``x``'s
    dtype: kept by :func:`_kept` on the row-major offset, scaled by ``keep_scale``."""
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
        raw = tl.load(src + start + cols, mask=mask, other=0.0)
        v = raw.to(tl.float32)
        out = row * K + start + cols
        tl.store(q_ptr + out, tl.math.div_rn(v, scale).to(tl.float8e4nv), mask=mask)
        tl.store(y_ptr + out, tl.where(_kept(seed, out, drop_below), v * keep_scale, 0.0).to(raw.dtype), mask=mask)


@triton.jit(do_not_specialize=["stride", "seed", "drop_below"], do_not_specialize_on_alignment=["g_ptr"])
def _apply_dropout_kernel(g_ptr, out_ptr, stride, seed, drop_below, keep_scale, K: tl.constexpr, BLOCK: tl.constexpr):
    """:func:`_cast_rows_dropout_kernel`'s dropout applied to ``g``, its mask drawn again: the dropped input itself
    from ``x``, or the gradient through it."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < K
    raw = tl.load(g_ptr + row * stride + cols, mask=mask, other=0.0)
    out = tl.where(_kept(seed, row * K + cols, drop_below), raw.to(tl.float32) * keep_scale, 0.0)
    tl.store(out_ptr + row * K + cols, out.to(raw.dtype), mask=mask)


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


def _apply_dropout(t: torch.Tensor, seed: int, drop_below: int, keep_scale: float) -> torch.Tensor:
    rows, k = t.shape
    if t.stride(-1) != 1:
        t = t.contiguous()
    out = torch.empty(rows, k, dtype=t.dtype, device=t.device)
    if rows:
        grid = (rows, triton.cdiv(k, _DEQUANT_BLOCK))
        _apply_dropout_kernel[grid](t, out, t.stride(0), seed, drop_below, keep_scale, K=k, BLOCK=_DEQUANT_BLOCK)
    return out


class _DroppedLowRank(torch.autograd.Function):
    """``dropout(x) @ a.t()`` for a 2-D ``x`` whose rows are contiguous, saving ``x`` (one copy however many adapters
    read it) where an eager dropout saves each its own dropped copy; the backward draws the dropped input and the
    gradient's mask again. With ``cast``, the same pass also writes ``x``'s e4m3 rows and their scales. A ``rebuild``
    function saves its ``sources`` instead of ``x``, tensors another node saves anyway, and makes ``x`` from them in
    the backward, bit for bit as the forward did."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor, p: float, seed: int, cast: bool, rebuild, *sources):
        rows, k = x.shape
        # Under 2^31 for every p < 1, so the launcher always passes an i32 and no p compiles another binary.
        drop_below, keep_scale = int(p * 2**31), 1.0 / (1.0 - p)
        q = scale = None
        if cast:
            q = torch.empty(rows, k, dtype=E4M3, device=x.device)
            scale = torch.empty(rows, 1, dtype=torch.float32, device=x.device)
            dropped = torch.empty(rows, k, dtype=x.dtype, device=x.device)
            if rows:
                _cast_rows_dropout_kernel[(rows,)](
                    x, q, scale, dropped, x.stride(0), seed, drop_below, keep_scale, K=k, BLOCK=_CAST_BLOCK
                )
            ctx.mark_non_differentiable(q, scale)
        else:
            dropped = _apply_dropout(x, seed, drop_below, keep_scale)
        ctx.save_for_backward(a, *(sources if rebuild is not None else (x,)))
        ctx.rebuild, ctx.width = rebuild, k
        ctx.seed, ctx.drop_below, ctx.keep_scale = seed, drop_below, keep_scale
        return q, scale, dropped @ a.t()

    @staticmethod
    def backward(ctx, _q, _scale, grad: torch.Tensor):
        a, *saved = ctx.saved_tensors
        mask = (ctx.seed, ctx.drop_below, ctx.keep_scale)
        grad_x = grad_a = None
        if ctx.needs_input_grad[1]:
            if ctx.rebuild is None:
                x = saved[0]
            else:
                with torch.no_grad():
                    x = ctx.rebuild(*saved).reshape(-1, ctx.width)
            grad_a = grad.t() @ _apply_dropout(x, *mask)
        if ctx.needs_input_grad[0]:
            grad_x = _apply_dropout(grad @ a, *mask)
        return grad_x, grad_a, None, None, None, None, *(None,) * len(saved if ctx.rebuild is not None else ())


def _dequantize(weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if not weight.is_cuda:
        return _dequantize_eager(weight, scale, dtype)
    n, k = weight.shape
    out = torch.empty(n, k, dtype=dtype, device=weight.device)
    _dequantize_kernel[(n, triton.cdiv(k, _DEQUANT_BLOCK))](weight, scale, out, K=k, BLOCK=_DEQUANT_BLOCK)
    return out


def _scaled_rows_mm(x: torch.Tensor, weight_t: torch.Tensor, scale: torch.Tensor, cast=None) -> torch.Tensor:
    """``x @ weight_t`` for ``x`` cast a row at a time (or its ``cast``, already made) and an e4m3 ``weight_t``
    column-major, one fp32 scale a column; leading dims of ``x`` kept."""
    if cast is None:
        rows = x.reshape(-1, x.shape[-1])
        if rows.stride(-1) != 1:
            rows = rows.contiguous()
        cast = _cast_rows(rows)
    xq, x_scale = cast
    out = torch._scaled_mm(xq, weight_t, scale_a=x_scale, scale_b=scale, out_dtype=x.dtype)
    return out.reshape(*x.shape[:-1], weight_t.shape[1])


class _Fp8FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, weight_t, weight_t_scale, xq=None, x_scale=None) -> torch.Tensor:
        ctx.save_for_backward(weight, scale, weight_t, weight_t_scale)
        return _scaled_rows_mm(x, weight.t(), scale, None if xq is None else (xq, x_scale))

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,) * 7
        weight, scale, weight_t, weight_t_scale = ctx.saved_tensors
        if weight_t is None:
            return grad @ _dequantize(weight, scale, grad.dtype), *(None,) * 6
        # The gradient cast a row (token) at a time, as the forward casts its input.
        return _scaled_rows_mm(grad, weight_t.t(), weight_t_scale), *(None,) * 6


def _fp8_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        return F.linear(x, _dequantize_eager(self.weight, self.weight_scale, x.dtype))
    return _Fp8FrozenLinear.apply(x, self.weight, self.weight_scale, self.weight_t, self.weight_t_scale)


def fused_lora_dropout(
    base: nn.Module, x: torch.Tensor, a: torch.Tensor, p: float, rebuild=None, sources: tuple[torch.Tensor, ...] = ()
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(base(x), dropout(x) @ a.t())`` for a bf16 CUDA ``x`` and a LoRA down projection ``a``, the dropout's mask
    never stored and its input saved once. A base :func:`apply_fp8_weight` swapped takes its e4m3 cast from the
    dropout's pass. The seed comes from the CPU generator, whose state a checkpoint restores before its recompute,
    so the recompute drops the same elements. ``rebuild(*sources)`` recomputes ``x`` for the backward in place of
    saving it, for an ``x`` made from tensors already saved elsewhere."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    seed = int(torch.randint(2**31 - 1, ()))
    cast = isinstance(base, nn.Linear) and base.weight.dtype == E4M3
    xq, x_scale, hidden = _DroppedLowRank.apply(rows, a, p, seed, cast, rebuild, *sources)
    if cast:
        out = _Fp8FrozenLinear.apply(
            x, base.weight, base.weight_scale, base.weight_t, base.weight_t_scale, xq, x_scale
        )
    else:
        out = base(x)
    return out, hidden.view(*x.shape[:-1], a.shape[0])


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
    """Compiles the cast, the cast with dropout, the dropout alone and the dequantize for every ``(out, in)`` weight
    shape, so no step compiles one: a kernel keys on the width alone. The CPU generator the dropout seeds draw from is left as found."""
    rng = torch.get_rng_state()
    for out_features, in_features in sorted(shapes):
        rank = torch.zeros(16, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
        plain = nn.Linear(in_features, out_features, bias=False, device=device, dtype=torch.bfloat16)
        plain.weight.requires_grad_(False)
        linear = nn.Linear(in_features, out_features, bias=False, device=device, dtype=torch.bfloat16)
        linear.weight.requires_grad_(False)
        apply_fp8_weight(linear, fp8_backward)
        for rows in (16, 17):
            x = torch.zeros(rows, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
            linear(x).sum().backward()
            for base in (linear, plain):
                out, hidden = fused_lora_dropout(base, x, rank, 0.5)
                (out.float().sum() + hidden.float().sum()).backward()
    torch.set_rng_state(rng)
