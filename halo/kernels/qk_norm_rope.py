"""A weightless per-head RMS norm, a scale and the rotate-half rotary embedding in one Triton pass, forward and backward,
for ``[tokens, heads, head_dim]`` query or key heads. Math in fp32 with one rounding to the input's dtype;
the backward reads the input and the per-row rstd only. No atomics, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Head rows one program normalizes.
_ROWS = 16


@triton.jit
def _fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr, rows, heads, eps, scale,
    HALF: tl.constexpr, ROPE: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, HALF)
    in_row = row < rows
    mask = in_row[:, None]
    lo = row[:, None] * (2 * HALF) + col[None, :]
    x1 = tl.load(x_ptr + lo, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + lo + HALF, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt((tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF) + eps)
    tl.store(rstd_ptr + row, rstd, mask=in_row)
    a1 = x1 * (rstd * scale)[:, None]
    a2 = x2 * (rstd * scale)[:, None]
    if ROPE:
        tok = (row // heads)[:, None] * (2 * HALF) + col[None, :]
        c1 = tl.load(cos_ptr + tok, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + tok + HALF, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + tok, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + tok + HALF, mask=mask, other=0.0).to(tl.float32)
        a1, a2 = a1 * c1 - a2 * s1, a2 * c2 + a1 * s2
    tl.store(out_ptr + lo, a1.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + lo + HALF, a2.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd_kernel(
    grad_ptr, x_ptr, cos_ptr, sin_ptr, rstd_ptr, dx_ptr, rows, heads, scale,
    HALF: tl.constexpr, ROPE: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # The rotation's transpose takes the gradient back to the scaled norm's output a = s * r * x; then, with n = r * x,
    # dx = r * (s * da - n * mean(s * da * n)).
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, HALF)
    in_row = row < rows
    mask = in_row[:, None]
    lo = row[:, None] * (2 * HALF) + col[None, :]
    g1 = tl.load(grad_ptr + lo, mask=mask, other=0.0).to(tl.float32)
    g2 = tl.load(grad_ptr + lo + HALF, mask=mask, other=0.0).to(tl.float32)
    if ROPE:
        tok = (row // heads)[:, None] * (2 * HALF) + col[None, :]
        c1 = tl.load(cos_ptr + tok, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + tok + HALF, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + tok, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + tok + HALF, mask=mask, other=0.0).to(tl.float32)
        g1, g2 = g1 * c1 + g2 * s2, g2 * c2 - g1 * s1
    rstd = tl.load(rstd_ptr + row, mask=in_row, other=0.0)
    n1 = tl.load(x_ptr + lo, mask=mask, other=0.0).to(tl.float32) * rstd[:, None]
    n2 = tl.load(x_ptr + lo + HALF, mask=mask, other=0.0).to(tl.float32) * rstd[:, None]
    g1 = g1 * scale
    g2 = g2 * scale
    dot = (tl.sum(g1 * n1, axis=1) + tl.sum(g2 * n2, axis=1)) / (2 * HALF)
    tl.store(dx_ptr + lo, (rstd[:, None] * (g1 - n1 * dot[:, None])).to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dx_ptr + lo + HALF, (rstd[:, None] * (g2 - n2 * dot[:, None])).to(dx_ptr.dtype.element_ty), mask=mask)


def _launch(kernel, rows: int, *args, half: int, rope: bool) -> None:
    kernel[(triton.cdiv(rows, _ROWS),)](*args, HALF=half, ROPE=rope, ROWS=_ROWS)


class _QkNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, eps: float, scale: float):
        heads, head_dim = x.shape[-2], x.shape[-1]
        x = x.contiguous()
        rows = x.numel() // head_dim
        rope = cos is not None
        if rope:
            cos, sin = cos.contiguous(), sin.contiguous()
        out = torch.empty_like(x)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _launch(_fwd_kernel, rows, x, cos, sin, out, rstd, rows, heads, eps, scale, half=head_dim // 2, rope=rope)
        ctx.save_for_backward(x, cos, sin, rstd)
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, cos, sin, rstd = ctx.saved_tensors
        heads, head_dim = x.shape[-2], x.shape[-1]
        dx = torch.empty_like(x)
        _launch(
            _bwd_kernel, rstd.numel(), grad_out.contiguous(), x, cos, sin, rstd, dx, rstd.numel(), heads, ctx.scale,
            half=head_dim // 2, rope=cos is not None,
        )  # fmt: skip
        return dx, None, None, None, None


def supports_qk_norm_rope(
    hidden: torch.Tensor, head_dim: int, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> bool:
    """Whether heads projected from a CUDA ``[..., tokens, hidden]`` ``hidden``, in its dtype, take the kernel: a
    power-of-two head_dim of 16 or more, and rotary tables, when given, of ``[..., tokens, head_dim]`` in that dtype
    that take no gradient. Asked before the projections, so a caller that falls back computes them once."""
    if not hidden.is_cuda or head_dim < 16 or head_dim & (head_dim - 1):
        return False
    if cos is None:
        return sin is None
    shape = (*hidden.shape[:-1], head_dim)
    return all(
        t is not None and t.shape == shape and t.dtype == hidden.dtype and not t.requires_grad for t in (cos, sin)
    )


def qk_norm_rope(
    x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None, eps: float, scale: float = 1.0
) -> torch.Tensor:
    """``rope(x * rsqrt(mean(x²) + eps) * scale)`` per head of a ``[..., tokens, heads, head_dim]`` ``x``, with the
    rotate-half embedding of ``[..., tokens, head_dim]`` ``cos``/``sin`` broadcast over heads, or no rotation when they
    are ``None``; :func:`supports_qk_norm_rope` says which inputs it takes."""
    return _QkNormRope.apply(x, cos, sin, eps, scale)
