"""The frozen fp8 linear's weight swap off CUDA: e4m3 rows whose per-row scale brings back the bf16 weight within one
e4m3 rounding, a forward through the dequantized weight, an input gradient and no weight gradient, and which linears
it refuses."""

import pytest
import torch
from torch import nn

from halo.kernels.lowp.frozen_fp8_linear import (
    E4M3,
    MIN_FP8_OUT_FEATURES,
    apply_fp8_weight,
    supports_fp8_shape,
    supports_fp8_weight,
)
from tests.common.numerics import max_abs_rel_err


def _linear(out_features=64, in_features=48, bias=False):
    torch.manual_seed(0)
    linear = nn.Linear(in_features, out_features, bias=bias).to(torch.bfloat16)
    with torch.no_grad():
        linear.weight[3] *= 100  # a row far above the rest keeps its own scale
    return linear.requires_grad_(False)


def test_the_swap_keeps_the_weight_within_one_e4m3_rounding():
    linear = _linear()
    bf16 = linear.weight.detach().float().clone()
    apply_fp8_weight(linear)
    assert linear.weight.dtype == E4M3 and not linear.weight.requires_grad
    assert linear.weight_scale.shape == (1, 64) and "weight_scale" not in linear.state_dict()
    restored = linear.weight.float() * linear.weight_scale.t()
    # e4m3 keeps 3 mantissa bits, half an ulp 1/16 of a normal value; below 2^-6 of the row's scale it is subnormal,
    # with an absolute step of 2^-9 of that scale.
    scale = bf16.abs().amax(dim=1, keepdim=True) / 448
    assert ((restored - bf16).abs() <= bf16.abs() / 16 + scale * 2**-10).all()
    assert restored[3].abs().max() > 50 * restored[4].abs().max()


def test_the_swap_is_idempotent():
    linear = _linear()
    apply_fp8_weight(linear)
    weight = linear.weight
    apply_fp8_weight(linear)
    assert linear.weight is weight


def test_off_cuda_the_forward_runs_the_dequantized_weight_and_grads_reach_the_input():
    linear = _linear()
    x = torch.randn(2, 5, 48).to(torch.bfloat16).requires_grad_()
    apply_fp8_weight(linear)
    dense = (linear.weight.float() * linear.weight_scale.t()).to(torch.bfloat16)
    out = linear(x)
    torch.testing.assert_close(out, x @ dense.t())
    out.float().sum().backward()
    assert x.grad is not None and linear.weight.grad is None
    torch.testing.assert_close(x.grad, torch.ones(2, 5, 64, dtype=torch.bfloat16) @ dense)


def test_the_fp8_forward_stays_near_bf16():
    linear = _linear()
    x = torch.randn(7, 48).to(torch.bfloat16)
    expected = linear(x)
    apply_fp8_weight(linear)
    assert max_abs_rel_err(linear(x), expected) < 0.1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda m: m.requires_grad_(True), "a trained weight"),
        (lambda m: m.to(torch.float32), "an fp32 weight"),
        (lambda m: None, "a CPU weight"),
    ],
)
def test_refuses(change, reason):
    linear = _linear(out_features=MIN_FP8_OUT_FEATURES)
    change(linear)
    assert not supports_fp8_weight(linear), reason


def test_refuses_a_bias_and_narrow_or_unaligned_shapes():
    assert not supports_fp8_weight(_linear(bias=True))
    assert supports_fp8_shape(MIN_FP8_OUT_FEATURES, 6656)
    assert not supports_fp8_shape(256, 6656)  # Glimmer's k and v run no faster in fp8
    assert not supports_fp8_shape(MIN_FP8_OUT_FEATURES + 8, 6656)
    assert not supports_fp8_shape(MIN_FP8_OUT_FEATURES, 6650)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
