#!/usr/bin/env python
"""The Muse Glimmer patches' one-addmm LoRA forward matches peft's on CUDA at the release's projection shapes and rank,
outputs and every gradient, at short and odd lengths, and keeps one [tokens, out] tensor fewer alive."""

import os

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import layer as lora_layer

from halo.models.families import muse_glimmer
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

# The addmm against peft's on one bf16 base; the fp8 base has its own test (test_frozen_fp8_linear.py).
os.environ["HALO_MUSE_GLIMMER_FP8_BASE"] = "0"
SHAPES = ((6656, 19968), (19968, 6656), (6656, 4096))
ROWS = (1, 7, 1023, 4097)


class _Proj(torch.nn.Module):
    def __init__(self, k: int, n: int):
        super().__init__()
        self.proj = torch.nn.Linear(k, n, bias=False)

    def forward(self, x):
        return self.proj(x)


def _model(k: int, n: int):
    # No dropout: an active one draws its mask in the fused path, which test_frozen_fp8_linear.py checks.
    model = get_peft_model(_Proj(k, n), LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, target_modules=["proj"]))
    model = model.cuda().to(torch.bfloat16)
    with torch.no_grad():
        model.base_model.model.proj.lora_B["default"].weight.normal_(std=0.02)
    return model


def _run(model, x: torch.Tensor, grad: torch.Tensor, fused: bool):
    forward = muse_glimmer._lora_linear_forward if fused else muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD
    lora_layer.Linear.forward = forward
    model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_()
    torch.manual_seed(1)
    out = model(x)
    out.backward(grad)
    layer = model.base_model.model.proj
    return out.detach(), x.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad


def test_matches_peft(k: int, n: int) -> None:
    model = _model(k, n)
    for rows in ROWS:
        x = torch.randn(1, rows, k, device="cuda", dtype=torch.bfloat16)
        grad = torch.randn(1, rows, n, device="cuda", dtype=torch.bfloat16)
        expected = _run(model, x, grad, fused=False)
        got = _run(model, x, grad, fused=True)
        errs = [max_abs_rel_err(new, old) for new, old in zip(got, expected, strict=True)]
        log(f"  {k}->{n} rows={rows}: out {errs[0]:.2e} dx {errs[1]:.2e} dA {errs[2]:.2e} dB {errs[3]:.2e}")
        assert all(err <= 2e-2 for err in errs), errs


def _peak(model, x: torch.Tensor, grad: torch.Tensor, fused: bool) -> int:
    _run(model, x, grad, fused)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _run(model, x, grad, fused)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def test_less_memory() -> None:
    model = _model(6656, 19968)
    x = torch.randn(1, 4096, 6656, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(1, 4096, 19968, device="cuda", dtype=torch.bfloat16)
    upstream, fused = _peak(model, x, grad, False), _peak(model, x, grad, True)
    log(f"  peak {upstream / 2**20:.0f} -> {fused / 2**20:.0f} MiB")
    # One [tokens, out] plane, short of it by the few MiB the caching allocator rounds the two peaks by.
    assert upstream - fused >= 4096 * 19968 * 2 - 4 * 2**20, (upstream, fused)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_lora", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.manual_seed(0)
    for k, n in SHAPES:
        record_check(checks, f"matches_peft[{k}->{n}]", lambda: test_matches_peft(k, n))
    record_check(checks, "less_memory", test_less_memory)
    lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD
    return {"checks": checks}


if __name__ == "__main__":
    run()
