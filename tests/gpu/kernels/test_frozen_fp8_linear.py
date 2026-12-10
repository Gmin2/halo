#!/usr/bin/env python
"""The frozen fp8 linear on CUDA at Muse Glimmer's widths: the forward stays within e4m3 rounding of bf16's at short,
odd and long lengths, the input gradient is the bf16 GEMM on the dequantized weight, the weight takes half the memory,
the forward runs faster than bf16's at 4k tokens, and the warm-up compiles every kernel a step runs."""

import torch
from torch import nn

from halo.kernels.lowp.frozen_fp8_linear import (
    E4M3,
    _cast_rows_kernel,
    _dequantize_kernel,
    apply_fp8_weight,
    supports_fp8_weight,
    warm_fp8_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SHAPES = {"q": (4096, 6656), "o": (6656, 4096), "gate": (19968, 6656), "down": (6656, 19968)}
ROWS = (1, 17, 4097)


def _linear(out_features: int, in_features: int) -> nn.Linear:
    torch.manual_seed(0)
    linear = nn.Linear(in_features, out_features, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        linear.weight.normal_(std=0.02)
    return linear.requires_grad_(False)


def _input(rows: int, in_features: int) -> torch.Tensor:
    x = torch.randn(1, rows, in_features, device="cuda", dtype=torch.bfloat16)
    x[:, ::97] *= 100  # Glimmer's attention-sink rows, some 100x the median norm
    return x


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_matches_bf16_within_e4m3(name: str, rows: int) -> None:
    out_features, in_features = SHAPES[name]
    linear = _linear(out_features, in_features)
    assert supports_fp8_weight(linear)
    x = _input(rows, in_features).requires_grad_()
    expected = linear(x)
    grad = torch.randn_like(expected)
    apply_fp8_weight(linear)
    dense = (linear.weight.float() * linear.weight_scale.t()).to(torch.bfloat16)
    out = linear(x)
    out.backward(grad)
    fwd = _rel(out, expected)
    bwd = _rel(x.grad, grad @ dense)
    log(f"  {name} rows={rows}: fwd err {fwd:.2e} vs bf16, input grad err {bwd:.2e} vs the dequantized GEMM")
    # Two e4m3 roundings (input and weight), each some 2-3% relative on a random row; per-row scales hold the sinks.
    assert fwd < 6e-2, fwd
    assert bwd < 1e-2, bwd
    assert linear.weight.grad is None


def test_half_the_weight_memory() -> None:
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    linear = _linear(*SHAPES["gate"])
    bf16 = torch.cuda.memory_allocated() - before
    apply_fp8_weight(linear)
    torch.cuda.synchronize()
    fp8 = torch.cuda.memory_allocated() - before
    log(f"  gate weight {bf16 / 2**20:.0f} -> {fp8 / 2**20:.0f} MiB")
    assert linear.weight.dtype == E4M3
    assert fp8 <= bf16 / 2 + 2**20, (bf16, fp8)


def _forward_ms(linear: nn.Linear, x: torch.Tensor) -> float:
    for _ in range(3):
        linear(x)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        linear(x)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 20


def test_faster_than_bf16_at_4k() -> None:
    linear = _linear(*SHAPES["gate"])
    x = _input(4096, SHAPES["gate"][1])
    bf16 = _forward_ms(linear, x)
    apply_fp8_weight(linear)
    fp8 = _forward_ms(linear, x)
    log(f"  gate forward at 4096 rows: bf16 {bf16:.3f} ms, fp8 with the cast {fp8:.3f} ms")
    assert fp8 < 0.85 * bf16, (bf16, fp8)


def _compiled() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in (_cast_rows_kernel, _dequantize_kernel))


def test_the_warm_up_leaves_nothing_to_compile() -> None:
    for kernel in (_cast_rows_kernel, _dequantize_kernel):
        kernel.device_caches.clear()
    shapes = set(SHAPES.values())
    warm_fp8_kernels(shapes, torch.device("cuda"))
    warmed = _compiled()
    for out_features, in_features in sorted(shapes):
        linear = _linear(out_features, in_features)
        apply_fp8_weight(linear)
        # A step's lengths, a one-row slice and a row view off the batch's start take the warmed binaries.
        batch = _input(1001, in_features)
        for x in (batch, batch[:, :1], batch[:, 3:], _input(4096, in_features)):
            linear(x.detach().requires_grad_()).sum().backward()
    assert _compiled() == warmed, (warmed, _compiled())


@gpu_test_main(exact_world_size=1, prefix="frozen_fp8_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    if torch.cuda.get_device_capability() < (8, 9):
        log("  no fp8 tensor cores on this GPU: nothing to check")
        return {"checks": checks}
    for name in SHAPES:
        for rows in ROWS:
            record_check(checks, f"matches_bf16[{name},{rows}]", lambda: test_matches_bf16_within_e4m3(name, rows))
    record_check(checks, "half_the_weight_memory", test_half_the_weight_memory)
    record_check(checks, "faster_than_bf16_at_4k", test_faster_than_bf16_at_4k)
    record_check(checks, "warm_up_leaves_nothing_to_compile", test_the_warm_up_leaves_nothing_to_compile)
    return {"checks": checks}


if __name__ == "__main__":
    run()
