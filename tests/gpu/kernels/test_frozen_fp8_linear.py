#!/usr/bin/env python
"""The frozen fp8 linear on CUDA at Muse Glimmer's widths: the forward and the input gradient, in fp8 or as a bf16 GEMM
on the dequantized weight, stay within e4m3 rounding of bf16's at short, odd and long lengths, the weights take half
or all of bf16's memory, both fp8 GEMMs beat bf16's at 4k tokens, and the warm-up compiles every kernel a step runs."""

import itertools

import torch
import torch.utils.checkpoint
from torch import nn

from halo.kernels.lowp.frozen_fp8_linear import (
    E4M3,
    _cast_rows_dropout_kernel,
    _cast_rows_kernel,
    _dequantize_kernel,
    _dropout_grad_kernel,
    apply_fp8_weight,
    fp8_linear_with_dropout,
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


def test_matches_bf16_within_e4m3(name: str, rows: int, fp8_backward: bool) -> None:
    out_features, in_features = SHAPES[name]
    linear = _linear(out_features, in_features)
    assert supports_fp8_weight(linear)
    x = _input(rows, in_features).requires_grad_()
    expected = linear(x)
    grad = torch.randn_like(expected)
    expected_dx = grad @ linear.weight
    apply_fp8_weight(linear, fp8_backward)
    dense = (linear.weight.float() * linear.weight_scale.t()).to(torch.bfloat16)
    out = linear(x)
    out.backward(grad)
    fwd = _rel(out, expected)
    bwd = _rel(x.grad, expected_dx)
    log(f"  {name} rows={rows} fp8_backward={fp8_backward}: fwd err {fwd:.2e}, input grad err {bwd:.2e} vs bf16")
    # Two e4m3 roundings (input and weight), each some 2-3% relative on a random row; per-row scales hold the sinks.
    assert fwd < 6e-2, fwd
    assert bwd < 6e-2, bwd
    if not fp8_backward:  # the bf16 GEMM on the dequantized weight, its only rounding the weight's
        assert _rel(x.grad, grad @ dense) < 1e-2
    assert linear.weight.grad is None


def test_the_weight_memory(fp8_backward: bool) -> None:
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    linear = _linear(*SHAPES["gate"])
    bf16 = torch.cuda.memory_allocated() - before
    apply_fp8_weight(linear, fp8_backward)
    torch.cuda.synchronize()
    fp8 = torch.cuda.memory_allocated() - before
    log(f"  gate weight, fp8_backward={fp8_backward}: {bf16 / 2**20:.0f} -> {fp8 / 2**20:.0f} MiB")
    assert linear.weight.dtype == E4M3
    # The transpose is a second e4m3 copy: bf16's bytes in all.
    assert fp8 <= (bf16 if fp8_backward else bf16 / 2) + 2**20, (bf16, fp8)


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


_KERNELS = (_cast_rows_kernel, _dequantize_kernel, _cast_rows_dropout_kernel, _dropout_grad_kernel)


def _compiled() -> dict[str, int]:
    device = torch.cuda.current_device()
    return {kernel.fn.__name__: len(kernel.device_caches[device][0]) for kernel in _KERNELS}


def test_dropout_shares_the_cast_and_redraws_its_mask(rows: int) -> None:
    p = 0.05
    linear = _linear(*SHAPES["gate"])
    apply_fp8_weight(linear)
    x = _input(rows, SHAPES["gate"][1]).requires_grad_()
    plain = linear(x).detach()
    rng = torch.get_rng_state()
    out, dropped = fp8_linear_with_dropout(linear, x, p)
    torch.set_rng_state(rng)
    _, again = fp8_linear_with_dropout(linear, x.detach(), p)
    # The base sees the undropped input through the same cast, so its output is the plain fp8 forward's.
    assert torch.equal(out, plain)
    assert torch.equal(dropped, again), "the same generator state must drop the same elements"
    kept = dropped != 0
    expected = (x.detach().float() * (1 / (1 - p))).to(torch.bfloat16)
    assert torch.equal(dropped[kept], expected[kept])
    if rows > 1000:
        share = 1 - kept.float().mean().item()
        log(f"  rows={rows}: dropped {share:.4f} of the elements at p={p}")
        assert abs(share - p) < 2e-3, share
    # Through the adapter's path alone, the gradient is the redrawn mask times 1 / (1 - p); the forward's mask shows
    # only where x is not zero.
    grad = torch.randn_like(dropped)
    (dropped * grad).sum().backward()
    seen = (x.detach() != 0) & (grad != 0)
    mismatched = (((x.grad != 0) != kept) & seen).sum().item()
    assert mismatched == 0, f"{mismatched} elements where the backward's mask is not the forward's"
    expected = torch.where(kept, grad.float() * (1 / (1 - p)), 0.0).to(torch.bfloat16)
    torch.testing.assert_close(x.grad[seen], expected[seen])


def test_dropout_under_a_checkpoint_matches_the_plain_run() -> None:
    linear = _linear(*SHAPES["gate"])
    apply_fp8_weight(linear)
    x = _input(1023, SHAPES["gate"][1])

    def branch(t):
        out, dropped = fp8_linear_with_dropout(linear, t, 0.1)
        return out.float().pow(2).sum() + dropped.float().pow(2).sum()

    grads = []
    for checkpointed in (False, True):
        torch.manual_seed(3)
        t = x.clone().requires_grad_()
        loss = torch.utils.checkpoint.checkpoint(branch, t, use_reentrant=False) if checkpointed else branch(t)
        loss.backward()
        grads.append(t.grad)
    assert torch.equal(grads[0], grads[1]), "the recompute must redraw the forward's mask"


def _backward_ms(linear: nn.Linear, x: torch.Tensor) -> float:
    out = linear(x)
    grad = torch.randn_like(out)

    def step():
        torch.autograd.grad(out, x, grad, retain_graph=True)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 20


def test_fp8_input_gradient_faster_than_bf16_at_4k() -> None:
    linear = _linear(*SHAPES["down"])
    x = _input(4096, SHAPES["down"][1]).requires_grad_()
    bf16 = _backward_ms(linear, x)
    apply_fp8_weight(linear, fp8_backward=True)
    fp8 = _backward_ms(linear, x)
    log(f"  down input gradient at 4096 rows: bf16 {bf16:.3f} ms, fp8 with the cast {fp8:.3f} ms")
    assert fp8 < 0.85 * bf16, (bf16, fp8)


def test_the_warm_up_leaves_nothing_to_compile() -> None:
    for kernel in _KERNELS:
        kernel.device_caches.clear()
    shapes = set(SHAPES.values())
    for fp8_backward in (False, True):
        warm_fp8_kernels(shapes, torch.device("cuda"), fp8_backward)
    warmed = _compiled()
    for (out_features, in_features), fp8_backward in itertools.product(sorted(shapes), (False, True)):
        linear = _linear(out_features, in_features)
        apply_fp8_weight(linear, fp8_backward)
        # A step's lengths, a one-row slice and a row view off the batch's start take the warmed binaries.
        batch = _input(1001, in_features)
        for x in (batch, batch[:, :1], batch[:, 3:], _input(4096, in_features)):
            linear(x.detach().requires_grad_()).sum().backward()
            out, dropped = fp8_linear_with_dropout(linear, x.detach().requires_grad_(), 0.05)
            (out.float().sum() + dropped.float().sum()).backward()
    assert _compiled() == warmed, (warmed, _compiled())


@gpu_test_main(exact_world_size=1, prefix="frozen_fp8_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    if torch.cuda.get_device_capability() < (8, 9):
        log("  no fp8 tensor cores on this GPU: nothing to check")
        return {"checks": checks}
    for name, rows, back in itertools.product(SHAPES, ROWS, (False, True)):
        record_check(checks, f"matches_bf16[{name},{rows},fp8_backward={back}]",
                     lambda: test_matches_bf16_within_e4m3(name, rows, back))  # fmt: skip
    for back in (False, True):
        record_check(checks, f"weight_memory[fp8_backward={back}]", lambda: test_the_weight_memory(back))
    for rows in ROWS:
        record_check(
            checks, f"dropout_shares_the_cast[{rows}]", lambda: test_dropout_shares_the_cast_and_redraws_its_mask(rows)
        )
    record_check(checks, "dropout_under_a_checkpoint", test_dropout_under_a_checkpoint_matches_the_plain_run)
    record_check(checks, "faster_than_bf16_at_4k", test_faster_than_bf16_at_4k)
    record_check(checks, "fp8_input_gradient_faster_than_bf16_at_4k", test_fp8_input_gradient_faster_than_bf16_at_4k)
    record_check(checks, "warm_up_leaves_nothing_to_compile", test_the_warm_up_leaves_nothing_to_compile)
    return {"checks": checks}


if __name__ == "__main__":
    run()
