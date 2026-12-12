#!/usr/bin/env python
"""The frozen fp8 linear on CUDA at Muse Glimmer's widths: the forward and the input gradient, in fp8 or as a bf16 GEMM
on the dequantized weight, stay within e4m3 rounding of bf16's at short, odd and long lengths, the weights take half
or all of bf16's memory, both fp8 GEMMs beat bf16's at 4k tokens, the fused LoRA dropout matches an eager one and saves
a shared input once, and the warm-up compiles every kernel a step runs."""

import gc
import itertools

import torch
import torch.utils.checkpoint
from torch import nn

from halo.kernels.lowp.frozen_fp8_linear import (
    E4M3,
    _apply_dropout,
    _apply_dropout_kernel,
    _cast_rows_dropout_kernel,
    _cast_rows_kernel,
    _dequantize_kernel,
    apply_fp8_weight,
    fused_lora_dropout,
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
    # A swapped linear holds its bound forward, a cycle: an earlier check's weights freed mid-test would skew the count.
    gc.collect()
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


_KERNELS = (_cast_rows_kernel, _dequantize_kernel, _cast_rows_dropout_kernel, _apply_dropout_kernel)


def _compiled() -> dict[str, int]:
    device = torch.cuda.current_device()
    return {kernel.fn.__name__: len(kernel.device_caches[device][0]) for kernel in _KERNELS}


def _mask(x2d: torch.Tensor, p: float) -> torch.Tensor:
    """The fused path's keep mask for the next seed the CPU generator gives, scaled by 1 / (1 - p), in fp32."""
    rng = torch.get_rng_state()
    seed = int(torch.randint(2**31 - 1, ()))
    torch.set_rng_state(rng)
    ones = torch.ones_like(x2d)
    return (_apply_dropout(ones, seed, int(p * 2**31), 1 / (1 - p)) != 0).float() * (1 / (1 - p))


def test_fused_lora_dropout_matches_an_eager_dropout(rows: int, fp8: bool) -> None:
    p = 0.05
    base = _linear(*SHAPES["gate"])
    if fp8:
        apply_fp8_weight(base)
    k = SHAPES["gate"][1]
    x = _input(rows, k).requires_grad_()
    a = (torch.randn(64, k, device="cuda") * 0.02).to(torch.bfloat16).requires_grad_()
    plain = base(x).detach()
    mask = _mask(x.detach().reshape(-1, k), p).view(x.shape)
    out, hidden = fused_lora_dropout(base, x, a, p)
    # The base sees the undropped input (an fp8 base through the dropout pass's cast), as its plain forward does.
    assert torch.equal(out, plain)
    x_ref, a_ref = x.detach().clone().requires_grad_(), a.detach().clone().requires_grad_()
    hidden_ref = (x_ref.float() * mask).to(torch.bfloat16) @ a_ref.t()
    assert torch.equal(hidden, hidden_ref)
    if rows > 1000:
        share = (mask == 0).float().mean().item()
        log(f"  rows={rows} fp8={fp8}: dropped {share:.4f} of the elements at p={p}")
        assert abs(share - p) < 2e-3, share
    grad = torch.randn_like(hidden)
    hidden.backward(grad)
    hidden_ref.backward(grad)
    # The adapter's gradient from the redrawn input, the input's through the redrawn mask.
    assert torch.equal(a.grad, a_ref.grad)
    torch.testing.assert_close(x.grad, x_ref.grad)


def test_a_rebuilt_input_gives_the_saved_inputs_gradients() -> None:
    k, rows = SHAPES["gate"][1], 1023
    base = _linear(*SHAPES["gate"])
    apply_fp8_weight(base)
    adapter = (torch.randn(64, k, device="cuda") * 0.02).to(torch.bfloat16)
    factors = (_input(rows, k), torch.rand(1, rows, k, device="cuda", dtype=torch.bfloat16))
    grads = []
    for rebuilt in (False, True):
        torch.manual_seed(5)
        left, right = (f.clone().requires_grad_() for f in factors)
        a = adapter.clone().requires_grad_()
        x = left * right
        rebuild = (torch.mul, (left, right)) if rebuilt else (None, ())
        out, hidden = fused_lora_dropout(base, x, a, 0.05, *rebuild)
        (out.float().pow(2).sum() + hidden.float().pow(2).sum()).backward()
        grads.append((left.grad, right.grad, a.grad))
    for got, want in zip(grads[1], grads[0], strict=True):
        assert torch.equal(got, want)


def test_three_adapters_save_their_shared_input_once() -> None:
    k, rows = SHAPES["gate"][1], 4096
    x = _input(rows, k).requires_grad_()
    bases = [_linear(*SHAPES["q"]) for _ in range(3)]
    adapters = [(torch.randn(64, k, device="cuda") * 0.02).to(torch.bfloat16).requires_grad_() for _ in range(3)]

    def saved_bytes(fused: bool) -> int:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        outs = []
        for base, a in zip(bases, adapters, strict=True):
            if fused:
                outs.append(fused_lora_dropout(base, x, a, 0.05))
            else:
                outs.append((base(x), torch.nn.functional.dropout(x, 0.05) @ a.t()))
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated() - before
        del outs
        return held

    eager, fused = saved_bytes(False), saved_bytes(True)
    log(f"  three adapters on one [{rows}, {k}] input hold {eager / 2**20:.0f} -> {fused / 2**20:.0f} MiB")
    # Eager keeps three dropped copies and three masks; the fused path keeps x, which is already alive.
    assert fused <= eager - 3 * rows * k * 2, (eager, fused)


def test_dropout_under_a_checkpoint_matches_the_plain_run() -> None:
    linear = _linear(*SHAPES["gate"])
    apply_fp8_weight(linear)
    x = _input(1023, SHAPES["gate"][1])
    adapter = (torch.randn(64, SHAPES["gate"][1], device="cuda") * 0.02).to(torch.bfloat16)

    def branch(t):
        out, hidden = fused_lora_dropout(linear, t, adapter, 0.1)
        return out.float().pow(2).sum() + hidden.float().pow(2).sum()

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
            adapter = torch.zeros(16, in_features, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            out, hidden = fused_lora_dropout(linear, x.detach().requires_grad_(), adapter, 0.05)
            (out.float().sum() + hidden.float().sum()).backward()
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
    for rows, fp8 in itertools.product(ROWS, (True, False)):
        record_check(
            checks,
            f"fused_lora_dropout[{rows},fp8={fp8}]",
            lambda: test_fused_lora_dropout_matches_an_eager_dropout(rows, fp8),
        )
    record_check(checks, "shared_input_saved_once", test_three_adapters_save_their_shared_input_once)
    record_check(checks, "rebuilt_input", test_a_rebuilt_input_gives_the_saved_inputs_gradients)
    record_check(checks, "dropout_under_a_checkpoint", test_dropout_under_a_checkpoint_matches_the_plain_run)
    record_check(checks, "faster_than_bf16_at_4k", test_faster_than_bf16_at_4k)
    record_check(checks, "fp8_input_gradient_faster_than_bf16_at_4k", test_fp8_input_gradient_faster_than_bf16_at_4k)
    record_check(checks, "warm_up_leaves_nothing_to_compile", test_the_warm_up_leaves_nothing_to_compile)
    return {"checks": checks}


if __name__ == "__main__":
    run()
