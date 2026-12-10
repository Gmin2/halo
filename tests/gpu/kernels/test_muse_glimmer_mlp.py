#!/usr/bin/env python
"""Muse Glimmer's MLP with the fused SiLU-GLU combine matches upstream's eager forward and backward on CUDA at the
release's widths, at short and odd lengths, in fewer kernels and no more memory, and the warm-up compiles it."""

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_mlp_kernel
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

HIDDEN, INTERMEDIATE = 6656, 19968
ROWS = (1, 7, 1023, 4097)
_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP


def _set_upstream(upstream: bool) -> None:
    _MLP.forward = muse_glimmer.UPSTREAM_MLP_FORWARD
    if not upstream:
        apply_muse_glimmer_patches()


def _mlp() -> _MLP:
    config = MuseGlimmerTextConfig(
        **{**TINY_MUSE_GLIMMER_TEXT_CONFIG, "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE}
    )
    torch.manual_seed(0)
    mlp = _MLP(config).cuda().to(torch.bfloat16)
    with torch.no_grad():
        for linear in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            linear.weight.normal_(std=0.02)
    return mlp


def _fwd_bwd(mlp, x, grad):
    mlp.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_()
    out = mlp(x)
    out.backward(grad)
    grads = [x.grad] + [linear.weight.grad for linear in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)]
    return out.detach(), grads


def test_matches_upstream(rows: int) -> None:
    mlp = _mlp()
    x = torch.randn(1, rows, HIDDEN, device="cuda").to(torch.bfloat16)
    grad = torch.randn_like(x)
    _set_upstream(True)
    out, grads = _fwd_bwd(mlp, x, grad)
    _set_upstream(False)
    patched_out, patched_grads = _fwd_bwd(mlp, x, grad)
    fwd = max_abs_rel_err(patched_out, out)
    bwd = max(max_abs_rel_err(a, b) for a, b in zip(patched_grads, grads, strict=True))
    log(f"  rows={rows}: fwd err {fwd:.2e}, worst grad err {bwd:.2e}")
    # One rounding of the combine where upstream rounds the activation and the product apart.
    assert fwd <= 1.6e-2 and bwd <= 2.4e-2, (fwd, bwd)


def _kernels_and_peak(mlp, x) -> tuple[int, int]:
    grad = torch.randn_like(x)
    _fwd_bwd(mlp, x, grad)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _fwd_bwd(mlp, x, grad)
        torch.cuda.synchronize()
    kernels = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    return kernels, torch.cuda.max_memory_allocated() - base


def test_fewer_kernels_and_less_memory() -> None:
    mlp = _mlp()
    x = torch.randn(1, 4096, HIDDEN, device="cuda").to(torch.bfloat16)
    _set_upstream(True)
    upstream_kernels, upstream_peak = _kernels_and_peak(mlp, x)
    _set_upstream(False)
    kernels, peak = _kernels_and_peak(mlp, x)
    log(f"  kernels {upstream_kernels} -> {kernels}, peak {upstream_peak / 2**20:.0f} -> {peak / 2**20:.0f} MiB")
    assert kernels < upstream_kernels, (upstream_kernels, kernels)
    # Upstream also saves the activation's output, a [tokens, intermediate] bf16 plane the fused combine recomputes;
    # the caching allocator rounds the saving by up to a block (2 MiB).
    assert peak <= upstream_peak - 4096 * INTERMEDIATE * 2 + 2 * 2**20, (upstream_peak, peak)


def test_warm_up_runs_on_a_model() -> None:
    _set_upstream(False)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    model = modeling_muse_glimmer.MuseGlimmerTextModel(config).cuda().to(torch.bfloat16)
    warm_muse_glimmer_mlp_kernel(model)
    ids = torch.randint(0, config.vocab_size, (1, 11), device="cuda")
    model(input_ids=ids).last_hidden_state.float().sum().backward()


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_mlp", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for rows in ROWS:
        record_check(checks, f"matches_upstream[{rows}]", lambda: test_matches_upstream(rows))
    record_check(checks, "fewer_kernels_and_less_memory", test_fewer_kernels_and_less_memory)
    record_check(checks, "warm_up_runs_on_a_model", test_warm_up_runs_on_a_model)
    _set_upstream(True)
    return {"checks": checks}


if __name__ == "__main__":
    run()
