#!/usr/bin/env python
"""Muse Glimmer's one-kernel norms match upstream's eager forward and backward on CUDA, at the release's widths and at
short and odd lengths, in fewer kernels and no more memory, and the load-time warm-up compiles them on a model."""

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_norms
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

HIDDEN, HEADS, HEAD_DIM = 6656, 32, 128
ROWS = (1, 7, 1023, 4097)
_CENTERED = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
_PLAIN = modeling_muse_glimmer.MuseGlimmerRMSNorm


def _set_upstream(upstream: bool) -> None:
    _CENTERED.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    _PLAIN.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    if not upstream:
        apply_muse_glimmer_patches()


def _fwd_bwd(module: torch.nn.Module, x: torch.Tensor, grad: torch.Tensor):
    x = x.detach().clone().requires_grad_()
    out = module(x)
    out.backward(grad)
    return out.detach(), x.grad


def _compare(module: torch.nn.Module, x: torch.Tensor, label: str, fwd_tol: float, bwd_tol: float) -> None:
    grad = torch.randn_like(x)
    _set_upstream(True)
    out, dx = _fwd_bwd(module, x, grad)
    _set_upstream(False)
    patched_out, patched_dx = _fwd_bwd(module, x, grad)
    fwd, bwd = max_abs_rel_err(patched_out, out), max_abs_rel_err(patched_dx, dx)
    same = (patched_out == out).float().mean().item()
    log(f"  {label}: fwd err {fwd:.2e} (bitwise {same:.4f}), bwd err {bwd:.2e}")
    assert patched_out.dtype == out.dtype == x.dtype
    assert fwd <= fwd_tol and bwd <= bwd_tol, (fwd, bwd)


def test_centered_norm_matches_upstream(rows: int, eps: float) -> None:
    norm = _CENTERED(HIDDEN, eps=eps).cuda().to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_(std=0.3)
    x = (torch.randn(1, rows, HIDDEN, device="cuda") * 3).to(torch.bfloat16)
    _compare(norm, x, f"centered rows={rows} eps={eps}", 8e-3, 1.6e-2)


def test_qk_norm_matches_upstream(rows: int) -> None:
    norm = _PLAIN(eps=1e-5, with_scale=False).cuda()
    x = torch.randn(1, rows, HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
    _compare(norm, x, f"qk rows={rows}", 8e-3, 1.6e-2)


def test_final_norm_matches_upstream(rows: int) -> None:
    norm = _PLAIN(HIDDEN, eps=1e-5).cuda().to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_(mean=1.0, std=0.3)
    x = torch.randn(1, rows, HIDDEN, device="cuda").to(torch.bfloat16)
    _compare(norm, x, f"final rows={rows}", 8e-3, 1.6e-2)


def _kernels_and_peak(module: torch.nn.Module, x: torch.Tensor) -> tuple[int, int]:
    grad = torch.randn_like(x)
    _fwd_bwd(module, x, grad)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _fwd_bwd(module, x, grad)
        torch.cuda.synchronize()
    kernels = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    return kernels, torch.cuda.max_memory_allocated() - base


def test_fewer_kernels_and_no_more_memory() -> None:
    norm = _CENTERED(HIDDEN, eps=1e-5).cuda().to(torch.bfloat16)
    x = torch.randn(1, 4096, HIDDEN, device="cuda").to(torch.bfloat16)
    _set_upstream(True)
    upstream_kernels, upstream_peak = _kernels_and_peak(norm, x)
    _set_upstream(False)
    kernels, peak = _kernels_and_peak(norm, x)
    log(f"  kernels {upstream_kernels} -> {kernels}, peak {upstream_peak / 2**20:.0f} -> {peak / 2**20:.0f} MiB")
    assert kernels < upstream_kernels / 2, (upstream_kernels, kernels)
    assert peak <= upstream_peak, (upstream_peak, peak)


def test_warm_up_runs_on_a_model() -> None:
    _set_upstream(False)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    model = modeling_muse_glimmer.MuseGlimmerTextModel(config).cuda().to(torch.bfloat16)
    warm_muse_glimmer_norms(model)
    ids = torch.randint(0, config.vocab_size, (1, 11), device="cuda")
    model(input_ids=ids).last_hidden_state.float().sum().backward()


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_norms", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.manual_seed(0)
    for rows in ROWS:
        for eps in (1e-5, 1e-8):
            record_check(checks, f"centered[{rows},{eps}]", lambda: test_centered_norm_matches_upstream(rows, eps))
        record_check(checks, f"qk[{rows}]", lambda: test_qk_norm_matches_upstream(rows))
        record_check(checks, f"final[{rows}]", lambda: test_final_norm_matches_upstream(rows))
    record_check(checks, "fewer_kernels_and_no_more_memory", test_fewer_kernels_and_no_more_memory)
    record_check(checks, "warm_up_runs_on_a_model", test_warm_up_runs_on_a_model)
    _set_upstream(True)
    return {"checks": checks}


if __name__ == "__main__":
    run()
