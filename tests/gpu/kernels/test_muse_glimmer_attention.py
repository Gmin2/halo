#!/usr/bin/env python
"""Muse Glimmer's fused q/k norm, scale and rotary kernel matches upstream's eager ops forward and backward on CUDA, at
the release's head counts, at short and odd lengths and on attention-sink rows far above the median norm; the patched
attention matches upstream's in output and gradients, in fewer kernels and less memory, and the warm-up runs."""

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels.qk_norm_rope import qk_norm_rope
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_qk_kernel
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

HEADS, KV_HEADS, HEAD_DIM, QK_SCALE = 32, 2, 128, 3.87
TOKENS = (1, 7, 1023, 4097)
_ATTENTION = modeling_muse_glimmer.MuseGlimmerTextAttention
_CONFIG = MuseGlimmerTextConfig(**{**TINY_MUSE_GLIMMER_TEXT_CONFIG, "head_dim": HEAD_DIM})


def _rotary(tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.zeros(1, tokens, 1, device="cuda", dtype=torch.bfloat16)
    rotary = modeling_muse_glimmer.MuseGlimmerTextRotaryEmbedding(_CONFIG).cuda()
    return rotary(x, torch.arange(tokens, device="cuda")[None])


def _upstream_qk(x: torch.Tensor, cos, sin, scale: float) -> torch.Tensor:
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
    y = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD(norm, x.transpose(1, 2)) * scale
    if cos is not None:
        y, _ = modeling_muse_glimmer.apply_rotary_pos_emb(y, y, cos, sin)
    return y.transpose(1, 2)


def _fwd_bwd(fn, x: torch.Tensor, grad: torch.Tensor):
    x = x.detach().clone().requires_grad_()
    out = fn(x)
    out.backward(grad)
    return out.detach(), x.grad


def test_kernel_matches_upstream(tokens: int, heads: int, scale: float, rope: bool, sinks: bool) -> None:
    x = torch.randn(1, tokens, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 3
    if sinks:
        x[:, ::97] *= 100
    cos, sin = _rotary(tokens) if rope else (None, None)
    grad = torch.randn_like(x)
    out, dx = _fwd_bwd(lambda t: _upstream_qk(t, cos, sin, scale), x, grad)
    fused_out, fused_dx = _fwd_bwd(lambda t: qk_norm_rope(t, cos, sin, 1e-5, scale), x, grad)
    fwd, bwd = max_abs_rel_err(fused_out, out), max_abs_rel_err(fused_dx, dx)
    log(f"  tokens={tokens} heads={heads} rope={rope} sinks={sinks}: fwd err {fwd:.2e}, bwd err {bwd:.2e}")
    assert fused_out.dtype == fused_dx.dtype == x.dtype
    assert fwd <= 1.6e-2 and bwd <= 3e-2, (fwd, bwd)


def _set_upstream(upstream: bool) -> None:
    _ATTENTION.forward = muse_glimmer.UPSTREAM_ATTENTION_FORWARD
    if not upstream:
        apply_muse_glimmer_patches()


def test_attention_matches_upstream(tokens: int) -> None:
    config = MuseGlimmerTextConfig(**_CONFIG.to_dict())
    config._attn_implementation = "sdpa"
    attention = _ATTENTION(config, 0).cuda().to(torch.bfloat16)
    hidden = torch.randn(1, tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    position_embeddings = _rotary(tokens)
    grad = torch.randn_like(hidden)
    results = []
    for upstream in (True, False):
        _set_upstream(upstream)
        attention.zero_grad(set_to_none=True)
        out, dh = _fwd_bwd(lambda t: attention(t, position_embeddings=position_embeddings)[0], hidden, grad)
        results.append((out, dh, attention.q_proj.weight.grad, attention.k_proj.weight.grad))
    assert _ATTENTION.forward is muse_glimmer._attention_forward
    errs = [max_abs_rel_err(new, old) for new, old in zip(results[1], results[0], strict=True)]
    log(f"  attention tokens={tokens}: out {errs[0]:.2e} dh {errs[1]:.2e} dWq {errs[2]:.2e} dWk {errs[3]:.2e}")
    assert all(err <= 3e-2 for err in errs), errs


def _kernels_and_peak(fn, x: torch.Tensor) -> tuple[int, int]:
    grad = torch.randn_like(x)
    _fwd_bwd(fn, x, grad)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _fwd_bwd(fn, x, grad)
        torch.cuda.synchronize()
    kernels = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    return kernels, torch.cuda.max_memory_allocated() - base


def test_fewer_kernels_and_less_memory() -> None:
    x = torch.randn(1, 4096, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    cos, sin = _rotary(4096)
    upstream_kernels, upstream_peak = _kernels_and_peak(lambda t: _upstream_qk(t, cos, sin, QK_SCALE), x)
    kernels, peak = _kernels_and_peak(lambda t: qk_norm_rope(t, cos, sin, 1e-5, QK_SCALE), x)
    log(f"  kernels {upstream_kernels} -> {kernels}, peak {upstream_peak / 2**20:.0f} -> {peak / 2**20:.0f} MiB")
    assert kernels < upstream_kernels / 4, (upstream_kernels, kernels)
    assert peak < upstream_peak, (upstream_peak, peak)


def test_warm_up_runs_on_a_model() -> None:
    _set_upstream(False)
    model = modeling_muse_glimmer.MuseGlimmerTextModel(_CONFIG).cuda().to(torch.bfloat16)
    warm_muse_glimmer_qk_kernel(model)
    ids = torch.randint(0, _CONFIG.vocab_size, (1, 11), device="cuda")
    model(input_ids=ids).last_hidden_state.float().sum().backward()


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_attention", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.manual_seed(0)
    for tokens in TOKENS:
        for heads, scale in ((HEADS, QK_SCALE), (KV_HEADS, 1.0)):
            record_check(
                checks,
                f"kernel[{tokens},{heads}]",
                lambda: test_kernel_matches_upstream(tokens, heads, scale, True, False),
            )
    record_check(checks, "kernel_no_rope", lambda: test_kernel_matches_upstream(333, HEADS, QK_SCALE, False, False))
    record_check(checks, "kernel_sink_rows", lambda: test_kernel_matches_upstream(4097, HEADS, QK_SCALE, True, True))
    for tokens in (5, 1000):
        record_check(checks, f"attention[{tokens}]", lambda: test_attention_matches_upstream(tokens))
    record_check(checks, "fewer_kernels_and_less_memory", test_fewer_kernels_and_less_memory)
    record_check(checks, "warm_up_runs_on_a_model", test_warm_up_runs_on_a_model)
    _set_upstream(True)
    return {"checks": checks}


if __name__ == "__main__":
    run()
