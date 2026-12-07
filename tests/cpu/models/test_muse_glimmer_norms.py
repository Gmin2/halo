"""Muse Glimmer's norms on torch's fused RMSNorm: the patch applies to both classes, keeps upstream's output and
gradients on norms and on a whole text model, and stays off under ``HALO_MUSE_GLIMMER_KERNELS=0``."""

import pytest
import torch
from peft.tuners.lora import layer as lora_layer
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models import kernel_warmups
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_norms
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

_CENTERED = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
_PLAIN = modeling_muse_glimmer.MuseGlimmerRMSNorm


@pytest.fixture(autouse=True)
def upstream_forwards():
    _CENTERED.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    _PLAIN.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    yield
    _CENTERED.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    _PLAIN.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextAttention.forward = muse_glimmer.UPSTREAM_ATTENTION_FORWARD


def _output_and_grad(module: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().clone().requires_grad_()
    out = module(x)
    torch.manual_seed(3)
    out.backward(torch.randn_like(out))
    return out.detach(), x.grad


def _both_paths(module: torch.nn.Module, x: torch.Tensor):
    expected = _output_and_grad(module, x)
    apply_muse_glimmer_patches()
    return expected, _output_and_grad(module, x)


@pytest.mark.parametrize("eps", [1e-5, 1e-8])
@pytest.mark.parametrize("rows", [1, 7, 333])
def test_centered_norm_is_bitwise_upstream(eps, rows):
    torch.manual_seed(0)
    norm = _CENTERED(96, eps=eps).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_(std=0.3)
    x = (torch.randn(1, rows, 96) * 3).to(torch.bfloat16)
    (out, grad), (patched_out, patched_grad) = _both_paths(norm, x)
    assert _CENTERED.forward is muse_glimmer._centered_rms_norm_forward
    assert patched_out.dtype == torch.bfloat16
    assert torch.equal(patched_out, out)
    assert torch.equal(patched_grad, grad)


@pytest.mark.parametrize("with_scale", [True, False])
def test_plain_norm_tracks_upstream(with_scale):
    torch.manual_seed(0)
    norm = _PLAIN(32, eps=1e-5, with_scale=with_scale).to(torch.bfloat16)
    if with_scale:
        with torch.no_grad():
            norm.weight.normal_(mean=1.0, std=0.3)
    x = torch.randn(2, 4, 9, 32).to(torch.bfloat16)
    (out, grad), (patched_out, patched_grad) = _both_paths(norm, x)
    assert _PLAIN.forward is muse_glimmer._rms_norm_forward
    # upstream takes torch.pow(ms, -0.5), the kernel rsqrt: equal after the bf16 cast up to one ulp
    torch.testing.assert_close(patched_out, out, rtol=8e-3, atol=0)
    torch.testing.assert_close(patched_grad, grad, rtol=1.6e-2, atol=1e-3)


def test_text_model_loss_and_grads_match_upstream():
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = modeling_muse_glimmer.MuseGlimmerTextModel(config).to(torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name:
                param.normal_(std=0.2)
    ids = torch.randint(0, config.vocab_size, (2, 13))

    def run() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        hidden = model(input_ids=ids).last_hidden_state
        loss = hidden.float().square().mean()
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}

    loss, grads = run()
    apply_muse_glimmer_patches()
    patched_loss, patched_grads = run()
    torch.testing.assert_close(patched_loss, loss, rtol=1e-3, atol=0)
    for name, grad in grads.items():
        torch.testing.assert_close(patched_grads[name], grad, rtol=5e-2, atol=5e-3, msg=name)


def test_the_warm_up_is_registered_and_inert_off_cuda(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_muse_glimmer_patches()
    assert warm_muse_glimmer_norms in kernel_warmups._warmups
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    warm_muse_glimmer_norms(modeling_muse_glimmer.MuseGlimmerTextModel(config))


def test_the_opt_out_keeps_upstream(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "0")
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_muse_glimmer_patches()
    assert kernel_warmups._warmups == []
    assert _CENTERED.forward is muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    assert _PLAIN.forward is muse_glimmer.UPSTREAM_RMS_NORM_FORWARD


def test_a_second_call_changes_nothing():
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()
    assert _CENTERED.forward is muse_glimmer._centered_rms_norm_forward
    assert _PLAIN.forward is muse_glimmer._rms_norm_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
