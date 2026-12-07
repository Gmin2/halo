"""The Muse Glimmer patches' LoRA forward: one addmm for the up projection, scale and add, with peft's output and
gradients, peft's own forward for anything else, and off under ``HALO_MUSE_GLIMMER_KERNELS=0``."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import layer as lora_layer

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.numerics import max_abs_rel_err


@pytest.fixture(autouse=True)
def upstream_lora():
    lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD
    yield
    lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD


class _Proj(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(48, 40, bias=False)

    def forward(self, x):
        return self.proj(x)


def _model(dtype, alpha, dropout=0.1):
    torch.manual_seed(0)
    model = get_peft_model(_Proj(), LoraConfig(r=8, lora_alpha=alpha, lora_dropout=dropout, target_modules=["proj"]))
    with torch.no_grad():
        model.base_model.model.proj.lora_B["default"].weight.normal_(std=0.2)
    return model.to(dtype)


def _run(model, x):
    model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_()
    torch.manual_seed(1)
    out = model(x)
    torch.manual_seed(2)
    out.backward(torch.randn_like(out))
    layer = model.base_model.model.proj
    return out.detach(), x.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad


# One rounding where peft has three (matmul, scale, add): at a scale like 7/8, bf16 elements land an ulp apart.
@pytest.mark.parametrize(("dtype", "tol"), [(torch.float32, 1e-6), (torch.bfloat16, 1.6e-2)])
@pytest.mark.parametrize("alpha", [16, 7])
def test_fused_forward_matches_peft(dtype, tol, alpha):
    model = _model(dtype, alpha)
    x = torch.randn(2, 9, 48).to(dtype)
    expected = _run(model, x)
    apply_muse_glimmer_patches()
    assert lora_layer.Linear.forward is muse_glimmer._lora_linear_forward
    for got, want in zip(_run(model, x), expected, strict=True):
        assert got.dtype == want.dtype
        assert max_abs_rel_err(got, want) <= tol


def test_disabled_and_merged_adapters_take_peft(monkeypatch):
    model = _model(torch.float32, 16)
    x = torch.randn(1, 5, 48)
    apply_muse_glimmer_patches()
    calls = []
    peft_forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD

    def upstream(self, x, *args, **kwargs):
        calls.append(self)
        return peft_forward(self, x, *args, **kwargs)

    monkeypatch.setattr(muse_glimmer, "UPSTREAM_LORA_LINEAR_FORWARD", upstream)
    model.eval()
    with model.disable_adapter():
        model(x)
    assert len(calls) == 1
    model.base_model.model.proj.merge()
    model(x)
    assert len(calls) == 2


def test_the_opt_out_keeps_peft(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "0")
    apply_muse_glimmer_patches()
    assert lora_layer.Linear.forward is muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
