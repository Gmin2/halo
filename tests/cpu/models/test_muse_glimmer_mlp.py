"""The Muse Glimmer patches' MLP forward: installed with the norms, upstream's own forward off CUDA and for an
activation the fused combine does not compute, and off under ``HALO_MUSE_GLIMMER_KERNELS=0``."""

import pytest
import torch
from transformers.activations import ACT2FN
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models import kernel_warmups
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_mlp_kernel
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP


@pytest.fixture(autouse=True)
def upstream_forwards():
    yield
    _MLP.forward = muse_glimmer.UPSTREAM_MLP_FORWARD
    modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward = muse_glimmer.UPSTREAM_CAUSAL_LM_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextAttention.forward = muse_glimmer.UPSTREAM_ATTENTION_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    muse_glimmer.lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD


def _mlp() -> _MLP:
    torch.manual_seed(0)
    return _MLP(MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG))


def test_off_cuda_the_patched_forward_is_upstream(monkeypatch):
    mlp = _mlp()
    x = torch.randn(2, 5, mlp.hidden_size)
    expected = mlp(x)
    apply_muse_glimmer_patches()
    assert _MLP.forward is muse_glimmer._mlp_forward
    calls = []
    upstream = muse_glimmer.UPSTREAM_MLP_FORWARD
    monkeypatch.setattr(muse_glimmer, "UPSTREAM_MLP_FORWARD", lambda *a, **k: calls.append(1) or upstream(*a, **k))
    assert torch.equal(mlp(x), expected)
    assert calls == [1]


def test_the_combine_resolves_once_and_only_for_silu():
    mlp = _mlp()
    combine = muse_glimmer._glu_combine(mlp)
    assert combine is not None and combine.name == "silu"
    assert muse_glimmer._glu_combine(mlp) is combine
    other = _mlp()
    other.act_fn = ACT2FN["gelu"]  # exact GELU: the kernel hardcodes SiLU and tanh-GELU only
    assert muse_glimmer._glu_combine(other) is None


def test_the_warm_up_is_registered_and_inert_off_cuda(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_muse_glimmer_patches()
    assert warm_muse_glimmer_mlp_kernel in kernel_warmups._warmups
    warm_muse_glimmer_mlp_kernel(modeling_muse_glimmer.MuseGlimmerTextModel(
        MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    ))  # fmt: skip


def test_the_opt_out_keeps_upstream(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "0")
    apply_muse_glimmer_patches()
    assert _MLP.forward is muse_glimmer.UPSTREAM_MLP_FORWARD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
