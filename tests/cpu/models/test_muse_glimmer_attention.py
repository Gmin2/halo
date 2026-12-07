"""The Muse Glimmer patches' attention forward: installed with the norms, upstream's own forward wherever the fused q/k
kernel does not apply (off CUDA, a cache, a weighted q/k norm), and off under ``HALO_MUSE_GLIMMER_KERNELS=0``."""

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels.qk_norm_rope import supports_qk_norm_rope
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_qk_kernel
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

_ATTENTION = modeling_muse_glimmer.MuseGlimmerTextAttention


@pytest.fixture(autouse=True)
def upstream_attention():
    _ATTENTION.forward = muse_glimmer.UPSTREAM_ATTENTION_FORWARD
    yield
    _ATTENTION.forward = muse_glimmer.UPSTREAM_ATTENTION_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    muse_glimmer.lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD


def test_off_cuda_the_patched_forward_is_upstream(monkeypatch):
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = modeling_muse_glimmer.MuseGlimmerTextModel(config)
    ids = torch.randint(0, config.vocab_size, (1, 9))
    expected = model(input_ids=ids).last_hidden_state
    apply_muse_glimmer_patches()
    assert _ATTENTION.forward is muse_glimmer._attention_forward
    calls = []
    upstream = muse_glimmer.UPSTREAM_ATTENTION_FORWARD
    monkeypatch.setattr(
        muse_glimmer, "UPSTREAM_ATTENTION_FORWARD", lambda *a, **k: calls.append(1) or upstream(*a, **k)
    )
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    assert torch.equal(model(input_ids=ids).last_hidden_state, expected)
    assert len(calls) == config.num_hidden_layers


def test_the_kernel_takes_only_what_it_supports():
    hidden = torch.zeros(1, 5, 64)
    table = torch.zeros(1, 5, 32)
    assert not supports_qk_norm_rope(hidden, 32, table, table)
    assert not supports_qk_norm_rope(hidden, 32, None, table)


def test_the_warm_up_is_registered_and_inert_off_cuda(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_muse_glimmer_patches()
    assert warm_muse_glimmer_qk_kernel in kernel_warmups._warmups
    warm_muse_glimmer_qk_kernel(
        modeling_muse_glimmer.MuseGlimmerTextModel(MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG))
    )


def test_the_opt_out_keeps_upstream(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "0")
    apply_muse_glimmer_patches()
    assert _ATTENTION.forward is muse_glimmer.UPSTREAM_ATTENTION_FORWARD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
