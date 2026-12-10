"""The Muse Glimmer patches' fused head loss: with Liger's kernel stood in by its contract in plain torch, a labelled
training forward gives upstream's loss, gradients and token accuracy without logits, normalized by the trainer's token
count when it passes one; every other forward, and the knob off, is upstream's."""

import pytest
import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import CrossEntropyOutput
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)
from tests.common.numerics import max_abs_rel_err

_CAUSAL_LM = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
_TAKES_FUSED_HEAD_LOSS = muse_glimmer._takes_fused_head_loss


def _torch_fused_linear_cross_entropy(
    input, weight, target, *, ignore_index, reduction, softcap, accum_dtype, return_token_accuracy, chunk_mem_const
):
    """Liger's ``liger_fused_linear_cross_entropy`` contract in plain torch; the tiny test has one chunk."""
    assert accum_dtype is None and chunk_mem_const >= 1 and return_token_accuracy and reduction == "sum"
    logits = F.linear(input, weight).float()
    logits = softcap * torch.tanh(logits / softcap)
    mask = target != ignore_index
    accuracy = ((logits.argmax(-1) == target) & mask).sum() / mask.sum()
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="sum")
    return CrossEntropyOutput(loss=loss, token_accuracy=accuracy)


@pytest.fixture(autouse=True)
def upstream_forwards(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)
    monkeypatch.setattr(muse_glimmer, "_takes_fused_head_loss", lambda head: True)
    yield
    _CAUSAL_LM.forward = muse_glimmer.UPSTREAM_CAUSAL_LM_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextAttention.forward = muse_glimmer.UPSTREAM_ATTENTION_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = muse_glimmer.UPSTREAM_CENTERED_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD
    muse_glimmer.lora_layer.Linear.forward = muse_glimmer.UPSTREAM_LORA_LINEAR_FORWARD


def _model() -> _CAUSAL_LM:
    config = MuseGlimmerConfig(
        text_config=dict(TINY_MUSE_GLIMMER_TEXT_CONFIG),
        vision_config=dict(TINY_MUSE_GLIMMER_VISION_CONFIG),
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    config.text_config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = _CAUSAL_LM(config).train()
    with torch.no_grad():  # logits large enough that the softcap bends them
        model.lm_head.weight.mul_(40)
    return model


def _labelled(model: _CAUSAL_LM):
    ids = torch.randint(0, model.config.text_config.vocab_size, (2, 11))
    labels = ids.clone()
    labels[0, :4] = -100
    labels[1, 7:] = -100
    return ids, labels


def _step(model, ids, labels, **kwargs):
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, labels=labels, **kwargs)
    out.loss.backward()
    return out, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("num_items", [None, 37])
def test_fused_loss_matches_upstream(num_items):
    model = _model()
    ids, labels = _labelled(model)
    kwargs = {} if num_items is None else {"num_items_in_batch": torch.tensor(num_items)}
    # The other patches on both sides, so the head path is the only difference.
    apply_muse_glimmer_patches()
    assert _CAUSAL_LM.forward is muse_glimmer._causal_lm_forward
    _CAUSAL_LM.forward = muse_glimmer.UPSTREAM_CAUSAL_LM_FORWARD
    expected, expected_grads = _step(model, ids, labels, **kwargs)
    apply_muse_glimmer_patches()
    out, grads = _step(model, ids, labels, **kwargs)
    assert out.logits is None
    torch.testing.assert_close(out.loss, expected.loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == expected_grads.keys()
    # fp32 throughout; the multiplier folds onto the hidden states, so the products round in another order.
    errors = {name: max_abs_rel_err(grad, expected_grads[name]) for name, grad in grads.items()}
    assert max(errors.values()) < 1e-5, errors
    targets = F.pad(labels, (0, 1), value=-100)[:, 1:]
    mask = targets != -100
    accuracy = ((expected.logits.argmax(-1) == targets) & mask).sum() / mask.sum()
    torch.testing.assert_close(out.token_accuracy, accuracy)


def test_other_forwards_keep_upstream_logits():
    model = _model()
    ids, labels = _labelled(model)
    apply_muse_glimmer_patches()
    assert model(input_ids=ids).logits is not None
    with torch.no_grad():
        assert model(input_ids=ids, labels=labels).logits is not None
    assert model(input_ids=ids, logits_to_keep=1).logits.shape[1] == 1


def test_a_head_the_kernel_cannot_take_keeps_upstream(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "_takes_fused_head_loss", _TAKES_FUSED_HEAD_LOSS)  # a CPU head
    model = _model()
    ids, labels = _labelled(model)
    apply_muse_glimmer_patches()
    assert model(input_ids=ids, labels=labels).logits is not None


def test_the_opt_out_keeps_upstream(monkeypatch):
    monkeypatch.setenv("HALO_MUSE_GLIMMER_KERNELS", "0")
    apply_muse_glimmer_patches()
    assert _CAUSAL_LM.forward is muse_glimmer.UPSTREAM_CAUSAL_LM_FORWARD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
