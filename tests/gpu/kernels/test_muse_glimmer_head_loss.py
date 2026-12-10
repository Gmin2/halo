#!/usr/bin/env python
"""Muse Glimmer's fused head loss on CUDA at the release's vocabulary, bf16: the loss, the token accuracy and the
gradients of a trained and a frozen head stay at upstream's within bf16 rounding, and a step peaks far lower, as no
``[tokens, vocab]`` logits plane exists."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

VOCAB, HIDDEN, TOKENS = 202_048, 512, 4097
_CAUSAL_LM = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration


def _set_upstream(upstream: bool) -> None:
    """The other patches on both sides, so the head path is the only difference."""
    apply_muse_glimmer_patches()
    if upstream:
        _CAUSAL_LM.forward = muse_glimmer.UPSTREAM_CAUSAL_LM_FORWARD


def _model(frozen_head: bool) -> _CAUSAL_LM:
    text = {**TINY_MUSE_GLIMMER_TEXT_CONFIG, "vocab_size": VOCAB, "hidden_size": HIDDEN, "num_hidden_layers": 2,
            "max_position_embeddings": 8192}  # fmt: skip
    config = MuseGlimmerConfig(
        text_config=text, vision_config=dict(TINY_MUSE_GLIMMER_VISION_CONFIG), **TINY_MUSE_GLIMMER_WRAPPER_CONFIG
    )
    config.text_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = _CAUSAL_LM(config).cuda().to(torch.bfloat16).train()
    with torch.no_grad():  # the release's logits reach the softcap
        model.lm_head.weight.normal_(std=0.08)
    model.lm_head.weight.requires_grad_(not frozen_head)
    return model


def _step(model, ids, labels):
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = model(input_ids=ids, labels=labels, num_items_in_batch=(labels[:, 1:] != -100).sum())
    out.loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    grads = {name: p.grad.float() for name, p in model.named_parameters() if p.grad is not None}
    return out, grads, peak


def test_matches_upstream_with_less_memory(frozen_head: bool) -> None:
    model = _model(frozen_head)
    ids = torch.randint(0, VOCAB, (1, TOKENS), device="cuda")
    labels = ids.clone()
    labels[:, : TOKENS // 3] = -100
    _set_upstream(True)
    expected, expected_grads, expected_peak = _step(model, ids, labels)
    targets = F.pad(labels, (0, 1), value=-100)[:, 1:]
    mask = targets != -100
    accuracy = (((expected.logits.argmax(-1) == targets) & mask).sum() / mask.sum()).item()
    del expected.logits
    _set_upstream(False)
    out, grads, peak = _step(model, ids, labels)
    loss_err = abs(out.loss.item() / expected.loss.item() - 1)
    worst = max((max_abs_rel_err(grads[n], expected_grads[n]), n) for n in expected_grads)
    log(f"  frozen_head={frozen_head}: loss {out.loss.item():.5f} vs {expected.loss.item():.5f} ({loss_err:.1e}), "
        f"accuracy {out.token_accuracy.item():.4f} vs {accuracy:.4f}, worst grad err {worst[0]:.2e} ({worst[1]}), "
        f"peak {expected_peak / 2**20:.0f} -> {peak / 2**20:.0f} MiB")  # fmt: skip
    assert out.logits is None and grads.keys() == expected_grads.keys()
    assert loss_err < 2e-3, loss_err
    assert abs(out.token_accuracy.item() - accuracy) < 2e-3
    assert worst[0] < 3e-2, worst
    # One bf16 logits plane of the step is VOCAB * TOKENS * 2 bytes; upstream holds several, the kernel a chunk.
    assert peak < expected_peak - 2 * VOCAB * TOKENS * 2, (expected_peak, peak)


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_head_loss", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for frozen_head in (False, True):
        record_check(checks, f"matches_upstream[frozen_head={frozen_head}]",
                     lambda: test_matches_upstream_with_less_memory(frozen_head))  # fmt: skip
    _set_upstream(True)
    return {"checks": checks}


if __name__ == "__main__":
    run()
