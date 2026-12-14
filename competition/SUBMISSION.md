# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @Gmin2
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

A profile of Muse Glimmer's LoRA step put 76% of the GPU time in the frozen base GEMMs, and a third of the step in
recomputing checkpointed layers. The row's config is untouched; every change is in Halo's code.

- FP8 frozen base (`halo/kernels/lowp/frozen_fp8_linear.py`). A LoRA layer's frozen bf16 weight is swapped for
  e4m3 copies of itself and its transpose, so the forward and the input gradient both run as fp8 GEMMs. Adapters, the
  narrow k and v projections and the head stay bf16.
- Checkpointing by measured memory: `gradient_checkpointing: true` stays in the config. Muse Glimmer now takes
  Halo's checkpointing plan by default: the first steps recompute every layer, then the plan stops recomputing as many
  as fit in 85% of the card. Unpacked rows and policies between half the layers and all of them are new.
- Less to hold per layer: adapters that read one input save it once, dropout masks are redrawn from a seed, and two
  adapters rebuild their input from tensors already saved. The plan turns that memory into skipped recompute.
- Fewer kernels (`halo/models/families/muse_glimmer.py`, `halo/kernels/qk_norm_rope.py`): one-pass RMS norms, one
  Triton kernel for the q/k norm, query scale and rotary, one `addmm` per LoRA update, a fused SiLU-GLU, and a head
  loss with no `[tokens, 202048]` logits.
- Optimizer: Halo's bf16 AdamW batches its launches on sm_120 too, where it stepped 700-odd tensors one by one.

## Result

2.01x, the geometric mean over the 7 measured points both sides fit: 1,365 to 2,745 tokens per second per GPU, three
launches a side, every check of the kit passing. At 8k the largest batch that fits is 1, so its two rows are one
measurement. At 16k and 32k ours fits at batch 1 and the base does not, so the kit leaves those points out.

| point | base | ours | speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1,400 | 3,217 | 2.30x |
| seq 1k, largest batch that fits (8) | 1,361 | 2,564 | 1.88x |
| seq 2k, batch 1 | 1,501 | 3,609 | 2.40x |
| seq 2k, largest batch that fits (5) | 1,322 | 2,395 | 1.81x |
| seq 4k, batch 1 | 1,344 | 2,764 | 2.06x |
| seq 4k, largest batch that fits (2) | 1,333 | 2,464 | 1.85x |
| seq 8k, batch 1 | 1,303 | 2,416 | 1.85x |
| seq 8k, largest batch that fits (1) | 1,303 | 2,416 | 1.85x |

Second results from the same branch, on 16 CPUs: 3.26x on muse-glimmer-30b-data-processing-cpu16
and 3.76x on muse-glimmer-30b-tokenization-cpu16, with identical digests, by encoding
raw text in bulk with gigatoken.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 2048x1
```

One RTX 6000 PRO (96 GB). About 6 minutes from an empty cache, the 56 GB model download included.

## What it builds on

Halo's checkpointing plan, fused SiLU-GLU and bf16 AdamW, which this extends to this model or GPU; Liger Kernel's
RMSNorm and fused linear cross-entropy; PyTorch's `torch._scaled_mm`; Triton.

## Limits

- FP8 changes the numbers, and we disclose it as the organizers asked. Each base GEMM's output is within about 4% of bf16's. The loss
  passes the kit's checks, and over 200 steps at 4,096 tokens its mean was 0.22% above bf16's, measured before the
  checkpointing change. `HALO_MUSE_GLIMMER_FP8_BASE=0` keeps the base in bf16.
- Most of the gain at 1,024 and 2,048 tokens comes from skipped recompute, so it needs free memory: at 8,192 tokens,
  batch 1, the plan and its memory cuts added about 4%.
- Peak memory is higher than the base's at batch 1 up to 4k tokens, where the plan spends free memory on speed, and
  lower at the other points.
- The result is measured on one RTX 6000 PRO. Full fine-tuning has only a kit preview: one launch a side at 3 of the 12
  points of muse-glimmer-30b-sft-fsdp2 on eight H200s, 1.28x, not a judged result. FP8 does not apply there.
- The training log has no entropy metric, since no logits exist.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Gmin2, 2026-12-13
