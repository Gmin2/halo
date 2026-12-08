# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, white-circle
- Team lead: @Gmin2
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

engcalc (in `engcalc/`) is a set of seeded generators for engineering calculation problems, from single sums
(beams, columns, Manning flow, power factor) up to building design packets (feeder, storm drain, floor beam, pump),
with a checker that grades every deliverable to 1%. We sampled the base model at rising effort on 4188 training
items, kept the shortest reply the checker passed, and trained each one as a low-effort reply with Halo's LoRA SFT
(`scripts/training/sft.py`). General chat and maths rows (oasst2, gsm8k) are mixed in to keep the rest of the model
intact. The aim is a local assistant that checks building calcs with high-effort accuracy at low-effort cost.

## Result

All-parts accuracy on the building packets at hard and expert difficulty (200 items of the 1000-item eval),
reasoning effort low, mean of seeds 0 to 2, temperature 0.6, top-p 0.95, max 32768 tokens, vLLM 0.32.0 halo image:
base 0.867, trained TODO.

TODO: the other slices, base and trained, and mean output tokens.

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py engcalc/configs/sft-glimmer-engcalc-lora.yaml
```

One B300, 53 minutes. Serve the model from the fork root (the chat template path is relative to it):

```bash
vllm serve Gmin2/engcalc-glimmer-30b-sft-v1 --max-model-len 33792 --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer
```

The base model uses the same line on `meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7`.
Then score it, for SEED=0, 1 and 2 (standard library only):

```bash
cd engcalc && python -m engcalc.evaluate --server http://127.0.0.1:8000 --items data/eval.jsonl --effort low \
  --seed ${SEED:-0} --max-tokens 32768 --concurrency 128 --time-budget 110 --grace 3 --out runs/eval-low-s${SEED:-0}
```

## What it builds on

Halo and Muse Glimmer 30B. Training rows also use OpenAssistant/oasst2 and gsm8k (pinned ids in
`engcalc/data/general_ids.json`). The engineering formulas are public textbook ones, cited per task in
`engcalc/README.md`.

## Limits

TODO after the trained eval.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
