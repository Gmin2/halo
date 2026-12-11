# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @Gmin2
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

engcalc (in `engcalc/`) is a set of seeded generators for engineering calculation problems with a checker that
grades every deliverable to 1%: 8 single-formula tasks, 4 building packets (feeder, storm drain, floor beam, pump)
and 7 structural packets (ASCE 7-22 wind, seismic ELF, snow drift, wood diaphragm, ACI 318-19 RC beam and footing,
AISC 360-22 steel column). Each prompt states its design basis. We sampled the base model on training items, kept
only replies the checker passed, and for every hard and expert packet also kept a correct high-effort reply under
12k tokens. Every engineering row is trained as a low-effort reply with Halo's LoRA SFT (`scripts/training/sft.py`),
with oasst2 and gsm8k rows mixed in. The aim is a local assistant that checks building calcs carefully at low effort.

## Result

All-parts accuracy over the eval_command's full set (1000 items, `engcalc/data/eval.jsonl`), reasoning effort low,
mean of seeds 0 to 2, temperature 0.6, top-p 0.95, max 32768 tokens: base 0.945 at 1707 output tokens, trained 0.954
at 2211. On the building packets at hard and expert (200 of those items) base 0.867, trained 0.907. The structural
set, the other slices, general skills and where it got worse are in the writeup.

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py engcalc/configs/sft-glimmer-engcalc-v2-lora.yaml
```

One B300 on this branch's Halo (about 170 minutes, estimated from tokens; peak about 112 GiB). Our own run took 5.6 h
on one RTX PRO 6000 96 GB with the fused cross-entropy head of our opt-meta work (Halo 7f3bb9e3), which this branch
does not carry. Serve the model with vLLM 0.32.0 from the image `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (we ran digest
`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), one RTX PRO 6000 per server, the chat
template from the fork root:

```bash
PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat vllm serve Gmin2/engcalc-glimmer-30b-sft-v2 \
  --served-model-name meta-models/Muse-Glimmer-30B --max-model-len 33792 --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer --max-num-seqs 128
```

Then score it, for SEED=0, 1 and 2 (standard library only; `VLLM_SERVER_URL` overrides the server):

```bash
cd engcalc && python -m engcalc.evaluate --server ${VLLM_SERVER_URL:-http://127.0.0.1:8000} --items data/eval.jsonl \
  --effort low --seed ${SEED:-0} --max-tokens 32768 --concurrency 128 --time-budget 110 --grace 3 --out runs/eval-low-s${SEED:-0}
```

## What it builds on

Halo and Muse Glimmer 30B. Training rows also use OpenAssistant/oasst2 and gsm8k (pinned ids in
`engcalc/data/general_ids.json`). The engineering formulas are public standards and textbook ones, cited per task in
`engcalc/README.md`. Data: Gmin2/engcalc-sft-v2 (training rows) and Gmin2/engcalc-eval (eval sets).

## Limits

Trained low effort does not reach the base model's high-effort accuracy on the headline slice, and seed spread is
wide there. Footing, seismic and snow packets got slightly worse at low effort. It is a single-purpose model that
checks calculations against a stated basis; it is not a code compliance tool.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
