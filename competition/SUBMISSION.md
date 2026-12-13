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

engcalc (in `engcalc/`) is a set of seeded generators for engineering calculation problems, with a checker that grades
every number to 1% and every pick exactly. sft-v3 trains on 36 tasks: 8 single formulas and 28 packets across
structural, civil, electrical and mechanical work, each with its design basis in the prompt. We sampled the base model on
the training items and kept only replies the checker passed. Hard and expert packets keep a correct high-effort reply,
of at most 12k tokens where there was a choice. Every engineering row is trained as a low-effort reply with Halo's LoRA SFT
(`scripts/training/sft.py`), with oasst2 and gsm8k rows mixed in. The aim is more careful work at low effort.

## Result

All-parts accuracy over the eval_command's full set (1000 items, `engcalc/data/eval.jsonl`), reasoning effort low, mean
of seeds 0 to 2: base 0.945 at 1707 output tokens, trained 0.964 at 2217. Both models use the same settings, the defaults
of the eval script: temperature 0.6, top-p 0.95, max 32768 tokens.

- hard and expert items, 400: 0.901 to 0.944. building packets among them, 200: 0.867 to 0.937
- fresh items, 995 of the same 12 tasks from a seed namespace not used to choose sft-v3, seed 0: 0.950 to 0.968
- structural set, 700 items, seed 0: 0.839 to 0.899
- four-discipline set, 1700 items, seed 0: 0.831 to 0.869
- 13 packets not in the training rows, 1300 items, seed 0: 0.885 to 0.924
- EngiBench, 711 items, seed 0: 0.796 to 0.792, no change

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py engcalc/configs/sft-glimmer-engcalc-v3-lora.yaml
```

One B300 on this branch's Halo, about 285 minutes, estimated from token counts. Our own run took 587 minutes on one RTX
PRO 6000 with Halo 7f3bb9e3, which has the fused cross-entropy head of our opt-meta work. This branch does not carry it.

Serve with vLLM 0.32.0 from the image `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (digest
`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), one GPU per server, from the fork root:

```bash
PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat vllm serve Gmin2/engcalc-glimmer-30b-sft-v3 \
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
`engcalc/data/general_ids.json`). The engineering rules come from public standards, manuals and textbooks, cited in
`engcalc/README.md`. Data: Gmin2/engcalc-sft-v3 (training rows) and Gmin2/engcalc-eval (eval sets).

## Limits

Low effort still trails the base model at high effort (0.988 on the main eval). A few tasks dip slightly (shaft, Manning,
column, footing, spillway and others, listed in the writeup), and sheet pile shoring is not solved. Tool use was not tested. This is a single-purpose
model that checks calculations against a stated basis; it is not a code compliance tool.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Gmin2, 2026-12-13
