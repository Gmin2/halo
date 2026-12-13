# engcalc runs

every model run, newest last. $ is the modal bill split by run time; $/completed divides it by items with every deliverable right.
the smoke runs predate the reasoning-token fallback (vllm reports 0), so their reas tok reads 0; their acc is
rescored with the current grader (d1ba13d), from the recorded replies.

| date | commit | run | items | gpu | model | effort | seed | acc | part acc | out tok | reas tok | trunc | missing | min | $ | $/completed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-06 | d1ba13d | smoke-high-s0 | eval smoke (36) | B200 | meta-models/Muse-Glimmer-30B | high | 0 | 0.944 | 0.929 | 6432 | 0 | 0.056 | 0 | 5.9 | 0.81 | 0.0238 |
| 2026-12-06 | d1ba13d | smoke-low-s0 | eval smoke (36) | B200 | meta-models/Muse-Glimmer-30B | low | 0 | 0.861 | 0.893 | 1316 | 0 | 0.000 | 0 | 3.4 | 0.46 | 0.0148 |
| 2026-12-06 | d1ba13d | smoke-medium-s0 | eval smoke (36) | B200 | meta-models/Muse-Glimmer-30B | medium | 0 | 1.000 | 1.000 | 3090 | 0 | 0.000 | 0 | 4.8 | 0.66 | 0.0183 |
| 2026-12-06 | ae0135c (pre beam reword) | expert-high-s0 | dev expert (100) | B200 | meta-models/Muse-Glimmer-30B | high | 0 | 0.480 | 0.645 | 11930 | 11288 | 0.130 | 0 | 5.3 | 0.68 | 0.0142 |
| 2026-12-06 | ae0135c (pre beam reword) | expert-low-s0 | dev expert (100) | B200 | meta-models/Muse-Glimmer-30B | low | 0 | 0.420 | 0.680 | 3018 | 2109 | 0.010 | 0 | 4.9 | 0.63 | 0.0149 |
| 2026-12-06 | ae0135c (pre beam reword) | expert-medium-s0 | dev expert (100) | B200 | meta-models/Muse-Glimmer-30B | medium | 0 | 0.550 | 0.730 | 4984 | 4197 | 0.000 | 0 | 3.0 | 0.38 | 0.0070 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-high-s0 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | high | 0 | 0.942 | 0.948 | 6988 | 6618 | 0.012 | 0 | 20.4 | 2.57 | 0.0027 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-high-s1 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | high | 1 | 0.953 | 0.954 | 6830 | 6462 | 0.009 | 0 | 20.5 | 2.58 | 0.0027 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-high-s2 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | high | 2 | 0.952 | 0.951 | 6939 | 6566 | 0.007 | 0 | 19.9 | 2.50 | 0.0026 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-low-s0 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | low | 0 | 0.900 | 0.901 | 1578 | 1116 | 0.003 | 0 | 9.0 | 1.13 | 0.0013 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-low-s1 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | low | 1 | 0.894 | 0.908 | 1558 | 1096 | 0.003 | 0 | 8.8 | 1.11 | 0.0012 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-low-s2 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | low | 2 | 0.904 | 0.916 | 1596 | 1131 | 0.004 | 0 | 9.1 | 1.14 | 0.0013 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-medium-s0 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | medium | 0 | 0.942 | 0.941 | 3102 | 2683 | 0.000 | 0 | 8.0 | 1.01 | 0.0011 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-medium-s1 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | medium | 1 | 0.927 | 0.923 | 3062 | 2641 | 0.001 | 0 | 12.3 | 1.54 | 0.0017 |
| 2026-12-06 | e97ba85 (rescored, thin-space fix) | full-medium-s2 | eval (1000) | B200 | meta-models/Muse-Glimmer-30B | medium | 2 | 0.935 | 0.937 | 3036 | 2621 | 0.001 | 0 | 11.5 | 1.44 | 0.0015 |
| 2026-12-06 | 1802819 (rescored, thin-space fix) | real-high-s0 | real (60) | B200 | meta-models/Muse-Glimmer-30B | high | 0 | 0.967 | 0.967 | 2865 | 2645 | 0.000 | 0 | 3.5 | 0.46 | 0.0079 |
| 2026-12-06 | 1802819 (rescored, thin-space fix) | real-low-s0 | real (60) | B200 | meta-models/Muse-Glimmer-30B | low | 0 | 0.967 | 0.967 | 736 | 494 | 0.000 | 0 | 1.6 | 0.21 | 0.0037 |
| 2026-12-06 | 1802819 (rescored, thin-space fix) | real-medium-s0 | real (60) | B200 | meta-models/Muse-Glimmer-30B | medium | 0 | 0.933 | 0.933 | 1455 | 1209 | 0.000 | 0 | 2.1 | 0.27 | 0.0049 |
| 2026-12-07 | 94ff462 | full-high-s0 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | high | 0 | 0.990 | 0.987 | 8152 | 7778 | 0.005 | 0 | 22.3 | 2.84 | 0.0029 |
| 2026-12-07 | 94ff462 | full-high-s1 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | high | 1 | 0.984 | 0.981 | 8080 | 7705 | 0.006 | 0 | 22.5 | 2.87 | 0.0029 |
| 2026-12-07 | 94ff462 | full-high-s2 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | high | 2 | 0.989 | 0.991 | 8161 | 7785 | 0.005 | 0 | 22.0 | 2.80 | 0.0028 |
| 2026-12-07 | 94ff462 | full-low-s0 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | low | 0 | 0.939 | 0.945 | 1789 | 1324 | 0.007 | 0 | 9.9 | 1.26 | 0.0013 |
| 2026-12-07 | 94ff462 | full-low-s1 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | low | 1 | 0.948 | 0.947 | 1718 | 1248 | 0.005 | 0 | 9.0 | 1.14 | 0.0012 |
| 2026-12-07 | 94ff462 | full-low-s2 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | low | 2 | 0.948 | 0.951 | 1615 | 1145 | 0.001 | 0 | 8.9 | 1.13 | 0.0012 |
| 2026-12-07 | 94ff462 | full-medium-s0 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | medium | 0 | 0.976 | 0.968 | 3763 | 3348 | 0.003 | 0 | 12.4 | 1.58 | 0.0016 |
| 2026-12-07 | 94ff462 | full-medium-s1 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | medium | 1 | 0.976 | 0.970 | 3825 | 3413 | 0.004 | 0 | 14.8 | 1.88 | 0.0019 |
| 2026-12-07 | 94ff462 | full-medium-s2 | eval v2 (1000) | B200 | meta-models/Muse-Glimmer-30B | medium | 2 | 0.979 | 0.975 | 3829 | 3414 | 0.002 | 0 | 12.3 | 1.57 | 0.0016 |

## rs-v1 (2026-12-07/08, AWS g6e.12xlarge spot, 4x L40S, 2 vllm servers TP2, run by halo-main, AWS credits)
- run_stages at 5e8173f on the 4188 v2 train items, 2 shards (lines k::2); every item solved
- solved per stage (shard0 / shard1): low 1884 / 1891, medium 195 of 210 / 179 of 203, high-s0 10 of 15 / 24 of 24,
  high-s1 3 of 5 / -, hint 2 of 2 / -; general 400 low + 400 medium per shard; about 4h wall
- sft-v1: 4974 rows from 4974/4988 items, sha256 91c152e3; engcalc rows all labelled low, sampled at low 3775,
  medium 374, high 27; general 495 low + 303 medium
- dropped: 2 hint replies (both leaned on the hint), 10 correct high replies over 16000 tokens, 2 gsm8k items with no
  right reply; 0 eval or real questions in the rows

## sft-v1 (2026-12-08, Modal B300, ~$10.3 with two smoke runs and two CPU merges)
- LoRA r64/a128 on sft-v1 (4974 rows, sha256 91c152e3), 1 epoch = 153 steps of 32 rows, lr 1e-4 cosine, max_length 17408
- 3174 s training, ~21 s/step, 10.05M trained tokens; train loss 0.122, eval loss 0.113 at step 100 and 0.108 at the end
- adapter engcalc-runs:/sft-v1/train/checkpoint-153, merged (streaming, CPU) to engcalc-runs:/sft-v1/merged for vLLM

## sft-v1 on the hub (2026-12-08)

- user go, typed here: private hf upload, trained eval on aws, sft-v2 only if needed, wc check, submission prep.
- model Gmin2/engcalc-glimmer-30b-sft-v1, private, 60.4 GB, 33 files: merged weights at the root, lora
  checkpoint-153 under adapter/ with its train config. pushed from the engcalc-runs volume by
  `modal_sft.py --tag sft-v1 --hf-repo ...` (cpu only).
- dataset Gmin2/engcalc-sft, private, data/train.jsonl = sft-v1 (4974 rows, sha256 91c152e3). the recipe reads it.
- trained eval handed to halo-main for the aws box: low s0-s2 then high s0, 110 min budget per run.

## sft-v1 trained eval, low, 3 seeds (2026-12-08, AWS RTX PRO 6000, run by halo-main)
- building hard+expert 0.895 / 0.895 / 0.915 (base low 0.867, bar = base high 0.970): misses the bar
- all hard+expert 0.922 / 0.938 / 0.930, all 1000 0.959 / 0.965 / 0.963, completion tokens about the same as base low
- misses are slips on expert packets (floor_beam expert 0.76-0.84, pump expert 0.84-0.88), truncation under 0.5%
- cause: shortest-correct picking kept the base model's own low traces. rs-v2 adds a careful stage (high on every
  hard/expert packet item) and sft --careful trains those items on the high trace, labelled low (2841e6c)
- trained-high-s0: cut by the 110 min budget at 490 of 1000 items (1 RTX PRO, 128 seqs, about 1240 tok/s). all 490
  answered are right (base high on the same ids 0.990); floor_beam expert 25/25 vs base high 22/25, at 14.5k vs 12.9k
  tokens. not a full score; a rerun needs about 4 h on one RTX PRO or a second gpu

## rs-v2 and sft-v2 data (2026-12-08/09, AWS, run by halo-main; boxes stopped at their guards, no training yet)
- careful stage (high, seed 10): v1 building packets 1674/1791 right (32k cap); structural 3076 items at a 12k cap
- structural low on shards 1-2 complete, shard 0 478/1241; medium/high partial, no hint stage
- two wording bugs found from the base misses, prompts fixed, answers unchanged: steel column "unbraced over the full
  height" read as the building height (now one storey, stated in the basis), footing "soil above it" read as the
  full base depth (now from grade to the footing top). eval_struct.jsonl and train_struct regenerated (same ids and
  answers, 175 eval and 1060 train prompts reworded). traces that argued over the old wording are dropped
- sft-v2: 7713 rows, sha256 2a9f4fb74265, 3.3x the sft-v1 characters, 2026 hard/expert packet rows on a careful high
  trace (at most 12k tokens), all engcalc rows labelled low. built with:
  python -m engcalc.sft --items <train + general + train_struct> --runs runs/rs-v1/shard*/rs/{rs-*,general-*}
    runs/rs2-opt/rs-v2-v1/shard*/rs-careful-s10 runs/rs2-opt/rs-v2-struct/shard*/rs-* runs/rs2-ev/rs-v2-struct/shard0/rs-*
    --exclude data/eval.jsonl data/eval_struct.jsonl data/real.jsonl --pick shortest --k 1 --label-effort low
    --max-completion-tokens 16000 --careful --careful-max-tokens 12000
    --drop-trace 'steel_column_packet=total height|building height|full height'
    'footing_packet=soil above (?:it|the footing)[^\n]{0,80}(?:\?|wait|probably|maybe)'

## v3: four disciplines (2026-12-10/11)
- 17 new packets (civil2, electrical2, mechanical2, structural2), every eval item re-solved by an independent prompt-only
  solver; fixes from that: flush time unit, six wording gaps. eval_v3.jsonl 1700 items sha 5e942a8810e8, train_v3 5261
  items sha a30ca18c330e (349 near-dups of eval items dropped)
- base on eval_v3 (AWS, regraded after the latex-spacing pick fix): low 0.822 (hard+expert 0.758), high on the
  680-item sub10 0.912 (hard+expert 0.876 at 13.8k tokens). EngiBench single-number subset (711) base low 0.796
- rs-v3 (2 RTX PRO): careful 3993, low 5261, medium 926, stopped before high/hint after ~8 h (careful already covers
  the hard and expert items)
- sft-v3: 12462 rows sha 20972bf31322 (sft-v2 rows + 4749 v3 rows, 1785 careful), 1.72x sft-v2 chars. built with the
  sft-v2 command plus runs/rs-v3/shard*/rs-*, --exclude adding data/eval_v3.jsonl, and
  --trace-sub 'wind_cc_packet=\(\s*p\s*-\s*D\s*\)=>(|p| - D)' (the clip rule was reworded after sampling)

## sft-v3 and sft-v4 evals (2026-12-11/13, AWS RTX PRO 6000)
- sft-v3: 382 steps, 587 min, 53.2M trained tokens. low effort: eval.jsonl 0.973 / 0.963 / 0.956, struct 0.899, eval_v3 0.869
  (0.864 with the 37 timeouts of the first run counted wrong), eval_v4 0.924, EngiBench 0.792
- base low on the 25 reworded wind_cc expert items: 25/25 (9/25 on the old wording), so base on eval_v3 is 0.831
- sft-v4 (second round on sft-v3: 3815 v4 rows + 3997 replay rows, lr 5e-5): eval.jsonl 0.950 / 0.956 / 0.949, struct 0.879,
  eval_v3 0.858, eval_v4 0.916, EngiBench 0.800. below sft-v3 on every engcalc set, so sft-v3 is the entry
- fresh items (data/eval_fresh.jsonl, split fresh-dec12, 995 items, sha c200ebee5842), low, seed 0: base 0.950, sft-v3 0.968
