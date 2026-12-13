# sft-v3 eval report (AWS, RTX PRO 6000, vLLM 0.32.0, 2026-12-11/13)

Main eval, 1000 items (`data/eval.jsonl`, 12 tasks), all-parts accuracy, mean ± sd over seeds 0-2, with mean output
tokens. The first row is the headline.

| slice | n | base low | sft-v3 low | base high |
|---|---|---|---|---|
| all | 1000 | 0.945 ± 0.005, 1707 tok | **0.964 ± 0.009**, 2217 tok | 0.988, 8131 tok |
| hard+expert | 400 | 0.901 ± 0.008, 2396 tok | **0.944 ± 0.016**, 3633 tok | 0.980, 11195 tok |
| expert | 100 | 0.820 ± 0.020, 3155 tok | **0.913 ± 0.025**, 6853 tok | 0.953, 14675 tok |
| building hard+expert | 200 | 0.867 ± 0.015, 2799 tok | **0.937 ± 0.035**, 5268 tok | 0.970, 12684 tok |

Fresh items, 995 items (`data/eval_fresh.jsonl`), the same 12 tasks as the main eval from a seed namespace made after
sft-v3 was trained and not used to choose it, low effort, seed 0:

| slice | n | base low | sft-v3 low |
|---|---|---|---|
| all | 995 | 0.950, 1787 tok | **0.968**, 2202 tok |
| easy | 300 | 0.990 | 0.980 |
| medium | 298 | 0.960 | 0.956 |
| hard | 297 | 0.936 | **0.980** |
| expert | 100 | 0.840 | **0.930** |

sft-v3 is right on 43 items the base model misses, and the base model on 25 that sft-v3 misses (two-sided sign test,
p = 0.04). The gain is all on hard and expert items; easy and medium items dip slightly.

Structural set, 700 items (`data/eval_struct.jsonl`, 7 tasks), seed 0:

| slice | n | base low | sft-v3 low | base high |
|---|---|---|---|---|
| all | 700 | 0.839, 2344 tok | **0.899**, 3390 tok | 0.940, 8425 tok |
| hard+expert | 350 | 0.734, 3290 tok | **0.843**, 5266 tok | 0.923, 12681 tok |

Four-discipline set, 1700 items (`data/eval_v3.jsonl`, 17 tasks), seed 0. Base high ran on the first 10 items of each
task and level (680 items), so that column is not the same item set. On those 680 items sft-v3 scores 0.872:

| slice | n | base low | sft-v3 low | base high (680 items) |
|---|---|---|---|---|
| all | 1700 | 0.831, 2207 tok | **0.869**, 3838 tok | 0.919, 10686 tok |
| hard+expert | 850 | 0.776, 2818 tok | **0.832**, 5485 tok | 0.891, 13748 tok |

Two reruns are in these numbers. 37 sft-v3 items (31 of them shoring) hit the 110 minute limit of the first run and were
asked again with a longer limit; counted as wrong they give 0.864. The base model first saw the 25 expert wind cladding
items with a rule that read two ways and got 9 right. It was asked again with the clear wording sft-v3 saw and got all
25, which moved the base from 0.822 to 0.831.

Packets sft-v3 never trained on, 1300 items (`data/eval_v4.jsonl`, 13 tasks: water, mechanical, power, timber and steel
beams), seed 0. Base high ran on 520 of them:

| slice | n | base low | sft-v3 low | base high (520 items) |
|---|---|---|---|---|
| all | 1300 | 0.885, 2105 tok | **0.924**, 5234 tok | 0.965, 10552 tok |
| hard+expert | 650 | 0.800, 2933 tok | **0.878**, 7989 tok | 0.946, 14640 tok |

Outside checks, low effort, seed 0:

| set | n | base | sft-v3 |
|---|---|---|---|
| EngiBench levels 1-2, single-number answers | 711 | 0.796 | 0.792 |
| GSM8K, first 250 | 250 | 0.984 | 0.972 |
| MMLU-Pro, stratified | 300 | 0.810 | 0.800 |
| IFEval, first 200, strict prompt level | 200 | 0.860 | 0.875 |

None of these four moves by more than about 1.5 standard errors. Tool use (BFCL) was not run.
