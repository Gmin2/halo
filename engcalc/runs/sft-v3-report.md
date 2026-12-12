# sft-v3 eval report (AWS, RTX PRO 6000, vLLM 0.32.0, 2026-12-11/12)

Main eval, 1000 items (`data/eval.jsonl`, 12 tasks), all-parts accuracy, mean ± sd over seeds 0-2, with mean output
tokens. The first row is the headline.

| slice | n | base low | sft-v3 low | base high |
|---|---|---|---|---|
| all | 1000 | 0.945 ± 0.005, 1707 tok | **0.964 ± 0.009**, 2217 tok | 0.988, 8131 tok |
| hard+expert | 400 | 0.901 ± 0.008, 2396 tok | **0.944 ± 0.016**, 3633 tok | 0.980, 11195 tok |
| expert | 100 | 0.820 ± 0.020, 3155 tok | **0.913 ± 0.025**, 6853 tok | 0.953, 14675 tok |
| building hard+expert | 200 | 0.867 ± 0.015, 2799 tok | **0.937 ± 0.035**, 5268 tok | 0.970, 12684 tok |

Structural set, 700 items (`data/eval_struct.jsonl`, 7 tasks), seed 0:

| slice | n | base low | sft-v3 low | base high |
|---|---|---|---|---|
| all | 700 | 0.839, 2344 tok | **0.899**, 3390 tok | 0.940, 8425 tok |
| hard+expert | 350 | 0.734, 3290 tok | **0.843**, 5266 tok | 0.923, 12681 tok |

Four-discipline set, 1700 items (`data/eval_v3.jsonl`, 17 tasks), seed 0. Base high ran on the first 10 items of each
task and level (680 items), so that column is not the same item set:

| slice | n | base low | sft-v3 low | base high (680 items) |
|---|---|---|---|---|
| all | 1700 | 0.822, 2208 tok | **0.864**, 3368 tok | 0.912, 10713 tok |
| hard+expert | 850 | 0.758, 2820 tok | **0.824**, 4810 tok | 0.876, 13801 tok |

37 of the 1700 sft-v3 items (31 of them shoring) hit the 110 minute time limit of the run. They count as wrong here.
The base model answered the 25 expert wind cladding items with an older wording of one rule, which read two ways;
sft-v3 saw the clearer wording.

Outside checks, low effort, seed 0:

| set | n | base | sft-v3 |
|---|---|---|---|
| EngiBench levels 1-2, single-number answers | 711 | 0.796 | 0.792 |
| GSM8K, first 250 | 250 | 0.984 | 0.972 |
| MMLU-Pro, stratified | 300 | 0.810 | 0.800 |
| IFEval, first 200, strict prompt level | 200 | 0.860 | 0.875 |

None of these four moves by more than about 1.5 standard errors. Tool use (BFCL) was not run.
