# sft-v2 eval report (AWS, RTX PRO 6000, vLLM 0.32.0, 2026-12-10)

Eval v2, 1000 items (`data/eval.jsonl`), all-parts accuracy, mean ± sd over seeds 0-2, mean output tokens:

| slice | n | base low | sft-v2 low | base high |
|---|---|---|---|---|
| all | 1000 | 0.945 ± 0.005, 1707 tok | **0.954 ± 0.009**, 2211 tok | 0.988, 8131 tok |
| hard+expert | 400 | 0.901, 2396 tok | **0.922 ± 0.024**, 3580 tok | 0.980, 11195 tok |
| expert | 100 | 0.820, 3155 tok | **0.887**, 6097 tok | 0.953, 14675 tok |
| building hard+expert | 200 | 0.867 ± 0.015, 2799 tok | **0.907 ± 0.037**, 5164 tok | 0.970, 12684 tok |

Structural set, 700 items (`data/eval_struct.jsonl`), seed 0:

| slice | n | base low | sft-v2 low | base high |
|---|---|---|---|---|
| all | 700 | 0.839, 2344 tok | **0.869**, 3236 tok | 0.940, 8425 tok |
| hard+expert | 350 | 0.734 | **0.789** | 0.923, 12681 tok |
| expert | 175 | 0.680 | **0.789** | 0.909 |

Hard+expert by packet, base low / sft-v2 low / base high: diaphragm 0.86 / 0.98 / 0.96, steel column 0.64 / 0.86 /
0.94, wind 0.42 / 0.60 / 0.70, RC beam 0.68 / 0.70 / 0.88, snow 0.76 / 0.74 / 0.98, seismic 0.96 / 0.90 / 1.00,
footing 0.82 / 0.74 / 1.00.

General skills, low effort, seed 0, base / sft-v2: GSM8K (first 250) 0.984 / 0.968, MMLU-Pro (300, stratified)
0.810 / 0.793, IFEval (first 200, strict prompt level) 0.860 / 0.920. one standard error is about 1.1 points
on GSM8K and 2.3 on MMLU-Pro at these sizes, so the dips are small and not clearly real. BFCL was not run. scripts
and results: `engcalc/general/`.

General-skill check script: run on the box against the vLLM endpoint, per-set preds kept with the run logs.
