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
