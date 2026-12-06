# hand check of generated items

20 eval items drawn with `random.Random("hand-check-2026-12-06").sample` over data/eval.jsonl (commit ae0135c).
each was worked from the question text alone: numbers read off the question, formulas written fresh, a calculator for
the arithmetic. no generator or checker code was used. the solver was Claude (this session), not a person: a person
should still spot-check a few rows (the course wants expected answers from people), e.g. the two expert feeders and a
storm packet. agreement threshold 0.01% relative; table picks must match exactly.

result: 20 of 20 agree.

| item | how it was worked | hand result | stored answer | agree |
|---|---|---|---|---|
| beam/eval/hard/11 | 5wL^4/384EI + P a (3L^2 - 4a^2)/48EI (load left of midspan) | 3.3786 | 3.3786 | yes |
| beam/eval/medium/5 | M = P a b / L | 100.93 | 100.93 | yes |
| beam/eval/medium/9 | R_right = P a / L | 21 | 21 | yes |
| column/eval/easy/6 | K = 1, I = pi d^4/64, Pcr = pi^2 E I / L^2 | 0.68723 | 0.68723 | yes |
| column/eval/hard/9 | K = 1, I = pi (D^4 - d^4)/64, Pcr / 2 | 335.37 | 335.37 | yes |
| feeder_packet/eval/easy/20 | 1.25 x complex sum of all three loads, I = |S| / (sqrt3 V), first ampacity >= I | 263.4; 95 | 263.4; 95 | yes |
| feeder_packet/eval/expert/20 | hp x 0.7457 / eff, kVA x pf, only "new, on DB-1"; ambient 39 C -> 0.92 by interpolation; x 0.77; VD at 2.5% limit | 343.16; 240; 2.2239; 240 | 343.16; 240; 2.2239; 240 | yes |
| feeder_packet/eval/expert/22 | same rules; ambient 48 C -> 0.84; VD at 3% limit | 208.11; 120; 1.9901; 120 | 208.11; 120; 1.9901; 120 | yes |
| floor_beam_packet/eval/hard/2 | strength plus 5 wL L^4 / 384EI <= L/360 | 30.02; 158.54; W410x46 | 30.02; 158.54; W410x46 | yes |
| floor_beam_packet/eval/hard/3 | strength plus live-load deflection | 28.05; 265.39; W360x51 | 28.05; 265.39; W360x51 | yes |
| floor_beam_packet/eval/medium/21 | dead 0.15x24 + 1.4 + 0.3 kPa, office 2.4 kPa, same checks | 26.7; 154.33; W310x39 | 26.7; 154.33; W310x39 | yes |
| floor_beam_packet/eval/medium/8 | dead 0.12x24 + 0.6 + 0.3 kPa, assembly 2.9 kPa, wu = max(1.4D, 1.2D + 1.6L), phi Mn = 0.9 Fy Zx | 35.25; 582.73; W610x82 | 35.25; 582.73; W610x82 | yes |
| manning/eval/hard/13 | bisection on Q(y) for a 1.4 m rectangle | 1.5499 | 1.5499 | yes |
| pf_correction/eval/medium/10 | Qc = P (tan phi1 - tan phi2) | 196.39 | 196.39 | yes |
| pf_correction/eval/medium/9 | Qc = P (tan phi1 - tan phi2) | 214.99 | 214.99 | yes |
| shaft/eval/hard/19 | larger of the stress and twist diameters, hollow k = 0.65 | 61.255 | 61.255 | yes |
| shaft/eval/medium/3 | T = P / omega, d = (16 T / pi tau)^(1/3) | 52.425 | 52.425 | yes |
| storm_packet/eval/hard/3 | neighbouring-basin row dropped, m^2 to ha, slope 1% | 0.36406; 0.16549; 375 | 0.36406; 0.16549; 375 | yes |
| storm_packet/eval/medium/16 | area-weighted C, tc = 13.5 + 150/1.4/60, 25-year column interpolated, Q = C i A / 360, full-pipe Manning | 0.46595; 0.4801; 600 | 0.46595; 0.4801; 600 | yes |
| wall_heat/eval/hard/6 | series resistances incl. both films, T = Ti - q (1/hi + R_wool) | -6.3978 | -6.3978 | yes |
