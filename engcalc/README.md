# engcalc

seeded generators for engineering calculation problems, with a numeric checker. stdlib only.

## the floor

the task: one model reply to one item (a single calculation or a project packet), every deliverable right within
1%. a packet counts only when every deliverable is right.

why the bar is high: these numbers size real things. a wrong design current picks a cable that overheats, a wrong
pipe floods a street, a wrong beam sags or fails, a wrong pump head starves a coil. one wrong number in a packet
usually makes the whole design wrong, which is why a packet passes only when all of it does.

the floor a trained model must clear before we call it better, on the same items and seeds as the base:

- low-effort all-parts accuracy at least the base model's high-effort all-parts accuracy (the claim: high-effort
  results at low-effort cost);
- no task and no difficulty level drops more than 2 points against the base at the same effort, at any effort
  (low, medium, high). a gain on average that loses a task does not pass;
- the same on the real set (data/real.jsonl, worked examples from public manuals), reported as its own column, and
  on fresh items from a new seed namespace.

headline decision (halo-main, 2026-12-06), fixed before any trained run:

- headline slice: hard+expert (400 items), all-parts acc, mean ± sd over seeds 0-2, at LOW effort, reported with mean output tokens. base: low 0.827 vs high 0.909.
- reported both with and without pump_packet/expert (the "10% ageing" clause skip), and the writeup says plainly that fixing that one habit moves a whole cell.
- secondary: expert-only (noisy, n=100), all 1000, single-answer 600, packets 400, real set (no-regression check only, contamination note), medium and high effort for the trained model.
- floor unchanged: trained low >= base high (0.909) on the headline slice; no task x level drop > 2 pts at any effort; real set no drop > 2 pts.
- fixed before any trained run; any later change gets logged with a reason.

base numbers behind it: `runs/base-v1-report.md` (base-v1, commit e97ba85, rescored with the thin-space fix).

headline moved (2026-12-07), before any trained number exists, for the user's direction: the model is "a local
assistant that checks building design calcs against the code", so the headline is the building packets.

- headline slice: building packets (feeder, storm, floor_beam, pump) at hard + expert, 200 items of eval v2, all-parts
  acc, mean ± sd over seeds 0-2, at LOW effort, with mean output tokens.
- pump_packet expert stays in: its 0.04-0.08 in base-v1 was an item defect (see the data audit below), fixed in v2,
  so there is no "with and without" headline.
- floor: trained low >= base high on that slice; no task drops more than 2 points at any effort, read per task over
  hard + expert (n = 50), because one item is 4 points at n = 25; the real set does not drop more than 2 points.
- secondary, reported as before: all hard + expert (400), expert (100), all 1000, single-answer 600, real set.
- base-v2 (2026-12-07, `runs/base-v2-report.md`, $17.08), written here before any trained run:

  | slice | low | medium | high |
  |---|---|---|---|
  | **building hard + expert (200), headline** | **0.867 ± 0.015, 2.8k tok** | 0.913 ± 0.020, 5.5k | **0.970 ± 0.013, 12.7k** |
  | all hard + expert (400) | 0.901 ± 0.008, 2.4k | 0.950 ± 0.007, 5.0k | 0.980 ± 0.007, 11.2k |
  | all 1000 | 0.945 ± 0.005, 1.7k | 0.977 ± 0.002, 3.8k | 0.988 ± 0.003, 8.1k |

  the bar: trained low on the headline slice at least 0.970 (base high), at about low's token cost (base high
  spends 4.5x the tokens). the submitted eval_command reports all 1000 at low: base 0.945.

| task | domain | what it asks | public source |
|---|---|---|---|
| beam | structural | moment, reaction, deflection of simply supported and cantilever beams (udl, point load, both) | euler-bernoulli beam tables (wikipedia deflection, gere & goodno) |
| column | structural | euler critical load, allowable load with fs, critical stress, max length (rod, rectangle, tube) | euler critical load, ideal k |
| dc_circuit | electrical | branch current, node voltage, power in a random resistor network (1-2 sources) | ohm + kcl, nodal analysis |
| pf_correction | electrical | three-phase line current, capacitor kvar, current drop, capacitance per phase (star / delta) | p = sqrt3 v i pf, qc = p (tan phi1 - tan phi2) |
| manning | civil | discharge, velocity, normal depth, si and us units | manning equation (fhwa hds-4) |
| retaining_wall | civil | rankine active thrust, base pressure, resultant height, overturning moment, with surcharge and water table | rankine earth pressure |
| shaft | mechanical | torsion stress, min diameter, angle of twist, hollow shaft under stress and twist limits | circular shaft torsion |
| wall_heat | mechanical | heat flux, heat loss, interface temperature, insulation thickness for a target flux | series thermal resistance (lienhard, a heat transfer textbook) |

project packets: a memo plus tables, rows that do not apply (spare ways, standby units, a neighbouring basin),
mixed units on hard, and 2-3 linked deliverables where a later one builds on an earlier one.

| task | domain | deliverables | public source |
|---|---|---|---|
| feeder_packet | electrical | design current (125% continuous, complex power), cable size from a table (with derating on hard), voltage drop % | nec 215.2(a)(1), sqrt3 i r l, iec 60364-5-52 style tables |
| storm_packet | civil | composite runoff coefficient, rational-method peak flow (idf interpolation, tc from travel time), smallest standard pipe | fhwa hec-22, manning full-flow capacity |
| floor_beam_packet | structural | factored line load (1.4d vs 1.2d + 1.6l), factored moment, lightest steel section (strength, plus live l/360 and dead + live l/240 on hard; partitions count as live load per asce 7 4.3.2) | asce 7 2.3, aisc 360 f2 |
| pump_packet | mechanical | chilled water flow, pump head (darcy-weisbach, swamee-jain, fittings, equipment drops), shaft power | darcy-weisbach, swamee-jain |

packets were written from the public sources above only.

expert tier (packets only, `difficulty: expert`): the rules come as clauses in a design basis table, not as
formulas, values come in mixed units, and each packet has 4 linked deliverables with a check that can fail and push
the pick up a size. sources per clause:

| task | clause in the design basis | public source |
|---|---|---|
| feeder_packet | design current: 125% continuous + 100% non-continuous; table ampacity >= that with no correction factors, and corrected ampacity >= the actual load | NEC 215.2(A)(1)(a) and (b) (public summaries, e.g. https://en.wikipedia.org/wiki/National_Electrical_Code) |
| feeder_packet | derating by ambient and grouping, voltage drop sqrt3 I R L at the actual load current | IEC 60364-5-52 method; https://en.wikipedia.org/wiki/Voltage_drop |
| storm_packet | rational method, time of concentration as inlet time plus pipe travel at full-flow velocity, pipes never smaller downstream | FHWA HEC-22 Urban Drainage Design Manual, ch. 3 and 6; https://en.wikipedia.org/wiki/Rational_method |
| floor_beam_packet | 1.4D, 1.2D + 1.6L | ASCE 7-22 2.3.1; https://en.wikipedia.org/wiki/Load_and_resistance_factor_design |
| floor_beam_packet | live load reduction L = L0 (0.25 + 4.57 / sqrt(KLL AT)), KLL = 2 interior beam, not below 0.5 L0, no reduction above 4.79 kPa or for assembly | ASCE 7-22 4.7.2-4.7.4 (SI form of 0.25 + 15/sqrt(KLL AT)) |
| floor_beam_packet | phi Mn = 0.9 Fy Zx, compact and braced | AISC 360-22 F2 (free download from aisc.org) |
| floor_beam_packet | unfactored deflection with the reduced live load: live <= span/360, dead + live <= span/240 | ASCE 7-22 appendix C / IBC table 1604.3 limits |
| pump_packet | Darcy-Weisbach, Swamee-Jain, minor losses, shaft power rho g Q H / eta | https://en.wikipedia.org/wiki/Darcy%E2%80%93Weisbach_equation, https://en.wikipedia.org/wiki/Darcy_friction_factor_formulae |
| pump_packet | 10% ageing allowance added to the pipe friction head loss (not to the roughness or fittings) | common design practice for old steel pipe |
| pump_packet | motor at least 1.15 x shaft power, IEC standard ratings | IEC 60072-1 preferred output ratings; common service-factor practice |

structural packets (v2, `engcalc/loads.py` and `engcalc/members.py`): the same packet shape, with the design basis
quoting the clause each step needs and calling out the edition traps (ASCE 7-22 pf has no Is, Kd moved out of qz).
scope follows the NCEES PE Civil: Structural exam spec (loads, then component design); every rule is from the public
standards text or published worked examples, cited in the tests. the eval split is `data/eval_struct.jsonl` (700
items, 25 per task and level).

| task | deliverables | basis |
|---|---|---|
| wind_mwfrs_packet | Kz, qh, windward and leeward wall pressure, net along-wind force and base moment | ASCE 7-22 26.10, 27.3 |
| seismic_elf_packet | Ta, period used, Cs with its bounds, base shear, k, roof force | ASCE 7-22 12.8.1-12.8.3 |
| snow_packet | pf, balanced depth, drift height and width, surcharge, lower roof joist moment | ASCE 7-22 7.3, 7.7, Eq 7.6-1 |
| diaphragm_packet | roof line load, diaphragm unit shear and chord force, panel pick, wall shear, hold-down | flexible diaphragm, ASD 0.6W / 0.7E, SDPWS-style capacity table |
| rc_beam_packet | Mu, As required, bars picked, phi Mn, eps_t | ACI 318-19 22.2, 9.6.1, 21.2 |
| footing_packet | plan size B, qu, required d by punching and one-way shear, phi Vc, clay settlement | ACI 318-19 22.5, 22.6; 2:1 spread, Cc log formula |
| steel_column_packet | reduced live load, Pu, KL/r, lightest W section or phi Pn | ASCE 7-22 4.7, AISC 360-22 E3 |

v3 packets, the four disciplines (`engcalc/civil2.py`, `electrical2.py`, `mechanical2.py`, `structural2.py`), eval
split `data/eval_v3.jsonl` (1700 items, 25 per task and level). every eval item was solved again by an independent
solver that saw only the prompt; the misses it found were fixed before the split was frozen. each task reproduces
published worked examples in its tests (sources in the test comments).

| task | deliverables (expert) | basis |
|---|---|---|
| shoring_packet | embedment, order length, max moment, section modulus after corrosion, sheet pick | Teng simplified cantilever sheet pile, Rankine, FS on Kp |
| compaction_packet | Proctor max dry density and optimum, oversize-corrected max, relative compaction, tests passing, lot verdict | ASTM D698/D1556/D4718 methods |
| spillway_packet | design flow, crest length, freeboard, exit velocity, riprap class | rational method, broad-crested weir, Isbash, HEC-23 classes |
| estimate_packet | cut by average end area, trench and bedding volumes, estimate, corrected bid, percent difference | unit price governs, average end area |
| foundation_select_packet | spread footing width, pier count, pier settlement, both costs, pick | Lawton and Fox aggregate pier method, 2:1 spread |
| fault_packet | terminal fault, bus faults with motors, interrupting ratings | Bussmann point-to-point, UL %Z tolerance |
| mv_cable_packet | load current, ampacity size, present worth of losses, economic size, voltage drop | duct bank derating, R and X drop, present worth |
| pv_interconnect_packet | penetration, fault share, screen 2, short-circuit ratio, voltage rise, pf setting | FERC SGIP 15% and 10% screens |
| transformer_packet | demand kVA, transformer, primary and secondary devices, conductor after voltage drop | NEC 220 demand, 450.3(B) |
| cooling_tower_packet | heat rejected, condenser flow, tower pick, evaporation, blowdown, make-up | cycles of concentration, range and approach |
| lcc_packet | LCC of three options, pick, SIR, simple payback | NIST Handbook 135, FEMP UPV factors |
| flushing_packet | flush flow, pump pick, volume, turnover time, chemical mass and volume | target velocity, dosing |
| fire_mesh_packet | heat release, D*, cell size, total cells, D*/dx and its class | FDS user guide, NUREG-1824 |
| steel_fire_packet | critical temperature, Ap/V, protected steel temperature, protection pick | EN 1993-1-2 step method, ISO 834 |
| roof_deck_packet | gravity load, gauge, diaphragm shear, final gauge, fastening | ASD combinations, deck and diaphragm tables |
| bolt_connection_packet | bolt group, block shear, weld, governing state, demand, bolt count | AISC 360-22 J3, J4, J2 |
| wind_cc_packet | qh with Ke, GCp, net pressure, clip uplift, clip pick | ASCE 7-22 ch. 30, log-linear GCp |

13 more packets are in the code and not in the sft-v3 training rows: water and environmental (`water.py`: treatment,
activated sludge, TR-55 runoff, Hazen-Williams), mechanical (`mechanical3.py`: cooling coil, refrigeration cycle, heat
exchanger, bearing and shaft), power (`power2.py`: relay coordination, ground grid, motor starting) and structural
(`structural3.py`: timber beam, steel beam lateral-torsional buckling). their eval split is `data/eval_v4.jsonl` (1300
items), solved again by independent prompt-only solvers like the others.

every table in a packet is our own illustrative table, not a copy of a code table: cable ampacities and resistances,
derating factors, IDF curves (generated per item from a fitted curve), live loads by use, glycol properties and pipe
inside diameters are plausible values in the right range, written for these problems. the steel section properties
are close to published W-shape values (public AISC/CISC shape data) but only the four numbers per section that the
problem uses.

Context: engineering evaluation is moving toward larger datasets and benchmarks shaped by practice, such as EngiBench
(single problems, three levels), EngDesign (design tasks checked by simulators) and PLE (long agent jobs in project
workspaces, across structural, civil, electrical and mechanical work). engcalc grows the same way across those four
disciplines, as seeded packets checked exactly, where every rule cites a public source. the v4 scope follows the public
NCEES PE exam specifications.

each task has easy / medium / hard. an item is a pure function of `(split, task, difficulty, idx)`, so the
eval is a fixed seed namespace (`eval`), training uses `train`, and fresh items come from any new namespace.

    python -m engcalc show --split demo --n 1
    python -m engcalc gen --split eval --n 25 --out eval.jsonl
    python -m engcalc gen --split train --n-by-diff easy=40 medium=60 hard=150 expert=300 --exclude eval.jsonl --out train.jsonl
    python -m engcalc score eval.jsonl preds.jsonl      # preds rows: {"id", "completion"}

grading: last `\boxed{}` in the completion, parsed as a number (commas, unicode minus, `a \times 10^{b}`
ok), correct when within 1% relative of the gold value. no partial credit, sign matters.

packets: the last `\boxed{}` per deliverable, read in order. numbers get the 1% check (table picks like a cable
size or pipe diameter 0.1%), a section designation is matched ignoring case, spaces and `x` vs `×`. an item counts
as right only when every deliverable is right (`acc`, the headline); `part_acc` counts deliverables.
table picks are kept at least 2% away from any table edge, so a 1% slip earlier cannot flip the pick.

`data/eval.jsonl` is the fixed eval set, **eval v2** (2026-12-07): split `eval`, 25 per task and difficulty, 1000
items (600 single-answer, 300 packets at easy / medium / hard, 100 expert packets). it rebuilds byte for byte from
`python -m engcalc gen --split eval --n 25 --out data/eval.jsonl` and is frozen by hash:

    sha256 6aab1893c61ebffc92c2eec690cacf619e84595ded1c40ebdef046ac7a2d6c6b  data/eval.jsonl

a later change to any generator that moves this hash makes a new eval version, with its own base run; nothing is
compared across versions. eval v1 (commit ae0135c) is kept in git history; base-v1 ran on it.

## data audit (2026-12-07)

every item of eval and train (5200 in v1, 5188 in v2) was solved again by independent solvers that read only the
question text, written without looking at the generators (one per task group: building packets, structural, electrical
and fluids). they also checked wording a careful engineer could read two ways, values outside normal practice, and
picks that sit near a table edge.

- gold answers: 0 wrong in v1 and 0 mismatches in v2 (all 5188).
- the one real defect: pump_packet expert said "roughness 0.045 mm, plus 10% for ageing", which reads as roughness
  x 1.1. the base model read it that way: 191 of 225 base-v1 head answers equal the gold minus the 10% friction
  allowance, which is why that cell scored 0.04-0.08 at every effort. v2 says "add 10% to the pipe friction head loss
  itself, not to the roughness".
- precision: answers rounded to 2 significant figures (2.2 for 2.224) failed the 1% check. every prompt now asks for
  at least 3 significant figures.
- code accuracy: feeder expert stacked the 125% with derating while citing NEC 215.2(A)(1); v2 applies (a) and (b)
  as the code writes them and takes voltage drop at the actual load. partition allowance moved from dead to live
  load (ASCE 7-22 4.3.2). floor beams now also check dead + live deflection against span/240, and say the deflection
  uses the reduced live load. glulam deflection says to ignore shear deformation (the only other ambiguity found).
- realism, v2 keeps only cases a designer would meet:
  - columns: KL/r at most 200 and critical stress under half of yield, so Euler really applies (v1 had KL/r up to
    1570);
  - beams: service deflection between span/2000 and span/180 (easy) or span/1500 and span/250 (hard), glulam bending
    stress under 24 MPa;
  - retaining walls: dry 15.5-19 kN/m^3, saturated weight from a porosity of 0.25-0.45;
  - motors: efficiency and pf rise with size, low voltage motors stop at a few hundred hp, capacitor targets at most
    0.95 (NEC 460.7);
  - pump pipe velocity 0.6-3.0 m/s, easy pump heads now include the chiller drop (v1 had heads of 0.05 m);
  - storm pipes at least 0.9 m/s flowing full (HEC-22 self-cleansing);
  - feeder voltage drop at most 5% where no limit is given; dc circuits drop ill-posed ones (a source node with no
    resistor, a node pushed past twice the supply, answers that hang on the fifth figure, answers under 0.1 mA or
    0.1 mW);
  - wall heat: no interface temperatures within 2 °C of zero (a 1% tolerance there is thousandths of a kelvin), and
    "engineering brick" instead of furnace fireclay; manning slopes print as "1 in 300", not 0.003333333333, and
    channel linings match their n.
- overlap: train vs eval 0 exact, 0 same-numbers, 0 near-duplicates (80% of an item's own numbers shared; `gen
  --exclude` now drops those, 12 in v2).
- the solvers and their reports are not committed (tmp/claude/data-audit); the checks that matter run in the tests.

## running a model

serve with the recipe chat template and the reasoning parser, so the reasoning comes back apart from the answer
(only the answer text is graded):

    vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
      --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
      --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer

    VLLM_SERVER_URL=http://host:8000 python -m engcalc.evaluate --items data/eval.jsonl \
      --effort high --seed 0 --out runs/base-high-s0

`--effort` goes to the template as `reasoning_effort` (low / medium / high, `none` sends nothing and the template
falls back to high). each request gets its own seed derived from `--seed` and the item id. the run dir holds
`preds.jsonl` (rerun the same command to resume or retry failures), `summary.json` and `config.json`; the table
gives accuracy, mean and p90 reasoning tokens, output tokens, truncation and missing-box rates per task and level.
reasoning tokens come from `usage.completion_tokens_details` when the server reports them, else from `/tokenize`
on the reasoning text. defaults: temperature 0.6, top_p 0.95, max_tokens 32768 (serve with --max-model-len 33792), 64 requests in
flight. the same sampling settings are used for the base and the trained model.

submitted eval: the organizers give one run of our eval (one seed, grading included) 2 hours on the gpu we ask
for. the submitted `eval_command` is the 1000 items of eval v2, one seed per run (the organizers pass --seed 0, 1, 2):

    python -m engcalc.evaluate --items data/eval.jsonl --effort low --seed $SEED --time-budget 100 --grace 5 --out runs/submit-s$SEED

it runs at low effort because that is the headline: base low vs ours low. result.value and result.baseline in
submission.yaml are `ALL/all` acc at low over seeds 0-2. the claim "trained low >= base high" and its token counts go
in the writeup and SUBMISSION.md, with the same command at `--effort high` beside it so anyone can rerun the base
high number. the command never runs both levels.

no new request starts after `--time-budget` minutes, and requests still in flight are cut at budget + grace
(timeouts and retries are capped to that), so the run ends by about 105 minutes even if the server hangs. the
number we report is `summary.json` -> `"ALL/all"` -> `acc`: every item counts, and an item that failed or was cut
counts as wrong, so a cut run cannot look better than it is (`missing` says how many). `part_acc` beside it is the
per-deliverable share. `plan_base_eval.py` prints the expected minutes per gpu: ask for h200 or b200 (about 37
and 22 min at our token guesses, still under the limit if tokens double); h100 is tight and an rtx pro 6000 too
slow.
the 3 levels x 3 seeds run stays our internal eval.

## training data

the train split is its own seed namespace, built with the eval excluded, so no training question equals an eval
question (the same task can only meet the same parameters by chance, under 0.5% for two independent splits, and
`--exclude` removes those too, plus near-duplicates):

    python -m engcalc gen --split train --n-by-diff easy=40 medium=60 hard=150 expert=300 --exclude data/eval.jsonl \
        --out data/train.jsonl     # 4188 items in v2, sha256 ce7b128cd45d21de9433b256474954ac72a6226581dd0064ac23f9419fd3ef60

it is not committed: it rebuilds byte for byte from the command. organizers' fresh items come from a namespace we
never trained on.

sft rows come from rejection sampling: run the base model over the train items with `engcalc.evaluate` (several
seeds), then keep only replies graded fully correct and not cut at `max_tokens`:

    python -m engcalc.sft --items data/train.jsonl --runs runs/rs-s0 runs/rs-s1 runs/rs-s2 \
        --exclude data/eval.jsonl --pick shortest --k 1 --out data/sft.jsonl

a row is `{"messages": [user prompt, assistant {reasoning_content, content}], "reasoning_effort", "id", "task",
"difficulty", "data_source", "sampled_by"}`, the shape halo's `scripts/training/sft.py` takes with
`conversation_field: messages` and `reasoning_effort_field: reasoning_effort`. the glimmer effort template writes
`reasoning_content` as the `to=self` reasoning segment (checked in `tests/test_halo_env.py`), so a trace trains as
reasoning, not answer text. `--pick shortest` keeps the shortest correct reply per item, `--label-effort medium`
writes rows under a lower level than they were sampled at (the short-reasoning variant), and `--exclude` refuses a
training item that matches an eval question. `data_source` and `sampled_by` are the provenance columns for the
judges' data review. `configs/sft-glimmer-engcalc-lora.yaml` is the glimmer lora recipe with this data
(`max_length` 17408; longer rows are dropped by halo, not cut). evals sample up to 32768 tokens, but sft rows are
built with `--pick shortest --max-completion-tokens 16000`, so every kept row (prompt under 1k tokens plus at most
16k of reasoning and answer) fits 17408 and none is silently dropped; a correct reply longer than that is not a
trace we want to teach anyway.

contamination note: items are templated, so a text near-duplicate check (minhash and the like) will rate a train
item and an eval item of the same task as near-duplicates even when every number differs. the real check is
exact-parameter overlap, plus a near-duplicate check on each item's own numbers (80% shared with one item of the same
task). `python -m engcalc.overlap a.jsonl b.jsonl` counts both: the v2 train split (4188 items) shares 0 items with
eval v2 on either check (2026-12-07). against a fresh 1000-item split (`fresh`) it finds 1 exact match by chance (a
column easy item; that cell has a small parameter space) and 6 near-duplicates, which is the chance rate for
independent namespaces.

general mix (~14% of rows), so engineering training does not wear down everything else. prompts only; Glimmer
writes every reply, sampled in the same run (stage `general`):

| source | license | rows | how |
|---|---|---|---|
| OpenAssistant/oasst2 @ 179dd21 | apache-2.0 | 600 | first-turn English prompts written by people: `synthetic` false, not deleted, passed review, 20-2000 chars, toxicity < 0.1, deduped; 4871 pass the filters, 600 drawn with seed `general-v1`. rows alternate low / medium effort by item |
| openai/gsm8k main train @ 740312a | MIT | 200 | math word problems; the reply is kept only when its boxed number equals the dataset answer |

`python -m engcalc.general --oasst2 <train.parquet> --gsm8k <train.parquet> --out data/general.jsonl` rebuilds the
prompt file from those revisions (needs pyarrow); only `data/general_ids.json` (the chosen ids) is committed. every
row keeps a `data_source` with dataset, revision, row id and license.

left out, and why: google/IFEval (apache-2.0, but a likely benchmark in the organizers' general check, so training on
it would contaminate that check); HuggingFaceH4/ultrachat_200k (MIT, but its prompts come from gpt-3.5-turbo
sessions, which brings OpenAI's terms on outputs into it); databricks/databricks-dolly-15k (CC BY-SA 3.0, the
share-alike would bind our dataset's license); glaiveai/glaive-function-calling-v2 (apache-2.0, held back: its card
does not say how it was made; added only if the general check shows a tool-use drop); anything non-commercial or with
a no-LLM-training clause (OpenStax, see the real set).

rejection sampling (`engcalc/rs.py`, run on modal with `modal_eval.py --plan rs`, needs data/train.jsonl built
first): low effort x4 seeds on every train item; medium x2 on hard and expert; high x2 on items no sample solved;
then one medium gold-hint retry (STaR rationalization) on what is left. replies are kept only when fully correct,
not cut at max_tokens, and not leaning on the hint; the hinted reply is trained against the plain prompt.
`tests/test_rs_dryrun.py` runs the stages and the row builder end to end against a fake server.

## halo grpo

halo's online grpo grades with an exact `\boxed{}` match, so the 1% check runs as an async grpo environment
instead. `halo_env/engcalc_env.py` subclasses the closed-book `ExamQAEnvironment`, registers
`environment_type: engcalc`, grades with `engcalc.check` and splits metrics by task and difficulty. data:
`python -m engcalc gen --split train --n 2000 --exclude data/eval.jsonl --halo --out train.jsonl`, with
`context_fields: [rtol, task, difficulty, parts]`. packet rows reward the share of deliverables right. launch
`halo_env/train_engcalc.py` in place of the stock script.

`tests/test_halo_env.py` drives it through halo's own registry and episode loop on cpu (no gpu, no docker): it
needs a halo checkout on `HALO_DIR` and halo's python deps from `tests/halo-requirements.txt`:

    HALO_DIR=../../reference/halo uv run --no-project --python 3.12 \
        --with-requirements tests/halo-requirements.txt pytest -q tests/test_halo_env.py

without `HALO_DIR` it skips, so the plain test run stays numpy + pytest only.

## tests

tests re-derive every gold answer from the question text alone, mostly by a different method (numeric beam
integration, numpy mna for circuits, phasor check of the capacitor, numeric pressure integration, finite volume
conduction). packets are re-solved from their tables and memo text (tests/test_packets.py):

    uv run --no-project --with numpy --with pytest pytest -q tests

the package itself is stdlib only; the tests need numpy and pytest, which the system python here lacks, hence uv
(set `UV_CACHE_DIR` to a scratch dir if the default cache is not writable). they also cover the eval runner against
a fake server and check that items are identical across processes.
    ENGCALC_N=500 uv run --no-project --with numpy --with pytest pytest -q tests -k independent

smoke gate: `tests/smoke/smoke_ids.json` fixes one eval item per task x level (40), and `tests/smoke/recorded.jsonl`
holds the base model's replies to them at low, medium and high (base-v1, seed 0). `tests/test_smoke_gate.py` replays
them through the grader on every test run, free: it fails if a smoke item's question or answer moves or a recorded
verdict flips (loosening the tolerance to 5% flips 7 of 120). a change meant to do that re-records from a new run and
says why.

hand check: `data/hand_check.md`, 20 random eval items worked from the question text alone, 20 of 20 agree.

run log: `runs/LOG.md` (the only tracked file under runs/), one row per model run with date, commit, effort, seed,
accuracy, tokens, minutes, $ from the modal bill and $ per completed item; `python -m engcalc.runlog` appends a run.

## real set

`data/real.jsonl`: 60 worked examples from public-domain US government manuals, scored as their own column (task
`real`, difficulty = engineering area). each row is the manual's own example: the numbers and setup are the
source's, the question is rewritten in our words in the boxed format, and every row carries `source`, `where`
(example number, section, pdf and printed page), `url`, `license`, `source_line` (the line in the solution that
prints the answer) and `source_value` (the printed answer).

| source | rows | license |
|---|---|---|
| FHWA HEC-22 Urban Drainage Design Manual, 3rd ed. (FHWA-NHI-10-009, 2009, rev. 2013) | 14 | public domain (US government work) |
| FHWA HDS-4 Introduction to Highway Hydraulics (1997) | 6 | public domain |
| DOE-HDBK-1012/2-92 and /3-92 Thermodynamics, Heat Transfer, and Fluid Flow | 15 | public domain |
| DOE-HDBK-1011/1, /3, /4-92 Electrical Science | 8 | public domain |
| FHWA-NHI-06-088 Soils and Foundations Reference Manual, Vol. I (2006) | 9 | public domain |
| NASA TM X-73305 Astronautic Structures Manual, Vol. I (1975) | 8 | public domain |

by area: hydraulics 20, geotechnical 9, heat transfer 8, electrical 8, structures 8, fluid flow 7.

how each answer was checked: every row was recomputed independently from its stated inputs. all 60 agree with the
printed answer within 1% except HEC-22 example 4-1 (spread printed as 2.7 m, exact 2.73 m). the expected `answer` is
the full-precision recompute, so the manuals' rounding (up to 0.65% elsewhere) does not eat into the 1% tolerance;
`source_value` keeps what the manual prints. known slips in the sources are noted per row (HEC-22 Ex 3-7 uses
1.12 km2 for a 1.2 km2 area in its working, HDS-4 Ex 4.1 prints a discharge unit as m2/s, NHI Ex 6-3 writes Ka =
0.33 but computes with 1/3, the DOE water hammer example has a 0.08% arithmetic slip). examples whose answer comes
only from a chart, or whose printed answer is off by more than 1%, were left out.

openstax was on the first source list but is excluded: its pages are now CC BY-NC-SA 4.0 and forbid use in training
or ingestion into language models without written permission. the downloaded pdfs live only under tmp/ and are
never committed; only our rewritten rows and the citations are.

these manuals are public and old, so the base model may well have seen them in pretraining. the real set is a
realism column (do trained gains carry over to textbook-style problems written by someone else), never the
headline.

run it like the eval: `python -m engcalc.evaluate --items data/real.jsonl --effort high --seed 0 --out runs/real-high-s0`.
