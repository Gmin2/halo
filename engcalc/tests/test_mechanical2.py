"""Mechanical / fire packets: every cell builds, helpers match published worked examples, items are seeded."""

import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engcalc.mechanical2 as M  # noqa: E402
from engcalc import DIFFICULTIES, make_item, make_split, score  # noqa: E402

MECH = ["cooling_tower_packet", "lcc_packet", "flushing_packet", "fire_mesh_packet", "steel_fire_packet"]

PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 6)}


@pytest.mark.parametrize("name", MECH)
@pytest.mark.parametrize("diff", DIFFICULTIES)
def test_cells_build(name, diff):
    items = make_split("test", 200, [name], [diff])
    assert len(items) == 200
    lo, hi = PARTS[diff]
    for it in items:
        assert lo <= len(it["parts"]) <= hi, it["id"]
        assert "Table 0: design basis" in it["question"]
        for p in it["parts"]:
            if p["kind"] == "num":
                assert math.isfinite(p["answer"]) and p["answer"] > 0, (it["id"], p)
            else:
                assert p["answer"] in it["question"], it["id"]
        assert len(it["prompt"]) / 3 < 1024, it["id"]


def test_picks_are_spread():
    for name, diffs in (("cooling_tower_packet", ["medium", "hard", "expert"]), ("lcc_packet", ["medium", "hard"]),
                        ("lcc_packet", ["expert"]), ("flushing_packet", ["medium", "hard"]),
                        ("flushing_packet", ["expert"]), ("fire_mesh_packet", ["hard"]),
                        ("fire_mesh_packet", ["expert"])):
        picks = [p["answer"] for it in make_split("spread", 120, [name], diffs) for p in it["parts"]
                 if p["kind"] == "pick"]
        top = Counter(picks).most_common(1)[0][1]
        assert top / len(picks) < 0.5, (name, diffs, Counter(picks))
    thick = Counter(it["answer"][-1] for it in make_split("spread", 120, ["steel_fire_packet"], ["expert"]))
    assert thick.most_common(1)[0][1] / 120 < 0.5, thick


def test_picks_hold_together():
    for it in make_split("sane", 100, ["cooling_tower_packet"], ["medium", "hard", "expert"]):
        w = it["work"]
        assert w["need"] <= w["model"] < 1.5 * w["need"], it["id"]
    for it in make_split("sane", 100, ["lcc_packet"], ["medium", "hard", "expert"]):
        lccs = it["work"]["lccs"]
        best = "ABC"[lccs.index(min(lccs))]
        assert best in it["answer"], it["id"]
        assert sorted(lccs)[1] > 1.02 * min(lccs)
    for it in make_split("sane", 100, ["steel_fire_packet"], ["expert"]):
        w = it["work"]
        assert w["row"] >= w["apv"] and w["col"] <= w["tcr"] and w["board"] >= w["need"], it["id"]
        assert abs(w["apv"] / w["row"] - 1) > 0.02 and abs(w["tcr"] / w["col"] - 1) > 0.02
    for it in make_split("sane", 100, ["steel_fire_packet"], ["hard"]):
        temps, crit = it["work"]["temps"], it["answer"][-1] * 60
        assert temps[0] < max(temps) and it["work"]["t0"] < crit <= it["work"]["t0"] + 30 * (len(temps) - 1)
    for it in make_split("sane", 100, ["fire_mesh_packet"], ["hard", "expert"]):
        r = it["work"]["ratio"]
        assert all(abs(r / e - 1) > 0.02 for e in (4, 10, 16)), it["id"]


def test_thickness_table_is_safe():
    # the tabulated thickness keeps the steel at or under the column temperature at the rating time, one mm less does not
    product = M.PRODUCTS[0]
    tab = M.thickness_table(product, 60)
    _, lam, rho, cp = product
    for (apv, tcr), dp in list(tab.items())[::7]:
        assert M.protected_temp_at(60, apv, dp / 1000, lam, rho, cp) <= tcr
        assert M.protected_temp_at(60, apv, (dp - 1) / 1000, lam, rho, cp) > tcr


# --- determinism and grading

def test_same_seed_same_item():
    for name in MECH:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.mechanical2; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % MECH)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, MECH)))


def test_graded_like_other_packets():
    for name in MECH:
        for d in DIFFICULTIES:
            it = make_item(name, "eval", d, 1)
            boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer'] * (1.0004 if p['rtol'] < 0.01 else 1.004):.8g}"
                     for p in it["parts"]]
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0, it["id"]
            boxes[-1] = "1"
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0


# --- cooling tower

def test_tower_calculator_academy_example():
    # https://calculator.academy/cooling-tower-capacity-calculator example 2: 600 gpm, 10 F range, 4 cycles,
    # drift 0.005%: E = 0.00085 x 600 x 10 = 5.1 gpm, D 0.03, B = 5.1/3 - 0.03 = 1.67, M 6.8 gpm, 9,792 gal/day
    e = M.evaporation(600, 10)
    assert e == pytest.approx(5.1)
    b, m = M.water_balance(e, 600 * 0.00005, 4)
    assert b == pytest.approx(1.67, abs=0.005)
    assert m == pytest.approx(6.8)
    assert m * 1440 == pytest.approx(9792)


def test_tower_pharmacheme_example():
    # https://www.pharmacheme.in/articles/cooling-tower-calculations: 500 m^3/h, range 5 C, COC 4, drift 0.02%:
    # E = 0.00085 x 1.8 x 500 x 5 = 3.8, D 0.1, B 1.2, M 5.1 m^3/h, about 122 m^3/day; heat 2,907 kW at cp 4.186
    e = M.evaporation(500, 5, si=True)
    assert e == pytest.approx(3.825)
    b, m = M.water_balance(e, 0.0002 * 500, 4)
    assert b == pytest.approx(1.175) and m == pytest.approx(5.1)
    assert m * 24 == pytest.approx(122, abs=1)
    assert M.condenser_flow_ls(2907, 5, cp=4.186) * 3.6 == pytest.approx(500, rel=0.001)


def test_tower_rules():
    # 3 gpm per ton at a 10 F range: 1 ton of cooling at COP 4 rejects 15,000 Btu/h
    assert M.heat_rejection(12000, 4) == 15000
    assert M.condenser_flow_gpm(15000, 10) == pytest.approx(3)
    assert M.tower_factor(78, 7) == 1.0 and M.range_factor(10, 10) == 1.0
    # capacity grows with approach and wet bulb, falls with range
    assert M.tower_factor(78, 5) < 1 < M.tower_factor(78, 10) and M.tower_factor(72, 7) < 1 < M.tower_factor(82, 7)
    assert M.range_factor(8, 10) > 1 > M.range_factor(14, 10)


# --- life-cycle cost

def test_lcc_nist_factors():
    # NISTIR 6806 (https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=860059), d = 3.3%: UPV(10) 8.40,
    # UPV*(10, e 2%) 9.33, SPV(12) 0.677, SPV(20) 0.522, UPV(20) 14.47, UPV(15) 11.68, SPV(15) 0.614
    d = 0.033
    assert M.upv(d, 10) == pytest.approx(8.40, abs=0.005)
    assert M.upv_star(d, 0.02, 10) == pytest.approx(9.33, abs=0.01)
    assert M.spv(d, 12) == pytest.approx(0.677, abs=5e-4)
    assert M.spv(d, 20) == pytest.approx(0.522, abs=5e-4)
    assert M.upv(d, 20) == pytest.approx(14.47, abs=0.005)
    assert M.upv(d, 15) == pytest.approx(11.68, abs=0.005)
    assert M.spv(d, 15) == pytest.approx(0.614, abs=5e-4)
    # zero escalation turns UPV* into UPV
    assert M.upv_star(d, 0.0, 20) == pytest.approx(M.upv(d, 20))


def test_lcc_nist_controls_example():
    # NISTIR 6806 controls and economizer alternative: 110,000 first, fan 12,500 at year 12, residual 3,700 at 20,
    # electricity 13,000/yr x UPV* 12.99, OM&R 8,000 x UPV 14.47: LCC 401,161 (the slide rounds each factor)
    d = 0.033
    alt = M.lcc(110000, 13000 * 12.99, 8000 * 14.47, 12500 * 0.677, 3700 * 0.522)
    assert alt == pytest.approx(401161, abs=2)
    assert M.lcc(110000, 13000 * 12.99, 8000 * M.upv(d, 20), 12500 * M.spv(d, 12), 3700 * M.spv(d, 20)) == \
        pytest.approx(401161, rel=0.001)
    # SIR against the base case: (259,800 + 101,290 - 168,870 - 115,760) / (116,531 - 109,297) = 10.6
    base = {"energy": 259800, "maint": 101290, "first": 103000, "repl": 8124, "resid": 1827}
    new = {"energy": 168870, "maint": 115760, "first": 110000, "repl": 8462, "resid": 1931}
    assert M.sir(base, new) == pytest.approx(10.6, abs=0.05)


def test_lcc_nist_furnace_exercise():
    # NISTIR 6806 exercise A2, 15 years at 3.3%: oil 4,500 + 50/0.82 x 8 x 10.66 + 100 x 11.68 - 500 x 0.614 = 10,561;
    # gas 5,000 + 50/0.83 x 8 x 10.16 + 75 x 11.68 - 1,000 x 0.614 = 10,158; SIR of gas over oil 3.09
    oil = M.lcc(4500, 50 / 0.82 * 8 * 10.66, 100 * 11.68, 0, 500 * 0.614)
    gas = M.lcc(5000, 50 / 0.83 * 8 * 10.16, 75 * 11.68, 0, 1000 * 0.614)
    assert oil == pytest.approx(10561, abs=2) and gas == pytest.approx(10158, abs=2)
    s = M.sir({"energy": 50 / 0.82 * 8 * 10.66, "maint": 1168, "first": 4500, "repl": 0, "resid": 307},
              {"energy": 50 / 0.83 * 8 * 10.16, "maint": 876, "first": 5000, "repl": 0, "resid": 614})
    assert s == pytest.approx(3.09, abs=0.02)


# --- flushing

def test_flush_flow_and_volume_examples():
    # https://watercalculator.us/calculators/flow/volumetric-flow-rate-calculator: 4 in (0.1016 m) at 5 ft/s = 195.8 gpm,
    # 12.36 L/s
    assert M.flush_flow_gpm(5, 4.0) == pytest.approx(195.8, abs=0.1)
    assert M.flush_flow_ls(5 * 0.3048, 101.6) == pytest.approx(12.36, abs=0.01)
    # https://www.subcontractorhub.com/tools/pipe-volume-calculator: 2 in Schedule 40 (ID 2.067) 100 ft holds 17.4 gal,
    # 4 in (ID 4.026) 0.66 gal/ft, and 1 in ID is 0.0408 gal/ft
    assert M.pipe_volume_gal(2.067, 100) == pytest.approx(17.4, abs=0.05)
    assert M.pipe_volume_gal(4.026, 1) == pytest.approx(0.66, abs=0.005)
    assert M.pipe_volume_gal(1.0, 1) == pytest.approx(0.0408, abs=5e-5)
    assert M.pipe_volume_l(102.3, 1) * 1 == pytest.approx(M.pipe_volume_gal(102.3 / 25.4, 1 / 0.3048) * 3.785412,
                                                          rel=1e-4)


def test_dose_example():
    # https://wateroperatorpracticetest.com/calculators/dosage: 2 mg/L into 3 MGD = 50.04 lb of chlorine,
    # 400.3 lb of 12.5% sodium hypochlorite, which at SG 1.16 is 400.3 / (8.34 x 1.16) = 41.4 gal
    assert M.dose_lb(2, 3e6, 1.0) == pytest.approx(50.04)
    lb = M.dose_lb(2, 3e6, 0.125)
    assert lb == pytest.approx(400.3, abs=0.05)
    assert lb / (8.34 * 1.16) == pytest.approx(41.4, abs=0.05)
    # the SI form agrees: 1 mg/L in 1000 L is 1 g
    assert M.dose_kg(1, 1000, 1.0) == pytest.approx(0.001)


# --- fire mesh

def test_dstar_fdstutorial_example():
    # https://fdstutorial.com/fds-mesh-sensitivity-analysis-example: 1000 kW gives D* 0.959 m; a 30 x 10 x 8 m domain at
    # D*/dx 4, 10, 16 has 126 x 42 x 34, 313 x 105 x 84 and 501 x 167 x 134 cells
    ds = M.d_star(1000)
    assert ds == pytest.approx(0.959, abs=5e-4)
    for ratio, n in ((4, (126, 42, 34)), (10, (313, 105, 84)), (16, (501, 167, 134))):
        assert M.cells([30, 10, 8], ds / ratio) == n[0] * n[1] * n[2]


def test_dstar_table():
    # https://www.fds-cloud-simulation.com/en/guides/fds-cell-size-d-star: 0.5, 2.5, 5, 10, 25, 50 MW. its 2.5 MW row
    # prints 1.39 m where the formula gives 1.383, so the rows are only held to 0.6%
    for q, ds in ((500, 0.73), (2500, 1.39), (5000, 1.83), (10000, 2.42), (25000, 3.49), (50000, 4.60)):
        assert M.d_star(q) == pytest.approx(ds, rel=0.006), q
    assert [M.mesh_class(r) for r in (3.9, 4, 9.9, 10, 15.9, 16)] == [
        "too coarse", "coarse", "coarse", "moderate", "moderate", "fine"]
    # 353 / T matches the fixed 1.204 kg/m^3 at 293 K
    assert 353 / 293 == pytest.approx(1.204, abs=0.001)


# --- steel in fire

def test_iso834_points():
    # EN 1991-1-2 3.2.1, the values quoted with the JRC examples: 841.8, 945.3, 1006.0, 1049.0 C at 30 to 120 min
    assert [round(M.iso834(t), 1) for t in (30, 60, 90, 120)] == [841.8, 945.3, 1006.0, 1049.0]


def _section(name):
    return next(s for s in M.SECTIONS if s[0] == name)


def test_section_factors_jrc():
    # JRC Eurocodes fire workshop (https://eurocodes.jrc.ec.europa.eu/sites/default/files/2022-06/2012_11_WS_fire.pdf)
    # IPE360 4 sides Am/V 186, box 146, ksh 0.706; HEB300 4 sides 116 and 80; HEA360 3 sides 107 and 70
    ipe = _section("IPE360")
    amv = M.section_factor(M.perimeter(ipe), ipe[6])
    box = M.section_factor(M.box_perimeter(ipe), ipe[6])
    assert amv == pytest.approx(186, abs=0.5) and box == pytest.approx(146, abs=0.5)
    assert 0.9 * box / amv == pytest.approx(0.706, abs=0.001)
    heb = _section("HEB300")
    assert M.section_factor(M.perimeter(heb), heb[6]) == pytest.approx(116, abs=0.5)
    assert M.section_factor(M.box_perimeter(heb), heb[6]) == pytest.approx(80, abs=0.6)
    hea360 = ("HEA360", 350, 300, 10, 17.5, 27, 142.8, 2088)
    assert M.section_factor(M.perimeter(hea360, 3), hea360[6]) == pytest.approx(107, abs=0.5)
    assert M.section_factor(M.box_perimeter(hea360, 3), hea360[6]) == pytest.approx(70, abs=0.5)
    # catalogue perimeter of IPE300 is 1.160 m^2/m
    assert M.perimeter(_section("IPE300")) == pytest.approx(1160, abs=1)


@pytest.mark.parametrize("kam,crit,minutes", [
    (0.706 * 186, 658, 15 + 54 / 60),   # example 2, IPE360 to 658 C: 15 min 54 s
    (0.589 * 107, 639, 22.75),          # example 3, HEA360 three sides to 639 C: 22 min 45 s
    (0.621 * 116, 560, 18 + 10 / 60),   # example 4, HEB300 column to 560 C: 18 min 10 s
])
def test_unprotected_heating_jrc(kam, crit, minutes):
    # same method as the packet basis (mean gas temperature over the step, ca 600), with the JRC 3 s step
    temps = M.heat_path(lambda th, t, d: M.unprotected_step(th, t, d, kam), 0.0, 20.0, 3, 800)
    assert M.time_to(temps, 0.0, 3, crit) / 60 == pytest.approx(minutes, rel=0.003)


def test_protected_heating_jrc():
    # JRC example 1 protected: 10 mm spray, rho 350, cp 1200, lambda 0.12, Ap/V 163: phi 0.145, about 643 C at 60 min
    assert M.protected_phi(163, 0.010, 350, 1200) == pytest.approx(0.145, abs=5e-4)
    assert M.protected_temp_at(60, 163, 0.010, 0.12, 350, 1200, dt=3) == pytest.approx(643, abs=1.5)


def test_protected_heating_tem_journal():
    # Yakov, TEM Journal 4(1) 2015 (https://www.temjournal.com/content/41/08/temjournal4108.pdf): Ap/V 300, 20 mm
    # gypsum (cp 1700, rho 800, lambda 0.2), ISO 834: 614.3 C at 60 min by step method (its ca varies with temperature,
    # ours is the constant 600, so only within 1%)
    assert M.protected_temp_at(60, 300, 0.020, 0.2, 800, 1700, dt=3) == pytest.approx(614.3, rel=0.01)


def test_critical_temperature_jrc():
    # EN 1993-1-2 4.22 as used in the JRC examples: mu0 0.308 gives 660 C, 0.262 gives 684 C
    assert M.critical_temp(0.308) == pytest.approx(660, abs=1)
    assert M.critical_temp(0.262) == pytest.approx(684, abs=1)
