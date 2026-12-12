"""Civil packets: every cell builds, helpers match published worked examples, items are a pure function of the seed."""

import importlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engcalc import DIFFICULTIES, make_item, make_split, score  # noqa: E402
from engcalc.core import TASKS  # noqa: E402

CIVIL = ["shoring_packet", "compaction_packet", "spillway_packet", "estimate_packet", "foundation_select_packet"]
C = None


@pytest.fixture(autouse=True, scope="module")
def _registry():
    # importing civil2 registers its tasks for the whole pytest process. until the package imports it, register them
    # only while these tests run, so suites that build every task at collection see what a fresh process sees
    global C
    before = set(TASKS)
    C = importlib.import_module("engcalc.civil2")
    yield
    for name in CIVIL:
        if name not in before:
            TASKS.pop(name, None)


PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 6)}


@pytest.mark.parametrize("name", CIVIL)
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
                assert p["answer"] and p["answer"] in it["question"], (it["id"], p)
        # room for 16k of output inside max-model-len 17408, as for the other packets
        assert len(it["prompt"]) / 3 < 1024, (it["id"], len(it["prompt"]))


def test_picks_are_spread():
    for name, diffs in (("shoring_packet", ["hard"]), ("shoring_packet", ["expert"]), ("spillway_packet", ["expert"])):
        picks = [a for it in make_split("spread", 150, [name], diffs) for a in it["answer"] if isinstance(a, str)]
        top = Counter(picks).most_common(1)[0][1]
        assert top / len(picks) < 0.5, (name, diffs, Counter(picks).most_common(4))
    # two-way picks: as even as the draw allows, never a coin a model can call blind
    for name, diffs in (("compaction_packet", ["expert"]), ("foundation_select_packet", ["hard"]),
                        ("foundation_select_packet", ["expert"])):
        picks = [a for it in make_split("spread", 300, [name], diffs) for a in it["answer"] if isinstance(a, str)]
        top = Counter(picks).most_common(1)[0][1]
        assert top / len(picks) < 0.56, (name, diffs, Counter(picks))


def test_pick_edges_are_clear():
    for it in make_split("edges", 100, ["shoring_packet"], ["hard", "expert"]):
        assert it["work"]["margin"] > 0.019, it["id"]
    for it in make_split("edges", 100, ["foundation_select_packet"], ["hard", "expert"]):
        w = it["work"]
        if w["ok1"] and w["ok2"]:
            assert abs(w["cost1"] / w["cost2"] - 1) > 0.035, it["id"]
        assert w["n"] >= 2 and 0.12 <= w["ra"] <= 0.45
    for it in make_split("edges", 100, ["spillway_packet"], ["expert"]):
        assert it["work"]["margin"] > 0.029, it["id"]


def test_answers_hang_together():
    for it in make_split("sane", 60, ["spillway_packet"], ["medium", "hard", "expert"]):
        w = it["work"]
        assert w["L_req"] <= it["answer"][1] and w["q_es"] <= w["q_in"]
    for it in make_split("sane", 60, ["foundation_select_packet"], ["medium", "hard", "expert"]):
        w = it["work"]
        assert w["B2"] <= w["B1"] and w["q_g"] > 0
    for it in make_split("sane", 60, ["estimate_packet"], ["hard", "expert"]):
        w = it["work"]
        assert w["corrected"] != w["submitted"] and w["errors"]
    for it in make_split("sane", 60, ["compaction_packet"], ["expert"]):
        w = it["work"]
        passing = sum(r[1] for r in w["results"])
        assert it["answer"][4] == passing
        rc_min = int(it["question"].split("no test has RC below ")[1][:2])
        accept = len(w["results"]) - passing <= 1 and all(r[2] >= rc_min for r in w["results"])
        assert (it["answer"][5] == "ACCEPT") == accept


# --- shoring

def test_rankine():
    ka, kp = C.rankine(30)
    assert ka == pytest.approx(1 / 3) and kp == pytest.approx(3)
    assert C.rankine(32)[0] == pytest.approx(0.3073, abs=5e-5)


# https://reuven.tools/tools/sheet-pile-wall worked example: H 5 m dry sand, gamma 18, phi 30, FS 1, factor 1.3:
# d0 4.629 m, D 6.018 m, zero shear 2.5 m below the dredge line, Mmax 281.25 kN-m/m
def test_sheet_pile_reuven():
    ka, kp = C.rankine(30)
    d0, x, m = C.sheet_pile(5, ka, kp, 18, 18, None)
    assert d0 == pytest.approx(4.629, abs=5e-4)
    assert 1.3 * d0 == pytest.approx(6.018, abs=1e-3)
    assert x == pytest.approx(2.5, rel=1e-6)
    assert m == pytest.approx(281.25, rel=1e-6)


# https://pilebuck.com/basic-configuration-sheet-pile-design-analysis: phi 30, gamma 109.2 pcf, h 10 ft, Kp / 1.5:
# d 12.2 ft, 14.6 ft after the 20% increase, Mmax 17,325 ft-lb/ft
def test_sheet_pile_pilebuck():
    ka, kp = C.rankine(30)
    d0, x, m = C.sheet_pile(10, ka, kp / 1.5, 109.2, 109.2, None)
    assert d0 == pytest.approx(12.2, abs=0.05)
    assert 1.2 * d0 == pytest.approx(14.6, abs=0.1)
    assert m == pytest.approx(17325, abs=5)


# https://rischio.io/blog/sheet-piling: H 4 m sand, gamma 18, phi 32, AASHTO factors 1.50 on Ka and 0.75 on Kp:
# Do 5.38 m, D 6.46 m, zero shear 3.07 m, Mmax 276.7 kN-m/m, Z 892 cm^3/m at 0.9 x 344.8 MPa
def test_sheet_pile_rischio_lrfd():
    ka, kp = C.rankine(32)
    d0, x, m = C.sheet_pile(4, 1.5 * ka, 0.75 * kp, 18, 18, None)
    assert d0 == pytest.approx(5.38, abs=0.005)
    assert 1.2 * d0 == pytest.approx(6.46, abs=0.005)
    assert x == pytest.approx(3.07, abs=0.005)
    assert m == pytest.approx(276.7, abs=0.1)
    assert m * 1000 / (0.9 * 344.8) == pytest.approx(892, abs=1)


def test_active_pressure_against_numeric_integration():
    # water table, buoyant weight below it and a surcharge, against a midpoint sum
    ka, g, gs, hw, q, depth = 0.3, 18.0, 10.2, 1.7, 12.0, 9.3
    n = 200000
    dz = depth / n
    f = m = 0.0
    for i in range(n):
        z = (i + 0.5) * dz
        p = ka * (C.eff_stress(z, g, gs, hw) + q)
        f += p * dz
        m += p * dz * (depth - z)
    ff, mm = C.active_fm(depth, ka, g, gs, hw, q)
    assert ff == pytest.approx(f, rel=1e-7) and mm == pytest.approx(m, rel=1e-6)


def test_sheet_pile_wet_balances():
    # at D0 the two toe moments are equal; at x the two forces are equal
    ka, kp = C.rankine(31)
    H, g, gs, hw, q = 4.6, 17.5, 10.4, 1.9, 10.0
    d0, x, m = C.sheet_pile(H, ka, kp / 1.5, g, gs, hw, q)
    assert C.active_fm(H + d0, ka, g, gs, hw, q)[1] == pytest.approx(kp / 1.5 * gs * d0**3 / 6, rel=1e-9)
    assert C.active_fm(H + x, ka, g, gs, hw, q)[0] == pytest.approx(kp / 1.5 * gs * x * x / 2, rel=1e-9)
    assert 0 < x < d0 and m > 0


def test_sheet_sections_caltrans():
    # Caltrans Trenching and Shoring Manual, Appendix D, Tables D-1, D-3 and D-4 (per foot of wall)
    s = {n: (sm, w) for n, sm, w in C.SHEETS}
    assert s["PZC 13"] == (24.2, 21.7) and s["PZC 18"] == (33.5, 24.2) and s["PZC 26"] == (48.4, 31.8)
    assert s["PZ 27"] == (31.0, 27.7) and s["PZ 35"] == (48.9, 35.0) and s["PZ 40"] == (61.3, 40.0)
    assert s["Larssen IV"] == (37.9, 38.3)
    # Skyline / Conklin list PZ 27 at 30.2 in^3/ft = 1620 cm^3/m: the conversion factor
    assert 30.2 * C.IN3FT_CM3M == pytest.approx(1620, abs=5)


# --- compaction

# https://rischio.io/academy/soil-laboratory/proctor-compaction: 4 in mold 943.7 cm^3, mold and base 4215 g,
# trials 5985 / 6110 / 6194 / 6208 / 6173 g at w 8.1 / 10.2 / 12.0 / 14.1 / 16.0 %: trial 3 1872.4 kg/m^3,
# parabola through trials 2-4 peaks at w_opt 12.53 % and rho_d,max 1875.1 kg/m^3
def test_proctor_rischio():
    masses = [5985, 6110, 6194, 6208, 6173]
    ws = [8.1, 10.2, 12.0, 14.1, 16.0]
    pts = [(w, (m - 4215) / C.MOLD_CM3 * 1000 / (1 + w / 100)) for m, w in zip(masses, ws)]
    assert pts[2][1] == pytest.approx(1872.4, abs=0.1)
    rho, wopt = C.parabola_peak(pts)
    assert wopt == pytest.approx(12.53, abs=0.005)
    assert rho == pytest.approx(1875.1, abs=0.1)
    with pytest.raises(ValueError):
        C.parabola_peak(sorted(pts, key=lambda p: p[1]))


# https://certifiedmtp.com/resources/sand-cone-test-6step-procedure-formula-apparatus-certified-mtp: sand used
# 6320 g, cone and plate 1540 g, sand 1.45 g/cm^3: hole 3297 cm^3; 6850 g wet soil: 2.078 g/cm^3; w 11.0 %:
# 1.872 g/cm^3; 96 % of 1.95
def test_sand_cone_example():
    vol, wet, dry = C.sand_cone(6320, 1540, 1.45, 6850, 11.0)
    assert vol == pytest.approx(3297, abs=1)
    assert wet == pytest.approx(2.078, abs=5e-4)
    assert dry == pytest.approx(1.872, abs=5e-4)
    assert 100 * dry / 1.95 == pytest.approx(96, abs=0.05)


# https://buildspec.codes/blog/how-to-calculate-relative-compaction-field-density-test: 131.5 pcf wet at 9.8 %:
# 119.8 pcf dry, 96.6 % of 124.0
def test_relative_compaction_buildspec():
    dry = 131.5 / 1.098
    assert dry == pytest.approx(119.8, abs=0.05)
    assert 100 * dry / 124.0 == pytest.approx(96.6, abs=0.05)


def test_oversize_correction():
    # ASTM D4718 as written at https://geosystemsoftware.com/products/pr4/downloads/pr4calculations.pdf:
    # gamma_dc = gamma_df gamma_do / (Po/100 (gamma_df - gamma_do) + gamma_do), the same expression rearranged
    rho_f, pc, gm = 1850.0, 18.0, 2.68
    k = gm * 1000
    assert C.oversize_max(rho_f, pc, gm, 1000) == pytest.approx(rho_f * k / (pc / 100 * (rho_f - k) + k))
    assert C.oversize_max(rho_f, pc, gm, 1000) != rho_f
    assert C.oversize_max(rho_f, 0, gm, 1000) == pytest.approx(rho_f)
    assert C.oversize_max(rho_f, 100, gm, 1000) == pytest.approx(k)
    assert C.oversize_w(12.0, 2.0, 20) == pytest.approx(10.0)


# --- spillway

# https://deltahydro.tech/tools/weir-flow-calculator: broad-crested, C 1.502, L 4.0 m, H 0.629 m passes 3.0 m^3/s;
# with C 1.49 and 0.50 m of head the crest must be 5.68 m long
def test_weir_deltahydro():
    assert 1.502 * 4.0 * 0.629**1.5 == pytest.approx(3.0, abs=0.005)
    assert C.weir_head(3.0, 1.502, 4.0) == pytest.approx(0.629, abs=5e-4)
    assert C.weir_length(3.0, 1.502, 0.629) == pytest.approx(4.0, abs=0.005)
    assert C.weir_length(3.0, 1.49, 0.5) == pytest.approx(5.68, abs=0.02)


# https://reuven.tools/tools/rational-runoff: 1 ha at C 0.9 and 100 mm/h gives 0.2502 m^3/s; a 1000 ft path at 1 %
# gives a Kirpich tc of about 9.4 min
def test_rational_and_kirpich_reuven():
    assert C.rational(0.9, 100, 1.0, True) == pytest.approx(0.2502, abs=5e-4)
    assert C.kirpich(1000, 0.01, False) == pytest.approx(9.4, abs=0.05)
    # the SI constant is the US one with L in m: 0.0078 x 3.2808^0.77
    assert C.kirpich(1000 * 0.3048, 0.01, True) == pytest.approx(C.kirpich(1000, 0.01, False), rel=0.002)


# https://www.bookify.com/apps/riprap-isbash-scale-and-material-budget: V 2 m/s, S 3, g 10, C 1.2: 6.944 cm;
# https://www.engr.colostate.edu/CIVE510/Lectures/RIP-RAP%20Summary.pdf: C 0.86 high, 1.20 low turbulence
def test_isbash():
    assert C.isbash_d50(2.0, 3.0, 1.2, 10) == pytest.approx(0.06944, abs=1e-5)
    assert C.isbash_d50(8.0, 2.65, 0.86, 32.2) * 12 == pytest.approx(8.0**2 / (2 * 32.2 * 0.86**2 * 1.65) * 12)


def test_riprap_classes_hec23():
    # FHWA HEC-23 Table 4.1 nominal D50 by class, in
    assert [x for _, x in C.RIPRAP] == [6, 9, 12, 15, 18, 21, 24, 30, 36, 42]


def test_wide_channel_velocity():
    v, y = C.wide_channel_velocity(100.0, 20.0, 0.035, 0.02, False)
    # Manning with R = y on a unit width: q = 1.486 / n y^(5/3) S^0.5
    assert 1.486 / 0.035 * y ** (5 / 3) * math.sqrt(0.02) == pytest.approx(5.0)
    assert v * y == pytest.approx(5.0)


# --- estimate

# https://miragemetrics.com/tools/cut-and-fill-calculator (FDOT Design Manual 216.4): sections at 1+00 and 2+00, cut
# 150 and 50 ft^2: 370.4 yd^3, fill 100 and 120 ft^2: 407.4 yd^3; https://calichi.com/blog/cut-and-fill-earthwork-calculations
# 120 and 180 ft^2 50 ft apart: 278 yd^3
def test_average_end_area_examples():
    assert C.end_area_volume([100, 200], [150, 50]) / 27 == pytest.approx(370.4, abs=0.05)
    assert C.end_area_volume([100, 200], [100, 120]) / 27 == pytest.approx(407.4, abs=0.05)
    assert C.end_area_volume([0, 50], [120, 180]) / 27 == pytest.approx(278, abs=0.5)
    assert C.end_area_volume([0, 50, 100], [10, 20, 30]) == pytest.approx(750 + 1250)


def test_rcp_wall_b():
    # ASTM C76 Wall B: 12 in pipe 2 in wall (OD 16), 24 in pipe 3 in wall (OD 30)
    assert C.rcp_od(12, False) == pytest.approx(16) and C.rcp_od(24, False) == pytest.approx(30)
    assert C.rcp_od(600, True) == pytest.approx(600 + 2 * (50 + 25))


# https://rfpmanagement.com/blog/bid-tabulation-guide: 200 yd^3 at $38.00 extended as $7,800; unit price governs, so
# the line is $7,600
def test_unit_price_governs():
    assert round(200 * 38.00, 2) == 7600
    it = make_item("estimate_packet", "eval", "hard", 0)
    w = it["work"]
    rows = [r for r in it["question"].split("Table 4")[1].split("\n") if r.startswith("| ") and r[2].isdigit()]
    fixed = sum(round(float(r.split("|")[3].replace(",", "")) * float(r.split("|")[5].replace(",", "")), 2)
                for r in rows)
    assert fixed == pytest.approx(w["corrected"])
    printed = float(it["question"].split("Total as submitted")[1].split("|")[-2].replace(",", ""))
    assert printed == pytest.approx(w["submitted"])


def test_station_text():
    assert C.station_text(1250, False) == "12+50" and C.station_text(120, True) == "0+120"
    assert C.station_text(2000, True) == "2+000"


# --- footing vs aggregate piers

# Iowa DOT TR-443, Appendix H, design zone A: q 3412 psf, k_g 125 pci, Rs 9.0, Ra 0.25: q_g 71.08 psi, s_uz 0.57 in;
# lower zone 2149.6 psf over 7.2 ft at E 41,770 psf: 4.42 in (https://rosap.ntl.bts.gov/view/dot/38801/dot_38801_DS1.pdf)
def test_pier_settlement_iowa():
    qg = C.pier_stress(3412 / 144, 0.25, 9.0)
    assert qg == pytest.approx(71.08, abs=0.01)
    assert qg / 125 == pytest.approx(0.57, abs=0.005)
    assert C.upper_zone(C.pier_stress(3412, 0.25, 9.0), 125, False) == pytest.approx(0.569, abs=0.001)
    assert 2149.6 * 7.2 / 41770 * 12 == pytest.approx(4.42, abs=0.03)
    # zone B: q 2560 psf: 53.33 psi, 0.43 in
    assert C.pier_stress(2560 / 144, 0.25, 9.0) == pytest.approx(53.33, abs=0.01)


def test_footing_settlement_parts():
    # with no piers the upper zone is q / k_m; Ra = 0 in the pier formula gives the same
    assert C.pier_stress(100.0, 0.0, 9.0) == pytest.approx(900.0)
    assert C.footing_settlement(1000, 2.5, 5.0, 3.0, 2.0, 10.0, True) == pytest.approx(
        160 / 5.0 + 160 * 2.5**2 / (2.5 + 4.0) ** 2 * 2.0 / 10.0)
    # SI units: kPa over MN/m^3 is mm
    assert C.upper_zone(100, 4.0, True) == pytest.approx(25.0)


# --- determinism and grading

def test_same_seed_same_item():
    for name in CIVIL:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.civil2; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % CIVIL)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, CIVIL)))


def test_graded_like_other_packets():
    for name in CIVIL:
        it = make_item(name, "eval", "expert", 0)
        boxes = [p["answer"] if p["kind"] == "pick" else
                 f"{p['answer'] * (1.004 if p['rtol'] >= 0.01 else 1):.6g}" for p in it["parts"]]
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0
        boxes[0] = "1"
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0
