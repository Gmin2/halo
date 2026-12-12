"""Mechanical v4 packets: every cell builds, helpers match published worked examples, items are a pure function of
the seed."""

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

MECH = ["coil_packet", "refrigeration_packet", "hx_packet", "bearing_packet"]
M = None


@pytest.fixture(autouse=True, scope="module")
def _registry():
    # importing mechanical3 registers its tasks for the whole pytest process. until the package imports it, register
    # them only while these tests run, so suites that build every task at collection see what a fresh process sees
    global M
    before = set(TASKS)
    M = importlib.import_module("engcalc.mechanical3")
    yield
    for name in MECH:
        if name not in before:
            TASKS.pop(name, None)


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
                assert p["answer"] and p["answer"] in it["question"], (it["id"], p)
        assert len(it["prompt"]) < 3300, (it["id"], len(it["prompt"]))
        # room for 16k of output inside max-model-len 17408, as for the other packets
        assert len(it["prompt"]) / 3 < 1024, (it["id"], len(it["prompt"]))


def test_picks_are_spread():
    for name, diffs in (("coil_packet", ["expert"]), ("refrigeration_packet", ["expert"]), ("hx_packet", ["hard"]),
                        ("hx_packet", ["expert"]), ("bearing_packet", ["easy"]), ("bearing_packet", ["hard"]),
                        ("bearing_packet", ["expert"])):
        picks = [a for it in make_split("spread", 150, [name], diffs) for a in it["answer"] if isinstance(a, str)]
        top = Counter(picks).most_common(1)[0][1]
        assert top / len(picks) < 0.5, (name, diffs, Counter(picks).most_common(4))


def test_checks_can_push_the_pick():
    # the second check (face velocity, shaft power, tube velocity, bore or life) moves the pick in a fair share
    for name, diff in (("coil_packet", "expert"), ("refrigeration_packet", "expert"), ("hx_packet", "expert"),
                       ("bearing_packet", "hard"), ("bearing_packet", "expert")):
        items = make_split("push", 100, [name], [diff])
        pushed = sum(it["work"]["pushed"] for it in items)
        assert 10 <= pushed <= 80, (name, diff, pushed)


# --- coil

# https://ventiflux.com/courses/psychrometrics-moist-air: pvs(22 C) 2.645, pvs(24 C) 2.985, pvs(30 C) 4.247,
# pvs(35 C) 5.628 kPa
def test_saturation_pressure():
    assert M.pws_hw(22) == pytest.approx(2.645, abs=0.001)
    assert M.pws_hw(24) == pytest.approx(2.985, abs=0.001)
    assert M.pws_hw(30) == pytest.approx(4.247, abs=0.001)
    assert M.pws_hw(35) == pytest.approx(5.628, abs=0.001)
    # IAC appendix B: 35 F 0.09998 psia, 57 F 0.2302 psia (its 90 F value 0.6489 is a typo for the table's 0.6988)
    assert M.pws_table_value(35, False) == pytest.approx(0.09998, abs=2e-5)
    assert M.pws_table_value(90, False) == pytest.approx(0.6988, abs=2e-4)
    assert M.pws_table_value(57, False) == pytest.approx(0.2302, abs=1e-4)


# ventiflux worked example: 30 C dry bulb, 22 C wet bulb at 101.325 kPa gives W = 0.01331 kg/kg
def test_wet_bulb_ventiflux():
    assert M.w_from_wet_bulb(30, 22, 2.645, 101.325, True) == pytest.approx(0.01331, abs=2e-5)


# ventiflux AHU example: OA 35 C 40% (W 0.01413, h 71.47), RA 24 C 50% (W 0.00930, h 47.81), 20% OA mixes to
# W 0.01027, h 52.55, 26.2 C; coil leaving 13 C 95% W 0.00886, h 35.45
def test_mixing_and_coil_ventiflux():
    w1 = M.humidity_ratio(0.40 * 5.628, 101.325)
    w2 = M.humidity_ratio(0.50 * 2.985, 101.325)
    assert w1 == pytest.approx(0.01413, abs=1e-5) and w2 == pytest.approx(0.00930, abs=1e-5)
    h1, h2 = M.enthalpy(35, w1, True), M.enthalpy(24, w2, True)
    assert h1 == pytest.approx(71.47, abs=0.02) and h2 == pytest.approx(47.81, abs=0.02)
    assert 0.2 * w1 + 0.8 * w2 == pytest.approx(0.01027, abs=1e-5)
    assert 0.2 * h1 + 0.8 * h2 == pytest.approx(52.55, abs=0.02)
    w4 = M.humidity_ratio(0.95 * M.pws_hw(13), 101.325)
    assert w4 == pytest.approx(0.00886, abs=1e-5)
    assert M.enthalpy(13, w4, True) == pytest.approx(35.45, abs=0.03)


# https://iac.university/technicalDocs/industr/appendixb.pdf: 35 F saturated, pws 0.09998 psia: W 0.004259,
# h 12.985 Btu/lb; heated to 100 F at the same W: 28.708 Btu/lb
def test_us_enthalpy_iac():
    w = M.humidity_ratio(0.09998, 14.7)
    assert w == pytest.approx(0.004259, abs=1e-6)
    assert M.enthalpy(35, w, False) == pytest.approx(12.985, abs=0.002)
    assert M.enthalpy(100, w, False) == pytest.approx(28.708, abs=0.002)


def test_wet_bulb_at_saturation_is_saturated():
    for si, t, p in ((True, 20, 101.325), (False, 70, 14.696)):
        pw = M.pws_table_value(t, si)
        assert M.w_from_wet_bulb(t, t, pw, p, si) == pytest.approx(M.humidity_ratio(pw, p), rel=1e-12)


def test_coil_answers_hang_together():
    for it in make_split("sane", 40, ["coil_packet"], ["hard", "expert"]):
        w = it["work"]
        assert w["w_lv"] < w["w_in"] and w["h_lv"] < w["h_in"] and w["q_tot"] > 0


# --- refrigeration

# Cengel and Boles 11-26 (https://www.mhtlab.uwaterloo.ca/courses/me354/assignments/pdffiles/cengel/all11.pdf):
# h1 253.05, h2s 295.90, eta 0.88, h3 = h4 120.39 kJ/kg, 0.025 kg/s: QL 3.317 kW, W 1.217 kW, QH 4.534 kW, COP 2.725
def test_cycle_cengel_11_26():
    qe, h2, w, qc, cop = M.cycle(253.05, 295.90, 120.39, 0.88)
    assert h2 == pytest.approx(301.74, abs=0.01)
    assert 0.025 * qe == pytest.approx(3.317, abs=5e-4)
    assert 0.025 * w == pytest.approx(1.217, abs=5e-4)
    assert 0.025 * qc == pytest.approx(4.534, abs=5e-4)
    assert cop == pytest.approx(2.725, abs=2e-3)  # the source divides the rounded kW figures


# Cengel example 11-1 (https://brainly.com/question/14267493): ideal cycle 0.14 / 0.8 MPa, 0.05 kg/s, h1 239.16,
# h2 275.39, h3 95.47: QL 7.18 kW, W 1.81 kW, QH 8.99 kW, COP 3.97
def test_cycle_cengel_11_1():
    qe, h2, w, qc, cop = M.cycle(239.16, 275.39, 95.47)
    assert 0.05 * qe == pytest.approx(7.18, abs=0.005)
    assert 0.05 * w == pytest.approx(1.81, abs=0.005)
    assert 0.05 * qc == pytest.approx(8.99, abs=0.01)
    assert cop == pytest.approx(3.97, abs=0.005)


# https://www.varsitytutors.com/learner/subjects/thermodynamics/lessons/vapor-compression-refrigeration: R-134a at
# -20 C 132.73 kPa, at 40 C 1016.6 kPa, refrigeration effect 130.15 kJ/kg (its h2 is the 0.8 MPa value from Cengel
# 11-1, so only the saturated numbers are checked)
def test_r134a_packet_table_varsity():
    sat, sup = M.REFRIGERANTS[("R-134a", True)]
    assert sat[-20][0] == pytest.approx(132.73, abs=0.05) and sat[40][0] == pytest.approx(1016.6, abs=0.05)
    assert sat[-20][2] - sat[40][1] == pytest.approx(130.15, abs=0.02)
    # IIR reference: saturated liquid at 0 C is 200 kJ/kg
    assert sat[0][1] == 200.0


def test_property_tables_hang_together():
    for key, (sat, sup) in M.REFRIGERANTS.items():
        for t, rows in sup.items():
            assert rows[0][1] == sat[t][2] and rows[0][2] == sat[t][3]
            assert all(a[0] < b[0] and a[1] < b[1] and a[2] < b[2] for a, b in zip(rows, rows[1:])), (key, t)
        ts = sorted(sat)
        assert all(sat[a][0] < sat[b][0] and sat[a][1] < sat[b][1] for a, b in zip(ts, ts[1:])), key


def test_sup_interpolation():
    rows = [(0, 400.0, 1.70, 0.1), (10, 410.0, 1.74, 0.11)]
    assert M.sup_at(rows, 2, 1.72, 1) == pytest.approx(405.0)
    assert M.sup_at(rows, 0, 2.5, 3) == pytest.approx(0.1025)
    with pytest.raises(ValueError):
        M.sup_at(rows, 2, 1.8, 1)


def test_refrigeration_answers_hang_together():
    for it in make_split("sane", 40, ["refrigeration_packet"], ["hard", "expert"]):
        h = it["work"]
        assert h["h2"] >= h["h2s"] > h["h1"] > h["h3"]


# --- heat exchanger

# https://mechcodex.com/learn/heat-transfer/heat-exchanger-lmtd: 1-2 exchanger, oil 120 -> 65 C, water 25 -> 45 C:
# LMTD 55.7, P 0.211, R 2.75, F about 0.93 from the chart; U 280, q 600 kW: A 41.4 m^2 at F 0.93
def test_lmtd_f_mechcodex():
    lm = M.lmtd(120 - 45, 65 - 25)
    assert lm == pytest.approx(55.7, abs=0.05)
    f = M.f_one_shell(55 / 20, 20 / 95)
    assert f == pytest.approx(0.93, abs=0.01)
    assert 600000 / (280 * 0.93 * lm) == pytest.approx(41.4, abs=0.05)
    # its rating step: counterflow effectiveness at NTU 1.67, C* 0.195 is 0.779
    assert M.eff_counter(1.67, 0.195) == pytest.approx(0.779, abs=0.001)


def test_f_known_points():
    # R = 1, P = 0.5 reads F = 0.80 on the 1-2 chart; the R = 1 limit of the formula is continuous
    assert M.f_one_shell(1.0, 0.5) == pytest.approx(0.80, abs=0.005)
    assert M.f_one_shell(1.0 + 1e-6, 0.5) == pytest.approx(M.f_one_shell(1.0, 0.5), abs=1e-5)


def test_ntu_agrees_with_f_lmtd():
    # the 1-2 effectiveness and the Bowman F describe the same exchanger: Q from one equals Q from the other
    ch, cc, th1, tc1, ua = 8000.0, 12000.0, 120.0, 25.0, 9000.0
    eps = M.eff_one_shell(ua / ch, ch / cc)
    q = eps * ch * (th1 - tc1)
    th2, tc2 = th1 - q / ch, tc1 + q / cc
    f = M.f_one_shell((th1 - th2) / (tc2 - tc1), (tc2 - tc1) / (th1 - tc1))
    assert ua * f * M.lmtd(th1 - tc2, th2 - tc1) == pytest.approx(q, rel=1e-9)


def test_hx_answers_hang_together():
    for it in make_split("sane", 40, ["hx_packet"], ["expert"]):
        w = it["work"]
        assert 0.8 <= w["F"] < 1 and w["ud"] < float(it["question"].split("U = ")[1].split()[0])
        assert w["th2_clean"] < float(it["question"].split(" in, ")[1].split(" out")[0])


# --- shaft and bearings

# https://www.tpibearings.co/wp-content/uploads/Deep_Groove_Ball_Bearings.pdf: 6207, C 25.7 kN, 650 rpm, Fr 2.8 kN:
# about 20,000 h; with Fa 1.6 kN, Cor 15.3: X 0.56, Y 1.48, P 3.94 kN, about 7,000 h
def test_bearing_life_tpi():
    assert M.life_hours(25.7, 2.8, 650) == pytest.approx(20000, rel=0.02)
    p = 0.56 * 2.8 + 1.48 * 1.6
    assert p == pytest.approx(3.94, abs=0.005)
    assert M.life_hours(25.7, p, 650) == pytest.approx(7000, rel=0.03)
    # our packet e, Y table gives Y 1.47 at Fa/C0 0.105, within a hundredth of the catalog figure
    P, e, x, y = M.equivalent_load(2.8, 1.6, 15.3)
    assert x == 0.56 and y == pytest.approx(1.48, abs=0.015) and P == pytest.approx(3.94, rel=0.01)


# https://narayanmachinery.com/tools/bearing-l10-life-calculator: C 14 kN, P 2 kN, 1440 rpm: 3,970 h
def test_bearing_life_narayan():
    assert M.life_hours(14, 2, 1440) == pytest.approx(3970, abs=1)
    assert M.required_c(2, 1440, M.life_hours(14, 2, 1440)) == pytest.approx(14)
    assert M.required_c(2, 1440, M.life_hours(14, 2, 1440, 10 / 3), 10 / 3) == pytest.approx(14)


def test_equivalent_load_branches():
    assert M.equivalent_load(5.0, 0.0, 10.0)[0] == 5.0
    p, e, x, y = M.equivalent_load(5.0, 0.5, 10.0)  # Fa/C0 0.05, Fa/Fr 0.1 < e
    assert (x, y, p) == (1.0, 0.0, 5.0)
    e, y = M.e_y(0.07)
    assert e == pytest.approx(0.27) and y == pytest.approx(1.63)


# Budynas and Nisbett solutions ch. 7 (https://cdn.prexams.com/5975/budynas_SM_ch07.pdf), 7-1: Kf 2.2, Kfs 1.8,
# Ma 600, Mm 500, Ta 400, Tm 300 lbf in, Se 30, Sut 100, Sy 80 kpsi, n 2: DE-Goodman 1.073 in, DE-elliptic 1.012 in
def test_shaft_budynas_7_1():
    assert M.de_goodman(600, 300, 30000, 100000, 2.2, 1.8, 2, mm=500, ta=400) == pytest.approx(1.073, abs=5e-4)
    assert M.de_elliptic(600, 300, 30000, 80000, 2.2, 1.8, 2, mm=500, ta=400) == pytest.approx(1.012, abs=5e-4)


# 7-2: ka = 4.51 (1226)^-0.265 = 0.685, Kf = 1 + 0.90 (1.9 - 1) = 1.81, Kfs = 1 + 0.97 (1.5 - 1) = 1.49, elliptic with
# Mm = Ta = 0, Ma 70 N m, Tm 45 N m, Se 375, Sy 1130 MPa, n 2.5: 20.6 mm
def test_shaft_budynas_7_2():
    assert 4.51 * 1226 ** -0.265 == pytest.approx(0.685, abs=5e-4)
    assert 1 + 0.90 * (1.9 - 1) == pytest.approx(1.81) and 1 + 0.97 * (1.5 - 1) == pytest.approx(1.485)
    assert M.de_elliptic(70e3, 45e3, 375, 1130, 1.81, 1.49, 2.5) == pytest.approx(20.6, abs=0.05)


def test_bearing_answers_hang_together():
    for it in make_split("sane", 40, ["bearing_packet"], ["hard", "expert"]):
        w = it["work"]
        bore = int(it["question"].split(f"| {w['pick']} | ")[1].split(" |")[0])
        assert bore >= w["d_mm"]


# --- determinism and grading

def test_same_seed_same_item():
    for name in MECH:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.mechanical3; from engcalc import make_split; "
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
        it = make_item(name, "eval", "expert", 0)
        boxes = [p["answer"] if p["kind"] == "pick" else
                 f"{p['answer'] * (1.004 if p['rtol'] >= 0.01 else 1):.6g}" for p in it["parts"]]
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0
        boxes[0] = "1"
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0
