"""Water packets: every cell builds, helpers match published worked examples, items are a pure function of the seed."""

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

WATER = ["treatment_packet", "sludge_packet", "runoff_packet", "hazen_packet"]
W = None


@pytest.fixture(autouse=True, scope="module")
def _registry():
    # importing water registers its tasks for the whole pytest process. until the package imports it, register them
    # only while these tests run, so suites that build every task at collection see what a fresh process sees
    global W
    before = set(TASKS)
    W = importlib.import_module("engcalc.water")
    yield
    for name in WATER:
        if name not in before:
            TASKS.pop(name, None)


PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 6)}


@pytest.mark.parametrize("name", WATER)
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


def test_picks_are_spread():
    for name in ("treatment_packet", "hazen_packet"):
        picks = [a for it in make_split("spread", 150, [name], ["expert"]) for a in it["answer"] if isinstance(a, str)]
        top = Counter(picks).most_common(1)[0][1]
        assert top / len(picks) < 0.5, (name, Counter(picks).most_common(4))
    # numeric picks from lists: filter count, clarifier diameter, outfall pipe, motor
    for name, diff, k in (("treatment_packet", "hard", 2), ("sludge_packet", "expert", 5), ("runoff_packet", "expert", 5),
                          ("hazen_packet", "expert", 5)):
        vals = [it["answer"][k] for it in make_split("spread", 150, [name], [diff])]
        top = Counter(vals).most_common(1)[0][1]
        assert top / len(vals) < 0.5, (name, Counter(vals).most_common(4))


def test_pick_edges_are_clear():
    for it in make_split("edges", 100, ["treatment_packet"], ["hard", "expert"]):
        r = it["work"]["ratio"]
        assert min(r - math.floor(r), math.ceil(r) - r) > 0.019 * r, it["id"]
    for it in make_split("edges", 100, ["treatment_packet"], ["expert"]):
        w = it["work"]
        assert all(abs(x / w["req"] - 1) > 0.029 for x in w["logs"]), it["id"]
    for it in make_split("edges", 100, ["sludge_packet"], ["expert"]):
        w = it["work"]
        assert all(abs(w["d_req"] / d - 1) > 0.019 for d in W.DIAM_SI + W.DIAM_US), it["id"]
    for it in make_split("edges", 100, ["runoff_packet"], ["expert"]):
        w = it["work"]
        assert all(abs(w["qp"] / c - 1) > 0.019 for c in w["caps"]), it["id"]
    for it in make_split("edges", 100, ["hazen_packet"], ["expert"]):
        w = it["work"]
        assert all(abs(w["q_req"] / f - 1) > 0.019 for f in w["flows"]), it["id"]


def test_answers_hang_together():
    for it in make_split("sane", 60, ["sludge_packet"], ["expert"]):
        w = it["work"]
        assert it["answer"][4] == pytest.approx(max(w["a_sor"], w["a_slr"]))
        assert math.pi * w["dia"] ** 2 / 4 >= it["answer"][4] and w["d_req"] <= w["dia"]
    for it in make_split("sane", 60, ["hazen_packet"], ["expert"]):
        w = it["work"]
        assert w["q_op"] >= w["q_req"] and w["qb"] < w["q_op"]
        assert it["answer"][5] >= w["power"]
    for it in make_split("sane", 60, ["hazen_packet"], ["medium", "hard"]):
        w = it["work"]
        assert w["h_op"] == pytest.approx(it["answer"][1])
    for it in make_split("sane", 60, ["runoff_packet"], ["hard", "expert"]):
        w = it["work"]
        assert 0.1 <= w["tc"] <= 10 and 40 < w["cn"] < 98
    for it in make_split("sane", 60, ["treatment_packet"], ["expert"]):
        w = it["work"]
        k = ["Plan A", "Plan B", "Plan C", "Plan D"].index(w["plan"])
        assert w["logs"][k] >= w["req"] and all(x < w["req"] for x in w["logs"][:k])


# --- treatment

# https://uomus.edu.iq/img/lectures21/MUCLecture_2023_92652859.pdf: 1 x 1 x 1.2 m tank, 746 W, mu 0.001: G 788.5 1/s
def test_velocity_gradient_example():
    assert W.velocity_gradient(746, 0.001, 1.2) == pytest.approx(788.5, abs=0.1)
    assert W.g_power(788.5, 0.001, 1.2) == pytest.approx(746, abs=0.2)


# https://www.pengtechnicalexam.ca/guides/water-and-wastewater-treatment problem 3: 42,000 m^3/d, 7.5 m/h with one
# bed out, no bed over 45 m^2: 233.3 m^2 in service, 6 beds plus 1, 38.89 m^2 each; problem 1: 8,000 m^3/d on a
# 36 x 8.0 m tank: 27.78 m/d
def test_filters_and_overflow_example():
    n, bed = W.filters_needed(42000 / 24 / 7.5, 45)
    assert n == 7 and bed == pytest.approx(38.89, abs=0.01)
    assert 8000 / (36 * 8.0) == pytest.approx(27.78, abs=0.01)


# EPA SWTR guidance examples 4-2 and 5-1 as worked at https://wateroperatorcert.com/calculators/chlorine-ct-log-inactivation:
# 282,000 gal at 347 gpm, BF 0.1, 0.8 mg/L, CT99.9 145: T10 81.3 min, CT 65.0, 1.35 log
def test_ct_epa_clearwell():
    t10 = 0.1 * 282000 / 347
    assert t10 == pytest.approx(81.3, abs=0.05)
    assert 0.8 * t10 == pytest.approx(65.0, abs=0.05)
    assert W.log_inactivation(0.8, t10, 145) == pytest.approx(1.35, abs=0.005)


def test_ct_table_rules():
    # pH between columns takes the higher one; temperature is linear between rows
    assert W.ct_table_value(10, 7.0) == W.CT3[10][2]
    assert W.ct_table_value(10, 7.1) == W.CT3[10][3]
    assert W.ct_table_value(12.5, 7.0) == pytest.approx((W.CT3[10][2] + W.CT3[15][2]) / 2)
    # the packet table runs near the EPA free chlorine values: 0.5 C pH 6.0 about 137, 20 C pH 7.0 about 52-56
    assert 125 <= W.CT3[0.5][0] <= 150 and 48 <= W.CT3[20][2] <= 60
    for t in W.CT_TEMPS:
        assert W.CT3[t] == sorted(W.CT3[t])


def test_viscosity_tables_agree():
    # 1 mPa s = 2.0885e-5 lb s/ft^2, and the US rows sit at the SI temperatures in F
    for (tc, m), (tf, mu) in zip(W.VISC_SI, W.VISC_US):
        assert tf == pytest.approx(tc * 1.8 + 32)
        assert mu == pytest.approx(m * 2.0885, abs=0.002)


# --- sludge

# https://mcba.co.uk/water-treatment-systems/activated-sludge-process-design: Q 10,000 m^3/d, S0 250, S 5, Y 0.5,
# kd 0.06, SRT 10 d, MLVSS 2,500: Px 766 kg/d, V 3,062 m^3, HRT 7.3 h, F/M 0.33, RO 1,362 kg O2/d (bCOD form)
def test_activated_sludge_mcba():
    px = W.biomass_production(0.5, 10000, 250, 5, 0.06, 10) / 1000
    assert px == pytest.approx(766, abs=0.5)
    v = 10 * px / 2.5
    assert v == pytest.approx(3062, abs=1)
    assert v / 10000 * 24 == pytest.approx(7.3, abs=0.06)  # 7.35 h, printed as 7.3
    assert 10000 * 0.25 / (v * 2.5) == pytest.approx(0.33, abs=0.005)
    assert 10000 * 245 / 1000 - 1.42 * px == pytest.approx(1362, abs=1)


# https://web.iitd.ac.in/~arunku/files/CVL212_Y17/sampleWWQuestions.pdf Q15: Ks 60, kd 0.06, mu_m 3, theta 4 d: 6.9 mg/L
def test_effluent_substrate_iitd():
    assert W.effluent_s(60, 3, 0.06, 4) == pytest.approx(6.9, abs=0.02)


# https://www.pengtechnicalexam.ca/guides/water-and-wastewater-treatment problem 5: 14,000 m^3/d, 150 to 5 mg/L, Y 0.55,
# kd 0.05, SRT 10, X 2,800: Px 744.3 kg/d, V 2,658 m^3, Qw from the return line at 9,000 with Xe 12: 64.12 m^3/d;
# MCBA: R = 3000 / (9000 - 3000) = 0.5
def test_wasting_peng():
    px = W.biomass_production(0.55, 14000, 150, 5, 0.05, 10)
    assert px / 1000 == pytest.approx(744.3, abs=0.05)
    assert 10 * px / 2800 == pytest.approx(2658, abs=0.5)
    assert W.waste_from_return(px, 14000, 12, 9000) == pytest.approx(64.12, abs=0.01)
    assert W.return_ratio(3000, 9000) == pytest.approx(0.5)


# --- runoff

# TR-55 (https://www.hydrocad.net/pdf/TR-55%20Manual.pdf) example 3-1: sheet 0.30 h, shallow 0.24 h, channel 0.99 h,
# Tc 1.53 h; example 2-1: CN 70, P 6.0 in: Q 2.81 in; example 4-1: 250 ac, CN 75, Tc 1.53 h, P 6.0: Ia 0.667,
# Ia/P 0.11, qu 270 csm/in read from exhibit 4-II, Q 3.28 in, qp 345 cfs
def test_tr55_examples():
    t1 = W.sheet_tt(0.24, 100, 3.6, 0.01)
    t2 = W.shallow_tt(1400, 0.01, False)
    t3 = W.channel_tt(7300, 27, 28.2, 0.005, 0.05)
    assert (round(t1, 2), round(t2, 2), round(t3, 2)) == (0.30, 0.24, 0.99)
    assert t1 + t2 + t3 == pytest.approx(1.53, abs=0.005)
    assert W.runoff_depth(6.0, W.retention(70)) == pytest.approx(2.81, abs=0.005)
    s = W.retention(75)
    assert 0.2 * s == pytest.approx(0.667, abs=0.001)
    q = W.runoff_depth(6.0, s)
    assert q == pytest.approx(3.28, abs=0.005)
    qu = W.unit_peak(1.53, 0.2 * s / 6.0)
    assert qu == pytest.approx(270, rel=0.01)
    assert qu * 250 / 640 * q == pytest.approx(345, rel=0.005)


# https://deltahydro.tech/tools/tr-55-calculator: CN 85, 125 mm (4.921 in), Tc 0.75 h, Ia/P 0.072 held at 0.10:
# Q 3.295 in, qu 424 csm/in, 0.502 mi^2 gives 702 cfs
def test_tr55_deltahydro():
    p = 125 / 25.4
    s = W.retention(85)
    q = W.runoff_depth(p, s)
    assert q == pytest.approx(3.295, abs=0.001)
    assert W.unit_peak(0.75, 0.2 * s / p) == pytest.approx(424, abs=0.5)
    assert W.unit_peak(0.75, 0.2 * s / p) * 0.502 * q == pytest.approx(702, abs=1)
    # SI retention is the US one in mm
    assert W.retention(85, True) == pytest.approx(25.4 * s)


def test_rcp_capacity():
    # full flow Manning, 36 in at 1% and n 0.013: about 66 cfs
    assert W.rcp_capacity(36, 0.013, 0.01) == pytest.approx(1.486 / 0.013 * 7.0686 * 0.75 ** (2 / 3) * 0.1, rel=1e-4)


# --- hazen

# https://reuven.tools/tools/hazen-williams: 100 m of 100 mm, C 150, 10 L/s: 1.459 m
def test_hazen_reuven():
    assert W.hw_loss(0.01, 100, 150, 0.1, True) == pytest.approx(1.459, abs=0.001)


# https://www.pengtechnicalexam.ca/guides/pipe-networks-and-pumps problem 2: 400 mm 1,200 m C 130 parallel with 300 mm
# 800 m C 100, 0.30 m^3/s: k 135.0 and 593.8, Q1 0.207, Q2 0.0930, h 7.30 m; problem 5: H = 48 - 300 Q^2 against
# 28 + 376.8 Q^2: 0.1719 m^3/s at 39.13 m
def test_parallel_and_pump_peng():
    k1, k2 = W.hw_k(1200, 130, 0.4, True), W.hw_k(800, 100, 0.3, True)
    assert k1 == pytest.approx(135.0, abs=0.05) and k2 == pytest.approx(593.8, abs=0.1)
    h = W.parallel_k([k1, k2]) * 0.3 ** 1.852
    assert h == pytest.approx(7.30, abs=0.005)
    assert (h / k1) ** (1 / 1.852) == pytest.approx(0.207, abs=0.0005)
    assert (h / k2) ** (1 / 1.852) == pytest.approx(0.0930, abs=0.0005)
    q, hh = W.operating_point(48, 300, 28, 376.8, 2)
    assert q == pytest.approx(0.1719, abs=1e-4) and hh == pytest.approx(39.13, abs=0.01)


def test_hazen_us_matches_si():
    # 4.73 with cfs and ft is the 10.67 SI form converted, within 0.2%
    us = W.hw_loss(3.0, 1000, 120, 1.0, False)
    si = W.hw_loss(3.0 * 0.3048 ** 3, 304.8, 120, 0.3048, True) / 0.3048
    assert us == pytest.approx(si, rel=0.002)


def test_pump_power_units():
    assert W.pump_power(0.1, 40, 0.8, True) == pytest.approx(9.81 * 0.1 * 40 / 0.8)
    assert W.pump_power(1.0, 100, 0.75, False) == pytest.approx(62.4 * 100 / (550 * 0.75))


# --- determinism and grading

def test_same_seed_same_item():
    for name in WATER:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.water; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % WATER)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, WATER)))


def test_graded_like_other_packets():
    for name in WATER:
        it = make_item(name, "eval", "expert", 0)
        boxes = [p["answer"] if p["kind"] == "pick" else
                 f"{p['answer'] * (1.004 if p['rtol'] >= 0.01 else 1):.6g}" for p in it["parts"]]
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0
        boxes[0] = "1"
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0
