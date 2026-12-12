"""Electrical power packets: every cell builds, the helpers match published worked examples, items are seeded."""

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

ELEC = ["fault_packet", "mv_cable_packet", "pv_interconnect_packet", "transformer_packet"]
E = None


@pytest.fixture(autouse=True, scope="module")
def _registry():
    # importing electrical2 registers its tasks for the whole pytest process, and suites that build every task at
    # collection would then see tasks a fresh process does not. register them only while these tests run
    global E
    before = set(TASKS)
    E = importlib.import_module("engcalc.electrical2")
    yield
    for name in ELEC:
        if name not in before:
            TASKS.pop(name, None)

PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 6)}


@pytest.mark.parametrize("name", ELEC)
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
                assert p["answer"] in it["question"] or p["answer"] in ("PASS", "FAIL"), (it["id"], p)
        assert len(it["prompt"]) < 3300, it["id"]


def test_same_seed_same_item():
    for name in ELEC:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.electrical2; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % ELEC)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, ELEC)))


def test_graded_like_other_packets():
    for name in ELEC:
        for d in DIFFICULTIES:
            it = make_item(name, "eval", d, 0)
            boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer'] * 1.0005:.6g}" for p in it["parts"]]
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0, it["id"]
            boxes[-1] = "0.001" if it["parts"][-1]["kind"] == "num" else "nonsense"
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0, it["id"]


def test_picks_are_spread():
    for name, diffs in (("fault_packet", ["easy"]), ("fault_packet", ["medium"]), ("fault_packet", ["hard", "expert"]),
                        ("mv_cable_packet", ["easy", "medium"]), ("mv_cable_packet", ["hard"]),
                        ("mv_cable_packet", ["expert"]), ("pv_interconnect_packet", ["expert"]),
                        ("transformer_packet", ["easy"]), ("transformer_packet", ["medium"]),
                        ("transformer_packet", ["hard"]), ("transformer_packet", ["expert"])):
        items = make_split("spread", 120, [name], diffs)
        for k, p in enumerate(items[0]["parts"]):
            if p["kind"] != "pick" and p["rtol"] >= 0.01:
                continue
            picks = [str(it["answer"][k]) for it in items]
            if set(picks) <= {"PASS", "FAIL"}:
                assert 0.3 < picks.count("PASS") / len(picks) < 0.7, (name, diffs, p["label"])
                continue
            top = Counter(picks).most_common(1)[0][1]
            assert top / len(picks) < 0.5, (name, diffs, p["label"], Counter(picks))


def test_screens_come_out_both_ways():
    for d, k in (("easy", 1), ("hard", 1), ("expert", 2)):
        res = [it["answer"][k] for it in make_split("spread", 150, ["pv_interconnect_packet"], [d])]
        assert 0.3 < res.count("PASS") / len(res) < 0.7, d


def test_checks_push_picks_sometimes():
    mv = make_split("push", 150, ["mv_cable_packet"], ["expert"])
    up = sum(it["answer"][1] != it["answer"][3] for it in mv) / len(mv)
    assert 0.25 < up < 0.8, up
    tr = make_split("push", 150, ["transformer_packet"], ["expert"])
    up = sum(it["work"]["final"] > it["work"]["first"] for it in tr) / len(tr)
    assert 0.3 < up < 0.7, up


def test_edges_stay_clear():
    for it in make_split("edge", 60, ["fault_packet"], ["hard", "expert"]):
        for k in (-4, -2):
            assert E.clear_of(it["answer"][k], E.RATINGS_KA, 0.02)
    for it in make_split("edge", 60, ["mv_cable_packet"], DIFFICULTIES):
        assert E.clear_of(it["work"]["need"], [c[1] for c in E.MV_CABLES], 0.02)
    for it in make_split("edge", 60, ["pv_interconnect_packet"], DIFFICULTIES):
        assert abs(it["work"]["ratio"] / 15 - 1) > 0.03
        assert abs(it["work"]["f_ratio"] / 10 - 1) > 0.03
    for it in make_split("edge", 60, ["transformer_packet"], ["hard", "expert"]):
        w = it["work"]
        assert E.clear_of(w["need"], E.XFMR_KVA, 0.02)
        assert E.clear_of(2.5 * w["fp"], E.STD_A, 0.02) and E.clear_of(1.25 * w["fs"], E.STD_A, 0.02)


def test_answers_hang_together():
    for it in make_split("sane", 60, ["fault_packet"], ["expert"]):
        t, msb, r_msb, p1, r_p1 = it["answer"]
        assert p1 < msb <= t + it["work"]["motor_c"] / 1000 and msb <= r_msb and p1 <= r_p1
    for it in make_split("sane", 60, ["transformer_packet"], ["hard"]):
        demand, kva, prim, sec = it["answer"]
        assert demand <= kva and prim <= 2.5 * it["work"]["fp"] and sec >= 1.25 * it["work"]["fs"]
    for it in make_split("sane", 60, ["pv_interconnect_packet"], ["expert"]):
        w = it["work"]
        j = E.PF_SETTINGS.index(w["setting"])
        assert w["rises"][j] <= w["limit"] and all(r > w["limit"] for r in w["rises"][:j])


# --- published worked examples


def test_point_to_point_bussmann_system_a():
    # Cooper Bussmann, Short Circuit Current Calculations (2005), system A:
    # https://files.engineering.com/files/09ac941e-866e-4b45-9a7e-e59d686d32ee/Point_to_Point_Short_Circuit_Calculations.PDF
    # 1500 kVA, 480 V, 3.5%Z, infinite bus: FLA 1804 A, Isc 51,540 A; 25 ft of 6 x 500 kcmil in steel (C 22,185):
    # 49,803 A; then 50 ft of 1 x 500 kcmil: 35,445 A; motor contribution 4 x 1804 = 7,216 A on top at both points
    assert E.transformer_fla(1500, 480) == pytest.approx(1804, abs=0.5)
    isc = E.infinite_bus_isc(1500, 480, 3.5)
    assert isc == pytest.approx(51540, rel=3e-4)
    x1 = E.point_to_point(51540, 25, 22185, 6, 480)
    assert x1 == pytest.approx(49803, abs=5)
    x2 = E.point_to_point(x1, 50, 22185, 1, 480)
    assert x2 == pytest.approx(35445, abs=10)
    assert x1 + 4 * 1804 == pytest.approx(57019, abs=5)
    assert x2 + 4 * 1804 == pytest.approx(42661, abs=10)


def test_point_to_point_bussmann_system_b():
    # same source, system B: 1000 kVA 480 V 3.5%Z: 34,370 A; 30 ft of 4 x 500 kcmil in PVC (C 26,706): 33,215 A;
    # 20 ft of 2 x 2/0 in PVC (C 11,424): 30,059 A; 225 kVA 480 to 208 V 1.2%Z downstream: f 1.333, M 0.4286, 29,731 A
    assert E.infinite_bus_isc(1000, 480, 3.5) == pytest.approx(34370, rel=5e-4)
    x1 = E.point_to_point(34370, 30, 26706, 4, 480)
    assert x1 == pytest.approx(33215, abs=5)
    x2 = E.point_to_point(33215, 20, 11424, 2, 480)
    assert x2 == pytest.approx(30059, abs=5)
    assert E.secondary_isc(30059, 480, 208, 225, 1.2) == pytest.approx(29731, abs=10)


def test_known_source_tends_to_infinite_bus():
    big = E.secondary_isc(1e9, 13800, 480, 1500, 5.75)
    assert big == pytest.approx(E.infinite_bus_isc(1500, 480, 5.75), rel=1e-4)
    # a finite source adds its per-unit impedance to the transformer impedance: %Zu = kVA / (10 x MVA)
    i_p = 250e6 / (E.SQRT3 * 13800)
    zu = 1500 / (10 * 250)
    assert E.secondary_isc(i_p, 13800, 480, 1500, 5.75) == pytest.approx(E.infinite_bus_isc(1500, 480, 5.75 + zu))


def test_inverter_fault_entogo():
    # https://entogo.ca/insights/battery-storage-interconnection-transformer-sizing: 2500 kVA 600 V 5.75%Z gives
    # 41,837 A on an infinite source, the 2222.2 kVA inverter adds 1.2 x 2138.3 = 2,566 A, 44,403 A in all, which
    # rules out 42 kA gear
    grid = E.infinite_bus_isc(2500, 600, 5.75)
    assert grid == pytest.approx(41837, abs=5)
    inv = E.inverter_fault_a(2222.2, 600)
    assert inv == pytest.approx(2566, abs=1)
    assert (grid + inv) == pytest.approx(44403, abs=5)
    assert E.lowest_rating((grid + inv) / 1000) > 42


def test_inverter_fault_nreca():
    # NRECA PV system impact guide, appendix: a 1,200 kW site contributes 2,304 A at 360 V, 63 A at 13.2 kV, using
    # 120% of rated current
    # https://www.cooperative.com/programs-services/bts/Documents/SUNDA/NRECA%20-%20SUNDA%20Impact%20Guide-v3%20final.pdf
    assert E.inverter_fault_a(1200, 360) == pytest.approx(2304, rel=0.003)
    assert E.inverter_fault_a(1200, 13200) == pytest.approx(63, abs=0.5)
    assert 2304 * 360 / 13200 == pytest.approx(63, abs=0.5)


def test_voltage_rise_greenlancer():
    # https://www.greenlancer.com/post/solar-voltage-drop: 7.6 kW inverter at 240 V, 100 ft of 8 AWG at
    # 0.778 ohm/1000 ft: rise 4.93 V, 2.06%. single phase, so R is the round trip; P R / V^2 is the same expression
    r = 2 * 100 * 0.778 / 1000
    assert 7600 / 240 * r == pytest.approx(4.93, abs=0.01)
    assert E.voltage_rise_pct(7.6, 0, r, 0, 240) == pytest.approx(2.06, abs=0.01)


def test_voltage_rise_reactive():
    # absorbing vars lowers the rise by Q X: at pf 0.9 absorbing with X = R the rise falls by tan(acos 0.9) = 0.484
    full = E.voltage_rise_pct(2000, 0, 3, 3, 12470)
    assert E.voltage_rise_pct(2000, E.absorbing_q(2000, 0.9), 3, 3, 12470) == pytest.approx(full * (1 - 0.48432),
                                                                                            rel=1e-4)


def test_voltage_drop_visionmatrix():
    # https://www.visionmatrixinstitute.com/blog/voltage-drop-calculation-formula-examples: 415 V, 150 A, 80 m,
    # R 0.3214 X 0.08 ohm/km, pf 0.85: 6.55 V, 1.58%
    assert E.vd_pct(150, 0.3214, 0.08, 0.85, 0.08, 415) == pytest.approx(1.58, abs=0.005)
    assert E.vd_pct(150, 0.3214, 0.08, 0.85, 0.08, 415) * 415 / 100 == pytest.approx(6.55, abs=0.01)


def test_losses_electricaplicada():
    # https://electricaplicada.com/en/cable-power-loss-calculator: 3 x 100^2 x 0.1103 ohm/1000 ft x 300 ft = 993 W,
    # 12 h a day all year 4,348 kWh, 652.26 USD at 0.15 USD/kWh
    kw = E.loss_kw(100, 0.1103, 0.3)
    assert kw * 1000 == pytest.approx(993, abs=0.5)
    assert kw * 12 * 365 == pytest.approx(4348, abs=1)
    assert kw * 12 * 365 * 0.15 == pytest.approx(652.26, abs=0.2)


def test_present_worth_and_loss_factor():
    # uniform series present worth (1 - (1 + i)^-n) / i, https://elek.com/articles/economic-and-energy-efficient-cable-sizing;
    # standard interest table value P/A at 8%, 20 years = 9.8181
    assert E.pw_factor(0.08, 20) == pytest.approx(9.8181, abs=1e-4)
    # loss factor 0.3 LF + 0.7 LF^2, https://gridintegration.lbl.gov/sites/default/files/2025-03/REFA_documentation.pdf
    assert E.loss_factor(0.5) == pytest.approx(0.325)
    assert E.loss_factor(1.0) == pytest.approx(1.0)


def test_transformer_protection_jcr():
    # https://www.jcrproductions.com/blogs/news/transformer-overcurrent-protection-450-3-b: 75 kVA, 480 V to 208Y/120:
    # primary 90.21 A, primary only 112.77 -> 125 A, primary and secondary 225.53 -> 225 A, secondary 260.23 -> 300 A
    fp = 75000 / (E.SQRT3 * 480)
    fs = 75000 / (E.SQRT3 * 208)
    assert fp == pytest.approx(90.21, abs=0.01) and fs == pytest.approx(208.18, abs=0.01)
    assert E.next_up(1.25 * fp) == 125
    assert E.next_down(2.5 * fp) == 225
    assert E.next_up(1.25 * fs) == 300


def test_demand_rules():
    # receptacles, NEC 220.44: 144,000 VA -> 10,000 + 67,000 = 77,000 VA
    # (https://www.ecmag.com/magazine/articles/article-detail/codes-standards-branch-circuit-feeder-and-service-calculations-part-xv)
    assert E.receptacle_demand(144) == pytest.approx(77)
    assert E.receptacle_demand(8) == 8
    # kitchen, NEC 220.56 style: 4 units at 80%, and never below the two largest added
    assert E.kitchen_demand([5, 5, 5, 5]) == pytest.approx(16)
    assert E.kitchen_demand([12, 12, 2, 2, 2, 2]) == pytest.approx(24)
    assert E.kitchen_demand([3] * 8) == pytest.approx(24 * 0.65)
