"""Power packets v4: every cell builds, the helpers match published worked examples, items are seeded."""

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

POWER = ["relay_packet", "ground_packet", "motor_start_packet"]
P = None


@pytest.fixture(autouse=True, scope="module")
def _registry():
    # importing power2 registers its tasks for the whole pytest process, and suites that build every task at
    # collection would then see tasks a fresh process does not. register them only while these tests run
    global P
    before = set(TASKS)
    P = importlib.import_module("engcalc.power2")
    yield
    for name in POWER:
        if name not in before:
            TASKS.pop(name, None)


PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 6)}


@pytest.mark.parametrize("name", POWER)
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
                assert p["answer"] in it["question"], (it["id"], p)
        assert len(it["prompt"]) < 3300, it["id"]


def test_same_seed_same_item():
    for name in POWER:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.power2; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % POWER)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, POWER)))


def test_graded_like_other_packets():
    for name in POWER:
        for d in DIFFICULTIES:
            it = make_item(name, "eval", d, 0)
            boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer'] * 1.0005:.6g}" for p in it["parts"]]
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0, it["id"]
            boxes[-1] = "0.001" if it["parts"][-1]["kind"] == "num" else "nonsense"
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0, it["id"]


def test_picks_are_spread():
    for name, diffs in (("relay_packet", ["easy"]), ("relay_packet", ["medium"]), ("relay_packet", ["hard"]),
                        ("relay_packet", ["expert"]), ("ground_packet", ["expert"]),
                        ("motor_start_packet", ["hard"]), ("motor_start_packet", ["expert"])):
        items = make_split("spread", 120, [name], diffs)
        for k, p in enumerate(items[0]["parts"]):
            if p["kind"] != "pick" and p["rtol"] >= 0.01:
                continue
            picks = [str(it["answer"][k]) for it in items]
            top = Counter(picks).most_common(1)[0][1]
            assert top / len(picks) < 0.5, (name, diffs, p["label"], Counter(picks))


def test_checks_push_sometimes():
    # relay expert: the minimum fault check raises the time dial in about half the items
    items = make_split("push", 150, ["relay_packet"], ["expert"])
    up = sum(it["work"]["td_f3"] > it["work"]["td_f2"] for it in items) / len(items)
    assert 0.3 < up < 0.7, up
    # ground expert: the first layout passes in some items and fails in most
    items = make_split("push", 150, ["ground_packet"], ["expert"])
    first = sum(it["answer"][-1] == "G1" for it in items) / len(items)
    assert 0.1 < first < 0.5, first
    # motor: across the line is not always enough
    items = make_split("push", 150, ["motor_start_packet"], ["hard"])
    atl = sum(it["answer"][3] == "ATL" for it in items) / len(items)
    assert 0.1 < atl < 0.5, atl


def test_edges_stay_clear():
    for it in make_split("edge", 60, ["ground_packet"], ["expert"]):
        w = it["work"]
        for _, em, es in w["res"]:
            assert abs(em / w["touch"] - 1) > 0.03 and abs(es / w["step"] - 1) > 0.03
    for it in make_split("edge", 60, ["motor_start_packet"], ["hard", "expert"]):
        lim = float(it["question"].split("dip at most ")[1].split("%")[0])
        for dip, _ in it["work"]["res"]:
            assert abs(dip * 100 / lim - 1) > 0.03


def test_answers_hang_together():
    for it in make_split("sane", 60, ["relay_packet"], ["expert"]):
        pu1, t2, t23, td1, t1 = it["answer"]
        w = it["work"]
        assert t23 > t2 and td1 == pytest.approx(max(w["td_f2"], w["td_f3"]))
        assert pu1 > w["pu2"]
    for it in make_split("sane", 60, ["ground_packet"], ["hard"]):
        touch, rg, gpr, em = it["answer"]
        assert em < gpr and gpr == pytest.approx(rg * it["work"]["ig"])
    for it in make_split("sane", 60, ["motor_start_packet"], ["expert"]):
        s_lr, ssc, atl, code, dip, tq = it["answer"]
        assert dip <= atl + 1e-9 and 0 < tq <= 1


# --- published worked examples


def test_relay_testguy_very_inverse():
    # https://wiki.testguy.net/t/inverse-time-overcurrent-relays-and-curves-explained/64, example A: IEEE very
    # inverse, 1000 A pickup, TD 1, 10 kA fault: 19.61 / 99 + 0.491 = 0.689 s
    assert P.curve_time("VI", 1.0, 10000 / 1000) == pytest.approx(0.689, abs=5e-4)


def test_relay_wiringuru_time_multiplier():
    # https://wiringuru.com/time-multiplier-setting: IEC standard inverse (A 0.14, B 0, p 0.02), 5000 A on a 500/1
    # CT with 1 A pickup, M = 10: relay A at TMS 0.1 trips in 0.297 s; relay B 0.4 s later needs TMS 0.2347
    t_a = P.curve_time("SI", 0.1, 10)
    assert t_a == pytest.approx(0.297, abs=5e-4)
    assert (t_a + 0.4) / P.curve_time("SI", 1.0, 10) == pytest.approx(0.2347, abs=5e-4)


def test_relay_constants_match_c37_112():
    # https://www.gridapm.com/blog/ieee-c37-112-curves-explained: MI 0.0515 / 0.1140 / 0.02, VI 19.61 / 0.491 / 2,
    # EI 28.2 / 0.1217 / 2
    assert P.CURVE["MI"] == (0.0515, 0.114, 0.02)
    assert P.CURVE["VI"] == (19.61, 0.491, 2.0)
    assert P.CURVE["EI"] == (28.2, 0.1217, 2.0)
    assert P.pickup_tap(4.6) == 5 and P.pickup_tap(5.0) == 5


def test_ground_ieee80_annex_b_example_1():
    # IEEE Std 80-2013 Annex B.1 as reproduced by K. Bogha,
    # https://pdfcoffee.com/ieee-std-80-2013-guide-for-safety-of-ac-substation-grounding-annex-b-sample-calculation-b1-pdf-free.html:
    # 70 x 70 m, D 7 m, h 0.5 m, d 0.01 m, rho 400, rho_s 2500, hs 0.102, ts 0.5, 70 kg: Cs 0.743, Etouch 840.5 V,
    # Estep 2696.1 V, Rg 2.776 ohm, IG = 1.0 x 0.6 x 3180 = 1908 A, GPR 5296 V, n 11, Kii 0.57, Kh 1.225, Ki 2.272,
    # Km 0.883 there (0.89 in the annex), Em 1002 V in the annex
    cs, touch, step = P.tolerable(400, 2500, 0.102, 0.5, 70)
    assert cs == pytest.approx(0.743, abs=5e-4)
    assert touch == pytest.approx(840.5, abs=0.1) and step == pytest.approx(2696.1, abs=0.1)
    assert P.grid_length(70, 70, 7) == 1540
    rg = P.sverak(400, 1540, 4900, 0.5)
    assert rg == pytest.approx(2.776, abs=5e-4)
    assert 1908 * rg == pytest.approx(5296, abs=1)
    n, km, ki, ks = P.grid_factors(70, 70, 1540, 7, 0.5, 0.01, False)
    assert n == pytest.approx(11) and ki == pytest.approx(2.272)
    assert 1 / (2 * n) ** (2 / n) == pytest.approx(0.57, abs=0.005)
    assert km == pytest.approx(0.89, abs=0.001) and km == pytest.approx(0.883, rel=0.01)
    _, em, _ = P.mesh_step(400, 1908, 70, 70, 7, 0.5, 0.01)
    assert em == pytest.approx(1002.1, rel=0.002)


def test_ground_ieccalc_grid_a():
    # https://ieccalc.com/content/articles/guide-earthing-grid-ieee-80, grid A by hand: 60 x 40 m, D 10 m, h 0.6 m,
    # 12 mm conductor, 12 perimeter rods of 3 m, rho 80, crushed rock 100 mm at 2500, 0.5 s, 70 kg, 10 kA, Sf 0.6,
    # X/R 15 at 50 Hz: Cs 0.6996, Etouch 804.5 V, Estep 2552 V, Df 1.0467, IG 6280 A, LC 580 m, n 5.8595, Km 0.91635,
    # Ki 1.5112, LM 637.6 m, Em 1091 V, Es 530 V, Sverak 0.8412 ohm
    cs, touch, step = P.tolerable(80, 2500, 0.1, 0.5, 70)
    assert cs == pytest.approx(0.6996, abs=1e-4)
    assert touch == pytest.approx(804.5, abs=0.1) and step == pytest.approx(2552.0, abs=0.1)
    df = P.decrement(15, 0.5, f=50)
    assert df == pytest.approx(1.0467, abs=1e-4)
    assert df * 0.6 * 10000 == pytest.approx(6280, abs=1)
    assert P.grid_length(60, 40, 10) == 580
    n, km, ki, ks = P.grid_factors(60, 40, 580, 10, 0.6, 0.012, True)
    assert n == pytest.approx(5.8595, abs=1e-4)
    assert km == pytest.approx(0.91635, abs=1e-4) and ki == pytest.approx(1.5112, abs=1e-4)
    rg, em, es = P.mesh_step(80, 6280, 60, 40, 10, 0.6, 0.012, 12, 3)
    assert em == pytest.approx(1091, abs=1) and es == pytest.approx(530, abs=1)
    assert P.sverak(80, 616, 2400, 0.6) == pytest.approx(0.8412, abs=1e-4)


def test_motor_dip_siliconwit():
    # https://siliconwit.com/learn/electrical-power-machines/motor-starting-protection: 22 kW, 415 V, FLA 40 A, LRC
    # 6.5 x FLA = 260 A, 186.9 kVA. 200 kVA 4.5% transformer: S_sc 4444 kVA, dip 4.0%. 100 kVA generator at 12%:
    # S_sc 833 kVA, dip 18.3%; star-delta (a third of the kVA) 7.0%; soft starter holding 3 x FLA: 10.4%
    s_start = P.SQRT3 * 415 * 260 / 1000
    assert s_start == pytest.approx(186.9, abs=0.1)
    s_t = 200 * 100 / 4.5
    assert P.dip_impedance(s_start, s_t) * 100 == pytest.approx(4.0, abs=0.05)
    s_g = 100 * 100 / 12
    assert P.dip_impedance(s_start, s_g) * 100 == pytest.approx(18.3, abs=0.05)
    assert P.dip_impedance(s_start / 3, s_g) * 100 == pytest.approx(7.0, abs=0.05)
    assert P.dip_current(P.SQRT3 * 415 * 120 / 1000, s_g) * 100 == pytest.approx(10.4, abs=0.05)


def test_motor_code_letters_and_starters():
    # code letter kVA/hp, mid-range values as in https://engineeringtoolbox.com/locked-rotor-code-d_917.html
    assert P.CODE["F"] == 5.3 and P.CODE["G"] == 5.9 and P.CODE["H"] == 6.7 and P.CODE["J"] == 7.5
    # an autotransformer at tap a draws a^2 of the line kVA, https://www.emiratestransformer.com/ae/en/blog/district-cooling-power-engineering-dubai
    # (65% tap: 42% of the across-the-line inrush)
    s_lr, ssc = 1000.0, 9000.0
    (d1, t1), (d65, t65) = P.starter_results(s_lr, 100, 480, ssc, [{"kind": "imp", "tap": 1.0},
                                                                    {"kind": "imp", "tap": 0.65}])
    assert d65 == pytest.approx(0.4225 * s_lr / (0.4225 * s_lr + ssc))
    assert t1 == pytest.approx((1 - d1) ** 2) and t65 == pytest.approx((0.65 * (1 - d65)) ** 2)
    assert P.series_ssc(100000, 25000) == pytest.approx(20000)
