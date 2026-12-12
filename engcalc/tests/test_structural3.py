"""Structural packets v4: every cell builds, the helpers match published worked examples, items are seeded."""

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

STRUCT = ["timber_packet", "ltb_packet"]
S = None


@pytest.fixture(autouse=True, scope="module")
def _registry():
    # importing structural3 registers its tasks for the whole pytest process, and suites that build every task at
    # collection would then see tasks a fresh process does not. register them only while these tests run
    global S
    before = set(TASKS)
    S = importlib.import_module("engcalc.structural3")
    yield
    for name in STRUCT:
        if name not in before:
            TASKS.pop(name, None)


PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 6)}


@pytest.mark.parametrize("name", STRUCT)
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
    for name in STRUCT:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_same_in_a_fresh_process():
    code = ("import json, engcalc.structural3; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % STRUCT)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, STRUCT)))


def test_graded_like_other_packets():
    for name in STRUCT:
        for d in DIFFICULTIES:
            it = make_item(name, "eval", d, 0)
            boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer'] * 1.0005:.6g}" for p in it["parts"]]
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0, it["id"]
            boxes[-1] = "0.001" if it["parts"][-1]["kind"] == "num" else "nonsense"
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0, it["id"]


def test_picks_are_spread():
    for name, diffs in (("timber_packet", ["medium"]), ("timber_packet", ["hard"]), ("timber_packet", ["expert"]),
                        ("ltb_packet", ["hard"]), ("ltb_packet", ["expert"])):
        items = make_split("spread", 120, [name], diffs)
        k = len(items[0]["parts"]) - 1
        picks = [str(it["answer"][k]) for it in items]
        top = Counter(picks).most_common(1)[0][1]
        assert top / len(picks) < 0.5, (name, diffs, Counter(picks))
    # the lightest passing shape sits at every position of the 8-row table, not only the first
    items = make_split("spread", 120, ["ltb_packet"], ["hard"])
    pos = Counter(it["work"]["ratios"].index(next(r for r in it["work"]["ratios"] if r <= 1)) for it in items)
    assert len(pos) >= 5 and max(pos.values()) / len(items) < 0.3, pos


def test_zones_and_combinations_spread():
    # easy and medium trial beams fall in all three LTB zones
    for d in ("easy", "medium"):
        zones = Counter(it["work"]["zone"] for it in make_split("zones", 90, ["ltb_packet"], [d]))
        assert set(zones) == {1, 2, 3} and max(zones.values()) < 45, (d, zones)
    # roof beams: both D + S and D + Lr govern sometimes
    items = make_split("combo", 150, ["timber_packet"], ["expert"])
    combos = Counter(it["work"]["combo"] for it in items)
    assert combos["D + S"] > 0 and combos["D + Lr"] > 0, combos


def test_edges_stay_clear():
    for it in make_split("edge", 60, ["ltb_packet"], ["hard", "expert"]):
        assert all(abs(r - 1) > 0.02 for r in it["work"]["ratios"])
    for it in make_split("edge", 60, ["timber_packet"], ["medium", "hard", "expert"]):
        best = it["answer"][-1]
        assert best in it["question"]


def test_answers_hang_together():
    for it in make_split("sane", 60, ["ltb_packet"], ["expert"]):
        mu, cb_mid, cb_end, phi_mn, shape = it["answer"]
        assert cb_end > cb_mid >= 1.0 and mu == pytest.approx(max(s[1] for s in it["work"]["segs"]))
    for it in make_split("sane", 60, ["timber_packet"], ["expert"]):
        w, cl, fb, defl, size = it["answer"]
        assert 0 < cl <= 1


# --- published worked examples


def test_aisc_f1_2b_third_points():
    # AISC Design Examples v14, F.1-2B,
    # https://static1.squarespace.com/static/5b50dee412b13f916dbf6993/t/5b8c7b6970a6adae1d34926d/1535933289992/AISC+14th+Ed+Design+Examples+-+Spec+Ch+F.pdf
    # W18x50, Fy 50, 35 ft span braced at the third points, uniform load: Cb 1.01 middle and 1.46 end segments,
    # Lp 5.83 ft, Lr 16.9 ft, Mn 4,060 kip-in = 339 kip-ft, phi Mn 305 kip-ft
    w18 = next(s for s in S.SHAPES if s[0] == "W18x50")
    segs = S.segments(35.0, 3, 1.74, [])
    assert segs[1][2] == pytest.approx(1.01, abs=0.005) and segs[0][2] == pytest.approx(1.46, abs=0.005)
    lp, lr = S.lp_lr(*w18[5:8], w18[3], w18[8], 50, 29000)
    assert lp / 12 == pytest.approx(5.83, abs=0.005) and lr / 12 == pytest.approx(16.9, abs=0.06)
    mn = S.ltb_mn(w18, 11.7 * 12, 1.01, 50, 29000)
    assert mn == pytest.approx(4060, rel=0.002)
    assert 0.9 * mn / 12 == pytest.approx(305, abs=0.6)
    # F.1-1: Mu = 1.74 x 35^2 / 8 = 266 kip-ft at midspan, phi Mp = 379 kip-ft
    assert segs[1][1] == pytest.approx(266, abs=0.5)
    assert 0.9 * S.ltb_mn(w18, 5 * 12, 1.0, 50, 29000) / 12 == pytest.approx(379, abs=0.5)


def test_cb_uniform_load_braced_at_ends():
    # AISC Manual Table 3-1: uniform load, braced at the supports only, Cb = 1.14; midspan point load, 1.32
    assert S.segments(30.0, 1, 1.0, [])[0][2] == pytest.approx(1.14, abs=0.005)
    assert S.segments(30.0, 1, 0.0, [(10.0, 15.0)])[0][2] == pytest.approx(1.32, abs=0.005)


def test_ltb_continuity_at_lr():
    # F2-2 and F2-3 meet at Lr where Mn = 0.7 Fy Sx (Cb = 1); the rounded constants in Lr (1.95, 6.76) leave a
    # gap of about 0.1%
    w18 = next(s for s in S.SHAPES if s[0] == "W18x50")
    _, lr = S.lp_lr(*w18[5:8], w18[3], w18[8], 50, 29000)
    assert S.ltb_mn(w18, lr * 1.000001, 1.0, 50, 29000) == pytest.approx(0.7 * 50 * w18[3], rel=2e-3)
    assert S.ltb_mn(w18, lr * 0.999999, 1.0, 50, 29000) == pytest.approx(0.7 * 50 * w18[3], rel=1e-4)


def test_awc_beam_stability_problem_10():
    # AWC, Structural Wood Design Using ASD and LRFD, problem 10 (ASD):
    # https://web-media.awc.org/wp-content/uploads/2021/12/17210643/WDF-2004-UsingASDandLRFD-0512.pdf
    # 5 x 9-5/8 in, lu 24 ft: le = 1.63 lu + 3d = 498.3 in, RB 13.851, FbE / Fb* = 1.985, CL 0.956
    le = S.effective_length(288, 9.625)
    assert le == pytest.approx(498.3, abs=0.05)
    fb_star = 2300.0
    emin = 1.985 * fb_star * 13.851**2 / 1.20
    rb, cl = S.beam_stability(fb_star, emin, le, 5.0, 9.625)
    assert rb == pytest.approx(13.851, abs=1e-3) and cl == pytest.approx(0.956, abs=5e-4)


def test_psu_wet_service_chain():
    # https://sites.esm.psu.edu/courses/emch213d/links/materials/wood.php example 1: Fb 875 x CF 1.5 = 1310,
    # x CM 0.85 (Fb CF above 1150) = 1120, x CD 1.6 = 1790 psi
    cm = S.wet_factors(875, 1.5)
    assert cm[0] == 0.85 and S.wet_factors(875, 1.3)[0] == 1.0
    assert 875 * 1.5 * cm[0] * 1.6 == pytest.approx(1790, abs=6)


def test_floor_joist_staticstructures():
    # https://staticstructures.net/guides/wood-floor-joist-design-example: 2x10 DF-L No.2 at 16 in, 14 ft, D 15 psf
    # + 3.3 plf, L 40 psf: CF 1.1, Cr 1.15, F'b = 900 x 1.1 x 1.15 = 1138.5 psi (also
    # https://best-calculators.com/construction-diy/span-table-calculator with S 21.39 in^3, I 98.93 in^4), live
    # deflection 0.289 in, bending ratio 0.921
    sp = next(s for s in S.SPECIES if s[0] == "DF-L No.2")
    wd, wl = 15 * 16 / 12 + 3.3, 40 * 16 / 12
    r = S.timber_check(sp, 2, 10, 14, wd + wl, 1.0, False, False, True, 0, (wd, wl))
    assert r["fb_adj"] == pytest.approx(1138.5)
    assert 1.5 * 9.25**2 / 6 == pytest.approx(21.39, abs=0.005) and 1.5 * 9.25**3 / 12 == pytest.approx(98.93, abs=0.005)
    assert r["d_var"] == pytest.approx(0.289, rel=0.01)
    assert r["fb"] / r["fb_adj"] == pytest.approx(0.921, rel=0.006)


def test_nds_effective_length_table():
    # NDS Table 3.3.3, single span, uniform load: lu/d < 7 -> 2.06 lu, lu/d >= 7 -> 1.63 lu + 3d (the AWC example
    # above uses 1.63 lu + 3d at lu/d = 29.9; 1.84 lu is only the fallback for load cases not in the table)
    assert S.effective_length(60, 10) == pytest.approx(123.6)
    assert S.effective_length(100, 10) == pytest.approx(193)
    assert S.effective_length(200, 10) == pytest.approx(356)
