"""Member packets: every cell builds, helpers match published worked examples, items are a pure function of the seed."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engcalc.members as m  # noqa: E402
from engcalc import DIFFICULTIES, make_item, make_split, score  # noqa: E402
from engcalc.core import TASKS  # noqa: E402

MEMBERS = ["rc_beam_packet", "footing_packet", "steel_column_packet"]

PARTS = {"easy": (2, 2), "medium": (3, 3), "hard": (3, 4), "expert": (4, 5)}


@pytest.mark.parametrize("name", MEMBERS)
@pytest.mark.parametrize("diff", DIFFICULTIES)
def test_cells_build(name, diff):
    items = make_split("test", 200, [name], [diff])
    assert len(items) == 200
    lo, hi = PARTS[diff]
    for it in items:
        assert lo <= len(it["parts"]) <= hi, it["id"]
        for p in it["parts"]:
            if p["kind"] == "num":
                assert math.isfinite(p["answer"]) and p["answer"] > 0, (it["id"], p)
        # room for 16k of output inside max-model-len 17408, as for the other packets
        assert len(it["prompt"]) / 3 < 1024, it["id"]


def test_answers_hang_together():
    """Strength picked is at least the demand and not wildly over it, in the same unit."""
    for it in make_split("sane", 100, ["steel_column_packet"], ["medium", "hard", "expert"]):
        pu, cap = it["answer"][-4 if it["difficulty"] == "expert" else 0], it["answer"][-1]
        assert pu <= cap < 4 * pu, it["id"]
    for it in make_split("sane", 100, ["rc_beam_packet"], ["hard", "expert"]):
        mu, as_req, as_prov, pmn = it["answer"][:4]
        assert as_req <= as_prov < 1.6 * as_req and mu <= pmn, it["id"]
        # far more strength than demand only when As,min set the steel
        assert pmn < 1.7 * mu or it["work"]["as_min"] > it["work"]["as_flex"], it["id"]
    for it in make_split("sane", 100, ["footing_packet"], ["hard", "expert"]):
        w = it["work"]
        assert w["vu2"] <= w["phi_vc2"] and w["util"] <= 1, it["id"]
        assert 0.3 * w["qnet"] < it["answer"][1] * (1 if "kPa" in it["question"] else 1000) < 3 * w["qnet"]


def test_tables_have_a_pick_on_hard():
    for name in MEMBERS:
        it = make_item(name, "eval", "hard", 0)
        assert "Table 0: design basis" in it["question"]
        assert len(it["parts"]) >= 3


# --- concrete beam

# https://structurepoint.org/publication/pdf/Simply%20Supported%20Reinforced%20Concrete%20Beam%20Analysis%20and%20Design%20(ACI%20318-14).pdf
# f'c 4350 psi, fy 60 ksi, b 12 in, d 17.56 in, Mu 201.88 kip-ft: As 2.872 in^2, a 3.88 in, beta1 0.83, c 4.67 in,
# eps_t 0.0083, As,min 0.702 in^2; 3 #9 with 1.5 in cover, #3 stirrups, 3/4 in aggregate fit, min c-c spacing 2.26 in
def test_rc_flexure_structurepoint():
    As = m.as_required(201.88 * 12, 12, 17.56, 4.35, 60)
    assert As == pytest.approx(2.872, rel=0.002)
    assert m.beta1(4350, False) == pytest.approx(0.83, abs=0.003)
    a, c, eps = m.section(As, 12, 17.56, 4350, 60000, False)
    assert a == pytest.approx(3.88, rel=0.005)
    assert c == pytest.approx(4.67, rel=0.01)
    assert eps == pytest.approx(0.0083, rel=0.02)
    assert m.as_min(12, 17.56, 4350, 60000, False) == pytest.approx(0.702, rel=0.002)
    assert 1.128 + m.clear_spacing(1.128, 0.75, False) == pytest.approx(2.26, abs=0.005)
    assert m.layer_width(3, 1.128, 1.5, 0.375, 0.75, False) <= 12
    best = next(s for s in m.bar_sets(m.BARS_US, 12, 1.5, 0.375, 0.75, False) if s[0] >= As and s[1] == "#9")
    assert best[2] == 3


# https://app.achievable.me/study/fe-civil/learn/concrete-structure-design
# b 12 in, d 20 in, 4000 psi, 60 ksi, Mu 150 kip-ft: As about 1.79 in^2 (two-pass iteration)
def test_rc_flexure_fe_example():
    assert m.as_required(150 * 12, 12, 20, 4, 60) == pytest.approx(1.79, rel=0.01)


def test_rc_beta1_table():
    # ACI 318-19 Table 22.2.2.4.3
    assert [m.beta1(x, False) for x in (3000, 4000, 5000, 6000, 8000, 9000)] == pytest.approx([0.85, 0.85, 0.8, 0.75, 0.65, 0.65])
    assert [m.beta1(x, True) for x in (25, 28, 35, 42, 55, 60)] == pytest.approx([0.85, 0.85, 0.8, 0.75, 0.65, 0.65])


# https://awc.org/wp-content/uploads/2022/01/AWC-DA6-BeamFormulas-0710.pdf, case 13: propped cantilever under
# uniform load, fixed-end moment wL^2/8, largest positive moment 9 wL^2/128
def test_span_moment_propped_cantilever():
    w, span = 2.0, 20.0
    assert m.span_moment(w, span, w * span**2 / 8, 0) == pytest.approx(9 * w * span**2 / 128)
    assert m.span_moment(w, span, 0, w * span**2 / 8) == pytest.approx(9 * w * span**2 / 128)
    assert m.span_moment(w, span, 30, 30) == pytest.approx(w * span**2 / 8 - 30)


# --- footing

# https://www.concrete.org/portals/0/files/pdf/318-example-1_rf_r1.pdf
# 24 in column, d 25.5 in, 4000 psi, 12 ft footing, qu 6.7 ksf: bo 198 in, vc 253 psi, Vc 1277 kip, phi Vc 958 kip,
# Vu 851 kip; D + L = 735 kip over 5.6 ksf needs 131 ft^2
def test_footing_aci_example():
    assert m.punching_vc(4000, 24, 25.5, False) == pytest.approx(253, rel=0.002)
    assert m.punching_phi_vc(4000, 24, 25.5, False) == pytest.approx(958, rel=0.002)
    assert m.punching_phi_vc(4000, 24, 25.5, False) / 0.75 == pytest.approx(1277, rel=0.002)
    assert m.punching_vu(6.7 * 144, 6.7, 24, 25.5, False) == pytest.approx(851, rel=0.002)
    assert (541 + 194) / 5.6 == pytest.approx(131, rel=0.005)
    assert (1.2 * 541 + 1.6 * 194) / 144 == pytest.approx(6.7, rel=0.01)


# https://eng-tips.com/threads/aci-318-19-table-22-5-5-1-reduced-shear-capacity.499654
# 3000 psi, #5 at 12 in, d 8 in: rho_w 0.00323, Vc = 8 rho^(1/3) sqrt(f'c) b d = 6204 lb per ft (no size effect)
# https://roughlogic.com/tools/rc-one-way-shear
# 12 in strip, d 16 in, 4000 psi, As 1.0 in^2: lambda_s 0.877, Vc 14.8 kip, phi Vc 11.1 kip
def test_footing_oneway_318_19():
    assert m.oneway_phi_vc(3000, 0.00323, 12, 8, False) / 0.75 * 1000 == pytest.approx(6204, rel=0.005)
    assert m.lambda_s(16, False) == pytest.approx(0.877, abs=0.001)
    assert m.lambda_s(8, False) == 1.0
    rho = 1.0 / (12 * 16)
    assert m.oneway_phi_vc(4000, rho, 12, 16, False, True) / 0.75 == pytest.approx(14.8, rel=0.005)
    assert m.oneway_phi_vc(4000, rho, 12, 16, False, True) == pytest.approx(11.1, rel=0.005)


def test_footing_si_matches_us():
    # the SI forms of Table 22.6.5.2 and 22.5.5.1.3 are the US ones converted, to within ACI's rounding of 0.33,
    # 0.083 and 0.004
    us = m.punching_phi_vc(4000, 24, 25.5, False)
    si = m.punching_phi_vc(4000 * 0.00689476, 24 * 25.4, 25.5 * 25.4, True) / 4.44822
    assert si == pytest.approx(us, rel=0.01)
    assert m.lambda_s(16 * 25.4, True) == pytest.approx(m.lambda_s(16, False), rel=0.006)


# https://structville.com/depth-and-rate-of-consolidation-settlement-on-clay-soils
# 1750 kN on a 4 m square footing, mid-clay 5.1 m below the base: delta sigma 21.13 kPa; s0' = 16.5 x 2 +
# (18.5 - 9.81) 3 + (19.5 - 9.81) 1.5 = 73.61 kPa; Cc 0.252, H 3 m, e0 0.92: Sc 43.15 mm
def test_settlement_structville():
    assert m.stress_2to1(1750, 4, 5.1) == pytest.approx(21.13, rel=0.001)
    s0 = m.effective_stress([(2, 16.5, False), (3, 18.5, True), (1.5, 19.5, True)], 9.81)
    assert s0 == pytest.approx(73.61, rel=0.001)
    assert m.consolidation(0.252, 3, 0.92, s0, 21.13) * 1000 == pytest.approx(43.15, rel=0.002)


# --- steel column

# https://cloud.aisc.org/biggie_bin/first-semester-design-examples-v160_compressed.pdf
# E.1A/E.1C: W14x132, Lc 30 ft both axes: Lc/ry 95.7, Fe 31.2 ksi, Fcr 25.6 ksi, phi Pn 893 kip, Pu 840 kip
# E.1D: W14x90, Lcx 30 ft, Lcy 15 ft: Lcx/rx 58.6 governs, Fe 83.3 ksi, Fn 38.9 ksi, phi Pn 927 kip
def test_column_aisc_examples():
    assert 1.2 * 140 + 1.6 * 420 == 840
    cap, sl = m.column_phi_pn(38.8, 6.28, 3.76, 360, 360, 50, 29000)
    assert sl == pytest.approx(95.7, rel=0.001)
    assert math.pi**2 * 29000 / sl**2 == pytest.approx(31.2, rel=0.003)
    assert m.fcr(50, 29000, sl) == pytest.approx(25.6, rel=0.003)
    assert cap == pytest.approx(893, rel=0.002)
    cap, sl = m.column_phi_pn(26.5, 6.14, 3.70, 360, 180, 50, 29000)
    assert sl == pytest.approx(58.6, rel=0.001)
    assert m.fcr(50, 29000, sl) == pytest.approx(38.9, rel=0.003)
    assert cap == pytest.approx(927, rel=0.002)
    assert 4.71 * math.sqrt(29000 / 50) == pytest.approx(113, rel=0.005)


def test_column_elastic_branch():
    # past 4.71 sqrt(E/Fy) the stress is 0.877 Fe (AISC 360-22 E3-3)
    sl = 150
    assert m.fcr(50, 29000, sl) == pytest.approx(0.877 * math.pi**2 * 29000 / sl**2)


def test_column_tables_real():
    us = dict((s[0], s) for s in m.W_US)
    assert us["W14x132"][2:] == (38.8, 6.28, 3.76) and us["W14x90"][2:] == (26.5, 6.14, 3.70)
    si = dict((s[0], s) for s in m.W_SI)
    # https://structurecalcs.com/steel-sections/aisc/w10x33 lists 6265 mm^2, rx 106.4, ry 49.3 for W10x33
    assert si["W250x49"][2:] == pytest.approx((6260, 106.4, 49.3), rel=0.002)
    assert len({s[1] for s in m.W_US}) < len(m.W_US)  # equal weights exist, so the packet must avoid ties


# https://structloads.com/blogs/asce-7-live-load-reduction
# 3 floors x 30 m^2, L0 3.0 kPa, KLL 4: L = 1.47 kPa; https://steelcalculator.app/reference/live-load-reference
# 50 psf, KLL AT 3000 ft^2: 26.2 psf
def test_live_load_reduction():
    assert m.reduced_live(3.0, 4, 90, True) == pytest.approx(1.47, rel=0.003)
    assert m.reduced_live(50, 4, 750, False) == pytest.approx(26.2, rel=0.003)
    assert m.reduced_live(125, 4, 3000, False) == 125
    # 0.25 + 15/sqrt(20000) = 0.356, below the 0.4 floor for a column on two or more floors
    assert m.reduced_live(50, 4, 5000, False) == pytest.approx(20)


# --- determinism and grading

def test_same_seed_same_item():
    for name in MEMBERS:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)


def test_members_same_in_a_fresh_process():
    code = ("import json, engcalc.members; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % MEMBERS)
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, MEMBERS)))


def test_grading_reads_every_part():
    for name in MEMBERS:
        it = make_item(name, "eval", "expert", 1)
        boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer']:.6g}" for p in it["parts"]]
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0
        boxes[-1] = "1"
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0


def test_picks_are_spread():
    for name, k, diffs in (("steel_column_packet", 1, ["medium"]), ("steel_column_packet", 1, ["hard"]),
                           ("steel_column_packet", 2, ["expert"]), ("rc_beam_packet", 2, ["hard", "expert"]),
                           ("footing_packet", 2, ["hard", "expert"])):
        picks = [it["answer"][k] for it in make_split("spread", 120, [name], diffs)]
        top = max(picks.count(p) for p in set(picks))
        assert top / len(picks) < 0.35, (name, k, sorted(set(map(str, picks))))
