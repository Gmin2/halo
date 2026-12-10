"""Load packets: every draw builds, the helpers match published worked examples, items are seeded."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engcalc.loads as L  # noqa: E402
from engcalc import DIFFICULTIES, TASKS, make_item, make_split, score  # noqa: E402

LOADS = ["wind_mwfrs_packet", "seismic_elf_packet", "snow_packet", "diaphragm_packet"]

N_PARTS = {"easy": {2}, "medium": {3}, "hard": {3, 4}, "expert": {4, 5}}


@pytest.mark.parametrize("name", LOADS)
@pytest.mark.parametrize("diff", DIFFICULTIES)
def test_builds_with_sane_answers(name, diff):
    for i in range(200):
        it = make_item(name, "test", diff, i)
        assert len(it["parts"]) in N_PARTS[diff], it["id"]
        assert "Table 0: design basis" in it["question"]
        for p in it["parts"]:
            if p["kind"] == "num":
                assert math.isfinite(p["answer"]) and p["answer"] > 0, (it["id"], p)
            else:
                assert p["answer"] in {d[0] for d in L.DECKS}


def test_bound_switches_stay_clear_of_their_edges():
    for i in range(200):
        w = make_item("seismic_elf_packet", "test", "expert", i)["work"]
        assert abs(w["basic"] / w["cap"] - 1) > 0.02
        assert all(abs(w["t"] / e - 1) > 0.02 for e in (0.5, 2.5))
        s = make_item("snow_packet", "test", "expert", i)["work"]
        assert abs(s["hd_lee"] / s["hc"] - 1) > 0.02
        wd = make_item("wind_mwfrs_packet", "test", "hard", i)["work"]
        assert all(abs(wd["ratio"] / e - 1) > 0.02 for e in (1, 2, 4))


def test_prompts_fit_the_context():
    longest = max(len(it["prompt"]) for it in make_split("eval", 25, LOADS))
    assert longest / 3 < 1024, longest


def test_same_seed_same_item():
    for name in LOADS:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)
    code = ("import json, engcalc.loads; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % LOADS)
    root = Path(__file__).resolve().parents[1]
    outs = {subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout for seed in (1, 2)}
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, LOADS)))


def test_graded_like_other_packets():
    for name in LOADS:
        it = make_item(name, "eval", "expert", 0)
        boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer'] * 1.004:.6g}" for p in it["parts"]]
        assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0


def test_diaphragm_pick_is_spread():
    picks = [it["answer"][-1] for it in make_split("spread", 120, ["diaphragm_packet"], ["medium", "hard", "expert"])]
    assert max(picks.count(p) for p in set(picks)) / len(picks) < 0.5, sorted(set(picks))


# --- published worked examples


def test_wind_structsuite_example():
    # https://structsuite.com/guides/wind-load-calculation-example-asce7-22-chapter-27-gable-roof-house
    # V 100 mph, Exposure C, h 22 ft: Kz 0.916, qh 23.45 psf, windward at h (-GCpi) 17.14, leeward (+GCpi) -12.06,
    # wind along the ridge L/B = 1.5 gives Cp -0.4 and -10.36 psf
    kh = L.kz_at(L.KZ_FT, L.KZ["C"], 22)
    assert kh == pytest.approx(0.916, abs=1e-9)
    qh = L.velocity_pressure(kh, 1, 1, 100)
    assert qh == pytest.approx(23.45, abs=0.005)
    assert L.wall_pressure(qh, 0.8, qh, -0.18) == pytest.approx(17.14, abs=0.01)
    assert L.wall_pressure(qh, L.leeward_cp(1), qh, 0.18) == pytest.approx(-12.06, abs=0.01)
    assert L.leeward_cp(1.5) == pytest.approx(-0.4)
    assert L.wall_pressure(qh, L.leeward_cp(1.5), qh, 0.18) == pytest.approx(-10.36, abs=0.01)
    # its q at 15 ft: 0.00256 x 0.85 x 100^2 = 21.76 psf
    assert L.velocity_pressure(L.kz_at(L.KZ_FT, L.KZ["C"], 10), 1, 1, 100) == pytest.approx(21.76)


def test_kz_rows_follow_the_7_22_formula():
    # ASCE 7-22 Table 26.10-1 note: Kz = 2.41 (z/zg)^(2/alpha). the constants quoted online differ a little
    # (C about 9.8 and 2460 ft, D about 11.5 and 1935 ft), so this only catches a typo in a table row
    for exp, a, zg in (("C", 9.8, 2460), ("D", 11.5, 1935)):
        for z, k in zip(L.KZ_FT, L.KZ[exp]):
            assert 2.41 * (z / zg) ** (2 / a) == pytest.approx(k, abs=0.02), (exp, z)


def test_wind_force_bands():
    # a uniform qz would make the force (windward + leeward) qh Kd G (0.8 + |Cp|) B h; check the banding against it
    bands = L.windward_bands(L.KZ_FT, [1.0] * 12, 37)
    assert [b[1] for b in bands] == [15, 20, 25, 30, 37]
    f, m = L.wind_force(bands, 20.0, 20.0, -0.5, 100, 37)
    assert f == pytest.approx(20 * 0.85 * 0.85 * 1.3 * 100 * 37)
    assert m == pytest.approx(f * 37 / 2)


def test_seismic_structsuite_example():
    # https://structsuite.com/guides/seismic-base-shear-example-asce7-22-two-story-wood-house
    # SDS 1.0, SD1 0.6, R 6.5, Ie 1, hn 20 ft, all other systems: Ta 0.189 s, Cs 0.1538, W 81,100 lb, V 12,477 lb,
    # k = 1, roof (45,300 lb at 20 ft) 8,943 lb, second floor (35,800 lb at 10 ft) 3,534 lb
    ta = L.approx_period(0.02, 0.75, 20)
    assert ta == pytest.approx(0.189, abs=5e-4)
    cs = L.seismic_cs(1.0, 0.6, ta, 8, 6.5, 1.0)[0]
    assert cs == pytest.approx(0.1538, abs=5e-5)
    v = cs * 81100
    assert v == pytest.approx(12477, abs=1)
    assert L.k_exponent(ta) == 1
    f2, froof = L.story_forces([35800, 45300], [10, 20], v, 1)
    assert froof == pytest.approx(8943, abs=1) and f2 == pytest.approx(3534, abs=1)
    # its Cu Ta = 1.4 x 0.189 = 0.265 s for SD1 >= 0.3
    assert L.cu_factor(0.6) * ta == pytest.approx(0.265, abs=5e-4)


def test_seismic_rules():
    # 12.8.3 k linear from 1 at 0.5 s to 2 at 2.5 s; Table 12.8-1 Cu
    assert [L.k_exponent(t) for t in (0.4, 1.5, 3.0)] == [1, 1.5, 2]
    assert [L.cu_factor(s) for s in (0.05, 0.125, 0.25, 0.5)] == pytest.approx([1.7, 1.65, 1.45, 1.4])
    # long period past TL, and the S1 >= 0.6 floor
    assert L.seismic_cs(1.0, 0.6, 5.0, 4, 8, 1.0)[2] == pytest.approx(0.6 * 4 / 25 / 8)
    assert L.seismic_cs(0.8, 1.0, 3.0, 8, 8, 1.0, s1=0.9)[0] == pytest.approx(0.5 * 0.9 / 8)


def test_snow_drift_7_22_example():
    # SE Vertical Exam Prep, ASCE 7-22 roof step: https://www.youtube.com/watch?v=35ocNXmSkYI
    # pg 40 psf, W2 0.35, balanced 28 psf, upper roof 80 ft: gamma 19.2 pcf, hd 2.55 ft, w 10.2 ft, pd about 49 psf;
    # windward over the 120 ft lower roof: 2.93 ft, times 0.75 = 2.2 ft
    assert L.flat_snow(1.0, 1.0, 40) == pytest.approx(28)
    assert L.snow_density(40) == pytest.approx(19.2)
    hd = L.drift_height(40, 80, 0.35)
    assert hd == pytest.approx(2.55, abs=0.005)
    assert L.leeward_shape(hd, 8.54) == pytest.approx((hd, 10.2), abs=0.02)
    assert hd * 19.2 == pytest.approx(49, abs=0.5)
    assert L.drift_height(40, 120, 0.35) == pytest.approx(2.93, abs=0.005)
    assert 0.75 * L.drift_height(40, 120, 0.35) == pytest.approx(2.2, abs=0.01)


def test_snow_shapes():
    assert L.snow_density(150) == 30
    assert L.leeward_shape(4.0, 2.0) == (2.0, 16.0)  # 4 hd^2/hc = 32 capped at 8 hc
    assert L.leeward_shape(3.0, 2.5) == pytest.approx((2.5, 14.4))
    assert [L.slope_factor(a, 30) for a in (20, 50, 70)] == pytest.approx([1, 0.5, 0])


def test_joist_moment_against_numeric_integration():
    assert L.joist_moment(30, 4, 25, 0, 1) == pytest.approx(4 * 25 * 900 / 8)
    span, s, pb, pd, w = 32.0, 5.0, 22.0, 60.0, 11.0
    n = 64000
    dx = span / n
    load = [s * (pb + (pd * (1 - (i + 0.5) * dx / w) if (i + 0.5) * dx < w else 0)) for i in range(n)]
    ra = sum(q * (span - (i + 0.5) * dx) for i, q in enumerate(load)) * dx / span
    shear, moment, best = ra, 0.0, 0.0
    for q in load:
        moment += shear * dx - q * dx * dx / 2
        shear -= q * dx
        best = max(best, moment)
    assert L.joist_moment(span, s, pb, pd, w) == pytest.approx(best, rel=1e-5)


def test_diaphragm_apa_example():
    # APA Designing Engineered Wood Diaphragm Systems handout, simple diaphragm: w 516 plf (ASD), L 192 ft,
    # b 120 ft, v = wL/2b = 413 plf (https://www.apawood.org/designing-engineered-wood-diaphragm-systems)
    v, chord = L.diaphragm(516, 192, 120)
    assert v == pytest.approx(413, abs=0.5)
    assert chord == pytest.approx(516 * 192**2 / 8 / 120)


def test_holddown_structsuite_example():
    # https://structsuite.com/guides/how-to-design-a-wood-shear-wall-sdpws-2021, step 8: 298.3 plf on a 6 ft wall,
    # h 9 ft, D 400 plf at 0.46 (0.6 - 0.14 SDS with SDS 1.0), dead arm 2.875 ft, beff 5.510 ft: T = 2,347.2 lb
    t = L.holddown(298.3, 6, 9, 400, 0.6 - 0.14 * 1.0, arm_t=5.510, arm_d=2.875)
    assert t == pytest.approx(2347.2, abs=1)
