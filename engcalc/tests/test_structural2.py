"""Roof deck, shear tab and C&C packets: every cell builds, helpers match published worked examples, items are seeded."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engcalc.structural2 as S  # noqa: E402
from engcalc import DIFFICULTIES, make_item, make_split, score  # noqa: E402

TASKS = ["roof_deck_packet", "bolt_connection_packet", "wind_cc_packet"]

N_PARTS = {"easy": {2}, "medium": {3}, "hard": {3, 4}, "expert": {4, 5, 6}}

LABELS = {"deck": {d[0] for d in S.DECKS}, "gravity deck": {d[0] for d in S.DECKS},
          "fastening": {o[0] for o in S.DIAPH}, "governing": {"A", "B", "C"}, "clip": {c[0] for c in S.CLIPS}}


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("diff", DIFFICULTIES)
def test_builds_with_sane_answers(name, diff):
    items = make_split("test", 200, [name], [diff])
    assert len(items) == 200
    for it in items:
        assert len(it["parts"]) in N_PARTS[diff], it["id"]
        assert "Table 0: design basis" in it["question"]
        for p in it["parts"]:
            if p["kind"] == "num":
                assert math.isfinite(p["answer"]) and p["answer"] > 0, (it["id"], p)
            else:
                assert p["answer"] in LABELS[p["label"]], (it["id"], p)


def test_prompts_fit_the_context():
    longest = max(len(it["prompt"]) for it in make_split("eval", 25, TASKS))
    assert longest < 3300, longest


def test_same_seed_same_item():
    for name in TASKS:
        for d in DIFFICULTIES:
            assert make_item(name, "eval", d, 7) == make_item(name, "eval", d, 7)
    code = ("import json, engcalc.structural2; from engcalc import make_split; "
            "print(json.dumps(make_split('eval', 3, %r)))" % TASKS)
    root = Path(__file__).resolve().parents[1]
    outs = {subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                           env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout for seed in (1, 2, 3)}
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, TASKS)))


def test_graded_like_other_packets():
    for name in TASKS:
        for d in DIFFICULTIES:
            it = make_item(name, "eval", d, 0)
            boxes = [p["answer"] if p["kind"] == "pick" else f"{p['answer'] * (1.004 if p['rtol'] >= 0.01 else 1):.6g}"
                     for p in it["parts"]]
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 1.0, it["id"]
            boxes[-1] = "999999" if it["parts"][-1]["kind"] == "num" else "Z9"
            assert score(it, " ".join(f"\\boxed{{{b}}}" for b in boxes)) == 0.0, it["id"]


@pytest.mark.parametrize("name,label,diffs", [
    ("roof_deck_packet", "deck", ["easy"]), ("roof_deck_packet", "deck", ["medium"]),
    ("roof_deck_packet", "deck", ["hard"]), ("roof_deck_packet", "gravity deck", ["expert"]),
    ("roof_deck_packet", "deck", ["expert"]), ("roof_deck_packet", "fastening", ["hard", "expert"]),
    ("bolt_connection_packet", "governing", ["hard"]), ("bolt_connection_packet", "governing", ["expert"]),
    ("bolt_connection_packet", "bolts needed", ["expert"]), ("wind_cc_packet", "clip", ["expert"]),
])
def test_picks_are_spread(name, label, diffs):
    picks = [next(p["answer"] for p in it["parts"] if p["label"] == label)
             for it in make_split("spread", 150, [name], diffs)]
    top = max(picks.count(p) for p in set(picks))
    assert top / len(picks) < 0.5, (name, label, sorted(set(map(str, picks))))


def test_answers_hang_together():
    order = [d[0] for d in S.DECKS]
    pushed = 0
    for it in make_split("sane", 150, ["roof_deck_packet"], ["expert"]):
        w = it["work"]
        assert order.index(w["final"]) >= order.index(w["gauge"]), it["id"]
        pushed += w["final"] != w["gauge"]
    # the diaphragm check moves the gauge up on a fair share of expert items, not never and not always
    assert 0.15 < pushed / 150 < 0.85, pushed
    for it in make_split("sane", 150, ["bolt_connection_packet"], ["hard", "expert"]):
        w = it["work"]
        gov = {"A": w["bolts"], "B": w["block"], "C": w["weld"]}
        assert min(gov, key=gov.get) == w["gov"] == it["answer"][-2 if it["difficulty"] == "expert" else -1]
        assert w["bolts"] <= min(w["shear"], w["bearing"]) + 1e-9
    for it in make_split("sane", 150, ["wind_cc_packet"], ["expert"]):
        w = it["work"]
        caps = {c[0]: (c[3] if w["si"] else c[2]) for c in S.CLIPS}
        assert caps[w["clip"]] >= w["force"], it["id"]
        assert w["zone"] == ("2" if w["parapet"] >= w["limit"] else "3"), it["id"]


def test_deflection_can_push_the_gauge_up():
    pushed = [make_item("roof_deck_packet", "push", "medium", i)["work"]["pushed"] for i in range(200)]
    assert 0.1 < sum(pushed) / len(pushed) < 0.9


# --- roof deck


def test_deck_table_is_in_the_catalog_range():
    # published 22 ga 1-1/2 in B deck, triple span (Vulcraft 2025 as quoted at
    # https://theroofingbrief.com/metal-deck-roofing): 175 psf at 5 ft, 69 psf at 8 ft, 43 psf at L/240 at 8 ft;
    # 124 psf at 6 ft (https://metaldecking.com/news/how-to-read-interpret-metal-deck-load-tables-span-live-load-dead-load).
    # our table is our own, so only ask that it sits within 15% of a real one
    t = S.DECK_TABLE["B22"]
    for got, want in ((t[5][0], 175), (t[8][0], 69), (t[8][1], 43), (t[6][0], 124)):
        assert got == pytest.approx(want, rel=0.15)
    # heavier gauges carry more at every span
    for L in S.DECK_SPANS:
        col = [S.DECK_TABLE[d[0]][L] for d in S.DECKS]
        assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(col, col[1:]))


def test_deck_formulas_verco():
    # Verco Roof Deck Design Guide, triple span: +M = 0.1 w L^2 (ft-lb), deflection = 0.0069 w L^4 1728 / (E I),
    # E = 29,500,000 psi (https://www.vercodeck.com/files/datasheets/RoofDeckTechNotes-VercoMarch_25.pdf)
    w = S.deck_deflection_load(0.155, 8)
    assert 0.0069 * w * 8**4 * 1728 / (29.5e6 * 0.155) == pytest.approx(8 * 12 / 240)
    wa = S.deck_allowable(0.186, 8)
    assert 0.1 * wa * 64 == pytest.approx(50000 * 0.186 / 1.67 / 12)


def test_deck_gravity_verco_example():
    # Verco App. B.3 (ASD): D 10 psf, Lr 20 psf: D + Lr = 30 psf; deflection checked under Lr alone, 20 psf
    assert S.gravity_gauge(30, 20, 6) == "B22"
    # its governing case is D + 0.75(R + 0.6W) = 44.0 psf with R 31.2, W 23.5 psf: 22 ga, 8 ft single span 55 psf
    # passes; our triple-span B22 at 8 ft (73 psf) carries it too, but not L/240 under a 40 psf snow
    assert 10 + 0.75 * (31.2 + 0.6 * 23.5) == pytest.approx(44.0, abs=0.05)
    assert S.gravity_gauge(44, 20, 8) == "B22"
    assert S.gravity_gauge(50, 40, 8, deflection=False) == "B22"
    assert S.gravity_gauge(50, 40, 8) == "B20"


def test_diaphragm_pdhonline_example():
    # PDHonline S184 flexible metal deck: w 245 plf, L 135 ft, b 45 ft: reaction 16.54 kips, v 367.5 plf, chord 12.4
    # kips; other direction (L 45, b 135) about 41 plf (https://pdhonline.com/courses/s184/s184content.pdf)
    assert 245 * 135 / 2 / 1000 == pytest.approx(16.54, abs=0.005)
    assert S.diaphragm_shear(245, 135, 45) == pytest.approx(367.5)
    assert 245 * 135**2 / 8 / 45 / 1000 == pytest.approx(12.4, abs=0.05)
    assert S.diaphragm_shear(245, 45, 135) == pytest.approx(41, abs=0.5)


def test_diaphragm_omega_structuremag():
    # STRUCTURE magazine, Steel Deck Diaphragm Design 101: 22 ga WR deck 36/4 with sidelap screws, nominal
    # 0.740 klf, wind Omega 2.35 gives 0.315 klf (https://www.structuremag.org/article/steel-deck-diaphragm-design-101)
    assert 740 / S.OMEGA_DIAPH["wind"] == pytest.approx(315, abs=0.5)
    # our B22 36/4 options sit in the same range at 6 ft spans
    assert S.diaphragm_allowable(280, "B22", 6) <= 315 <= S.diaphragm_allowable(340, "B22", 6)


# --- shear tab


def test_shear_tab_skyciv_example():
    # https://skyciv.com/docs/skyciv-connection-design/design-of-steel-connections-using-aisc-360-16/
    # single-plate-shear-connection-design-example: 1 in A490-N (Fnv 68 ksi), PL 1/2 A572-50 (Fu 65), 3 bolts at
    # 3 in, Lev 1.5 in, dh 1.125 in, LRFD. One bolt 40.055 kip; plate tearout edge bolt 27.422, inner 54.844;
    # beam web (0.3 in) 32.906; effective group sum 93.234; block shear 86.074 (tension plane across a 1.3125 in
    # slot); 5/16 in welds both sides, 16.75 in total after end deductions: 116.59 kip
    phi = 0.75
    assert phi * S.bolt_shear(1.0, 68) == pytest.approx(40.055, abs=0.001)
    plate = S.bolt_bearings(3, 1.0, 1.125, 1.5, 0.5, 65)
    assert phi * plate[0] == pytest.approx(27.422, abs=0.001)
    assert phi * plate[1] == pytest.approx(54.844, abs=0.001)
    web = phi * S.bearing(3 - 1.125, 1.0, 0.3, 65)
    assert web == pytest.approx(32.906, abs=0.001)
    rv = phi * S.bolt_shear(1.0, 68)
    assert 2 * min(rv, web) + min(rv, phi * plate[0], web) == pytest.approx(93.234, abs=0.002)
    assert phi * S.block_shear(3, 1.5, 1.5, 0.5, 50, 65, 1.125, dh_t=1.3125) == pytest.approx(86.074, abs=0.002)
    # it uses sqrt(2)/2 for the throat, we use 0.707 as AISC prints: 0.04% apart
    assert phi * S.fillet_weld(0.3125, 16.75 / 2) == pytest.approx(116.59, abs=0.05)


def test_shear_tab_steelcalculator_example():
    # https://steelcalculator.app/guides/aisc-bolted-shear-tab-example: three 3/4 in A325-N bolts, 53.7 kips
    assert 0.75 * 3 * S.bolt_shear(0.75, 54) == pytest.approx(53.7, abs=0.05)


def test_shear_tab_rules():
    # 2.4 d t Fu caps the tearout once lc > 2 d
    assert S.bearing(3.0, 0.75, 0.25, 58) == pytest.approx(2.4 * 0.75 * 0.25 * 58)
    assert S.bearing(1.0, 0.75, 0.25, 58) == pytest.approx(1.2 * 1.0 * 0.25 * 58)
    # shear yield caps block shear when 0.6 Fy Agv < 0.6 Fu Anv
    agv, anv, ant = 0.25 * 7.5, 0.25 * (7.5 - 2.5 * 0.875), 0.25 * (2 - 0.5 * 0.875)
    want = min(0.6 * 58 * anv, 0.6 * 36 * agv) + 58 * ant
    assert S.block_shear(3, 1.5, 2.0, 0.25, 36, 58, 0.8125) == pytest.approx(want)
    st = S.tab_strengths(3, 0.75, 0.8125, 54, 0.25, 36, 58, 1.5, 2.0, 0.1875)
    assert st["bolts"] == pytest.approx(sum(min(S.bolt_shear(0.75, 54), b)
                                            for b in S.bolt_bearings(3, 0.75, 0.8125, 1.5, 0.25, 58)))
    assert st["weld"] == pytest.approx(0.6 * 70 * 0.707 * 0.1875 * 9 * 2)


# --- components and cladding


def test_cc_asce_guide_example():
    # ASCE Guide to the Wind Load Provisions of ASCE 7-16, ch 6 (CMU commercial building, Corpus Christi):
    # V 148 mph, Exposure C, h 15 ft, Kz 0.85: qh 40.5 psf in 7-16 form (Kd inside). 7-22 moves Kd out of qh and
    # into p, so the pressures are the same. Roof panel A = 10 ft^2: zone 1 -76.1, 1' -43.7, 2 -100.4, 3 -136.9 psf;
    # joist 30 ft span at 5 ft, A = 30 x 30/3 = 300 ft^2: GCp -1.09, -0.66, -1.52, -1.63 and p -51.4, -34.0, -68.9,
    # -73.3 psf (https://pdfcoffee.com/wind-loads-guide-to-the-wind-load-provisions-of-asce-7-16-pdf-free.html)
    kh = S.kz_at(S.KZ_FT, S.KZ["C"], 15)
    qh = S.velocity_pressure(kh, 1, 1, 148)
    assert qh * S.KD == pytest.approx(40.5, abs=0.05)
    for zone, want in (("1", -76.1), ("1'", -43.7), ("2", -100.4), ("3", -136.9)):
        assert S.cc_pressure(qh, S.roof_gcp(zone, 10), 0.18) == pytest.approx(want, abs=0.1)
    area = S.effective_area(30, 5)
    assert area == 300
    for zone, g, want in (("1", -1.09, -51.4), ("1'", -0.66, -34.0), ("2", -1.52, -68.9), ("3", -1.63, -73.3)):
        # the guide rounds GCp to two places before using it (zone 3 is -1.635 unrounded)
        assert S.roof_gcp(zone, area) == pytest.approx(g, abs=0.006)
        assert S.cc_pressure(qh, g, 0.18) == pytest.approx(want, abs=0.1)


def test_cc_log_interpolation_ced_example():
    # CED S05-019, flat roof C&C, h > 60 ft figure, areas in m^2 (0.93 to 46.45): zone 1 -1.40 to -0.90 gives
    # -1.31, -1.11, -0.99, -0.93 at 1.86, 9.29, 23.23, 37.16 m^2; zones 2/3 -2.30 to -1.60 give -2.18, -1.89, -1.72,
    # -1.64. qh 2.57 kPa: p = 2.57 (0.85)(-1.11) - 0.39 = -2.81 kPa (https://www.cedengineering.com/userfiles/S05-019.pdf)
    for a, z1, z2 in ((1.86, -1.31, -2.18), (9.29, -1.11, -1.89), (23.23, -0.99, -1.72), (37.16, -0.93, -1.64)):
        assert S.gcp_log(a, 0.93, -1.4, 46.45, -0.9) == pytest.approx(z1, abs=0.005)
        assert S.gcp_log(a, 0.93, -2.3, 46.45, -1.6) == pytest.approx(z2, abs=0.005)
    assert S.cc_pressure(2.57, -1.11, 0.18) == pytest.approx(-2.81, abs=0.01)
    assert S.gcp_log(0.5, 0.93, -1.4, 46.45, -0.9) == -1.4
    assert S.gcp_log(60, 0.93, -1.4, 46.45, -0.9) == -0.9


def test_cc_si_and_us_tables_agree():
    # the SI breakpoints are the ft^2 ones converted, so GCp at the same physical area matches to rounding
    for zone, *_ in S.CC_ROOF:
        for a in (5, 20, 80, 150, 400, 800):
            assert S.roof_gcp(zone, a * 0.092903, si=True) == pytest.approx(S.roof_gcp(zone, a), abs=0.003)


def test_cc_fastener_uplift_verco_example():
    # Verco App. B.3: deck fasteners, 0.6D + 0.6W with D 5 psf: zone 1 W -38.9 psf gives -20.3 psf net, zones 2 and 3
    # (3 ft parapet, zone 3 taken as zone 2) -51.3 psf gives -27.8 psf
    for w, want in ((-38.9, -20.3), (-51.3, -27.8)):
        assert 0.6 * 5 + 0.6 * w == pytest.approx(want, abs=0.05)
