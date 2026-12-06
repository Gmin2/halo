"""Packet answers re-derived from the packet text alone: tables parsed back out, memo numbers read by regex."""

import cmath
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engcalc import DIFFICULTIES, grade_parts, make_item, make_split, part_score, score  # noqa: E402

N = int(os.environ.get("ENGCALC_N", 60))
PACKETS = ["feeder_packet", "storm_packet", "floor_beam_packet", "pump_packet"]
NUM = r"(\d+(?:\.\d+)?)"


def tables(q):
    out = {}
    for block in q.split("\n\n"):
        lines = block.splitlines()
        if lines and lines[0].startswith("Table ") and len(lines) > 2:
            key = int(re.match(r"Table (\d+)", lines[0]).group(1))
            out[key] = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[3:]]
    return out


def num(pattern, text):
    m = re.search(pattern, text)
    assert m, (pattern, text)
    return float(m.group(1))


def memo(q):
    return q.split("\n\n")[1]


def check_feeder(q):
    t = tables(q)
    m = memo(q)
    v = num(r"DB-1, (\d+) V", m)
    s = 0j
    for name, rating, pf, cont, status in t[1]:
        if status != "on this feeder":
            continue
        pf = float(pf)
        x = float(rating.split()[0])
        if "kVA" in rating:
            p = x * pf
        elif "efficiency" in rating:
            p = x / float(rating.rsplit(" ", 1)[1])
        else:
            p = x
        s += (1.25 if cont == "yes" else 1) * cmath.rect(p / pf, math.acos(pf))
    i = abs(s) * 1000 / (math.sqrt(3) * v)
    need = i
    if 3 in t:
        amb = num(r"at (\d+) °C ambient", m)
        ng = num(r"with (\d+) circuits", m)
        need = i / (dict((float(a), float(f)) for a, f in t[3])[amb] * dict((float(a), float(f)) for a, f in t[4])[ng])
    size, r = next((float(a), float(c)) for a, b, c in t[2] if float(b) >= need)
    out = [i, size]
    if "Route" in m:
        if "ft of conduit" in m:
            a, b, c = re.search(r"Route: " + NUM + r" m of tray, a " + NUM + r" m riser, then " + NUM + " ft", m).groups()
            length = float(a) + float(b) + float(c) * 0.3048
        else:
            length = num(r"Route length " + NUM + " m", m)
        out.append(math.sqrt(3) * i * r * length / 1000 / v * 100)
    return out


def check_storm(q):
    t = tables(q)
    m = memo(q)
    a = ca = 0.0
    for name, area, c, drains in t[1]:
        if drains != "to inlet A":
            continue
        x = float(area.split()[0]) / (10000 if "m^2" in area else 1)
        a += x
        ca += x * float(c)
    rp = num(r"Design storm: (\d+)-year", m)
    col = [int(h.split("-")[0]) for h in ["2-", "10-", "25-", "100-"]].index(int(rp)) + 1
    d = [float(r[0]) for r in t[2]]
    ii = [float(r[col]) for r in t[2]]
    if "overland" in m:
        t0, length, vel = re.search(NUM + r" minutes of overland flow plus travel along " + NUM + " m of gutter and pipe at " + NUM, m).groups()
        tc = float(t0) + float(length) / float(vel) / 60
    else:
        tc = num(r"concentration is " + NUM + " minutes", m)
    i = float(np.interp(tc, d, ii))
    q_peak = ca / a * i * a / 360
    out = [ca / a, q_peak]
    if "Standard diameters" in m:
        n = num(r"Manning n = " + NUM, m)
        if " %" in m:
            s = num(r"laid at " + NUM + " %", m) / 100
        else:
            s = 1 / num(r"laid at 1 in (\d+)", m)
        dias = [float(x) for x in re.search(r"Standard diameters \(mm\): ([\d, ]+)", m).group(1).split(",")]
        # full pipe: R = D/4, so Q = (1/n) (pi/4) D^(8/3) 4^(-2/3) S^0.5
        out.append(next(dd for dd in dias if (math.pi / 4) * (dd / 1000) ** (8 / 3) * 4 ** (-2 / 3) * s**0.5 / n >= q_peak))
    return out


def check_beam(q):
    t = tables(q)
    m = memo(q)
    span = num(r"spanning " + NUM + " m", m)
    trib = num(r"beams at " + NUM + " m centres", m)
    use = re.search(r"floor use: ([^.]+)\. Dead", m).group(1)
    live = dict((u, float(x)) for u, x in t[2])[use] * trib
    part = re.search(r"partition allowance of " + NUM + " kPa, which counts as live load", m)
    if part:
        live += float(part.group(1)) * trib
    sw = num(r"self-weight " + NUM, m)
    if 1 in t:
        dead = 0.0
        for item, val in t[1]:
            mm = re.match(NUM + r" mm at " + NUM, val)
            dead += float(mm.group(1)) / 1000 * float(mm.group(2)) if mm else float(val.split()[0])
    else:
        dead = num(NUM + r" kPa in total", m)
    wd = dead * trib + sw
    wu = max(1.4 * wd, 1.2 * wd + 1.6 * live)
    mu = wu * span**2 / 8
    out = [wu, mu]
    if 3 in t:
        fy = num(r"Fy = (\d+) MPa", m)
        L = span * 1000
        best = None
        for name, mass, zx, ix in t[3]:
            ok = 0.9 * fy * float(zx) * 1e3 / 1e6 >= mu
            if "deflection" in m:
                ei = 200e3 * float(ix) * 1e6
                ok = ok and 5 * live * L**4 / (384 * ei) <= L / 360
                if "span/240" in m:
                    ok = ok and 5 * (wd + live) * L**4 / (384 * ei) <= L / 240
            if ok and (best is None or float(mass) < best[1]):
                best = (name, float(mass))
        out.append(best[0])
    return out


def check_pump(q):
    t = tables(q)
    m = memo(q)
    kw = 0.0
    for name, load, status in t[1]:
        if status == "duty":
            x = float(load.split()[0])
            kw += x / 3412.14 if "BTU" in load else x
    dt = num(r"differ by " + NUM + " K", m)
    rho = num(r"density " + NUM, m)
    cp = num(r"cp " + NUM, m)
    nu = num(r"viscosity " + NUM, m) * 1e-6
    eps = num(r"roughness " + NUM + " mm", m) / 1000
    flow = kw / (rho * cp * dt)
    fric = minor = 0.0
    for seg, length, dmm, k in t[2]:
        d = float(dmm) / 1000
        v = flow / (math.pi * d * d / 4)
        re_ = v * d / nu
        f = 0.25 / math.log10(eps / (3.7 * d) + 5.74 / re_**0.9) ** 2
        fric += f * float(length) / d * v * v / 19.62
        minor += float(k) * v * v / 19.62
    head = fric * (1.1 if "Add 10%" in m else 1) + minor
    for item, dp in t.get(3, []):
        head += float(dp.split()[0]) * 1000 / (rho * 9.81)
    out = [flow * 1000, head]
    if "efficiency" in m:
        out.append(rho * 9.81 * flow * head / num(r"Pump efficiency " + NUM, m) / 1000)
    return out


def basis_rule(t, item):
    return dict((r[0], r[1]) for r in t[0])[item]


def lin(xs, ys, x):
    return float(np.interp(x, xs, ys))


def check_feeder_expert(q):
    t, m = tables(q), memo(q)
    v = num(r"DB-1, (\d+) V", m)
    s = s1 = 0j
    for name, rating, pf, cont, status in t[1]:
        if status != "new, on DB-1":
            continue
        pf, x = float(pf), float(rating.split()[0])
        p = x * 0.7457 / float(rating.rsplit(" ", 1)[1]) if " hp " in rating else x * pf if "kVA" in rating else x
        s += (1.25 if cont == "yes" else 1) * cmath.rect(p / pf, math.acos(pf))
        s1 += cmath.rect(p / pf, math.acos(pf))
    i = abs(s) * 1000 / (math.sqrt(3) * v)
    i_load = abs(s1) * 1000 / (math.sqrt(3) * v)
    amb = num(r"ambient (\d+) °C", m)
    ka = lin([float(a) for a, f in t[3]], [float(f) for a, f in t[3]], amb)
    kg = dict((float(a), float(f)) for a, f in t[4])[num(r"shared by (\d+) circuits", m)]
    cables = [(float(a), float(b), float(c)) for a, b, c in t[2]]
    k = next(j for j, c in enumerate(cables) if c[1] >= i and c[1] * ka * kg >= i_load)
    a, b, c = re.search(r"Route: " + NUM + r" m of tray, a " + NUM + r" m riser, then " + NUM + " ft", m).groups()
    length = float(a) + float(b) + float(c) * 0.3048
    limit = num(r"at most " + NUM + "%", basis_rule(t, "voltage drop"))
    vd = [math.sqrt(3) * i_load * c[2] * length / 1000 / v * 100 for c in cables]
    final = next(cables[j][0] for j in range(k, len(cables)) if vd[j] <= limit)
    return [i, cables[k][0], vd[k], final]


def check_storm_expert(q):
    t, m = tables(q), memo(q)
    to_ha = {"ha": 1, "m^2": 1e-4, "acres": 0.404686}
    ca = {"A": 0.0, "B": 0.0}
    for name, area, c, to in t[1]:
        if to.startswith("inlet "):
            x, unit = area.split()
            ca[to[-1]] += float(c) * float(x) * to_ha[unit]
    rule = basis_rule(t, "peak flow")
    col = ["2", "10", "25", "100"].index(re.search(r"(\d+)-year", rule).group(1)) + 1
    d = [float(r[0]) for r in t[2]]
    ii = [float(r[col]) for r in t[2]]
    pipes_rule = basis_rule(t, "pipes")
    n = num(r"n = " + NUM, pipes_rule)
    dias = [float(x) for x in re.search(r"mm: ([\d, ]+)\)", pipes_rule).group(1).split(",")]
    t0, gl, gv = re.search(r"overland time is " + NUM + r" min, then " + NUM + r" ft of gutter at " + NUM, m).groups()
    tc_a = float(t0) + float(gl) * 0.3048 / (float(gv) * 0.3048) / 60
    q_a = ca["A"] * lin(d, ii, tc_a) / 360
    pl, sa = re.search(r"pipe A \(" + NUM + r" m at 1 in (\d+)\)", m).groups()
    sb = num(r"pipe B leaves inlet B at 1 in (\d+)", m)

    def full(dd, s):  # Q and V full, R = D/4
        a = math.pi * (dd / 1000) ** 2 / 4
        vel = (dd / 4000) ** (2 / 3) * math.sqrt(s) / n
        return a * vel, vel

    da = next(dd for dd in dias if full(dd, 1 / float(sa))[0] >= q_a)
    tc_b = max(tc_a + float(pl) / full(da, 1 / float(sa))[1] / 60, num(r"own inlet time is " + NUM, m))
    q_b = (ca["A"] + ca["B"]) * lin(d, ii, tc_b) / 360
    db = next(dd for dd in dias if dd >= da and full(dd, 1 / sb)[0] >= q_b)
    return [q_a, da, q_b, db]


def check_beam_expert(q):
    t, m = tables(q), memo(q)
    span = num(r"spanning " + NUM + " m", m)
    trib = num(r"beams at " + NUM + " m centres", m)
    use = re.search(r"floor use: ([^.]+)\. Pick", m).group(1)
    l0 = dict((u, float(x)) for u, x in t[2])[use]
    kat = 2 * span * trib
    live = l0
    if l0 <= 4.79 and not use.startswith("Assembly") and kat >= 37.16:
        live = max(l0 * (0.25 + 4.57 / kat**0.5), l0 / 2)
    dead = 0.0
    for item, val in t[1]:
        mm = re.match(NUM + r" mm at " + NUM, val)
        if mm:
            dead += float(mm.group(1)) / 1000 * float(mm.group(2))
        else:
            dead += float(val.split()[0]) * (0.04788026 if "psf" in val else 1)
    fy = num(r"Fy = (\d+) MPa", basis_rule(t, "strength"))
    L = span * 1000
    for name, mass, zx, ix in sorted(t[3], key=lambda r: float(r[1])):
        wd = dead * trib + float(mass) * 9.81e-3
        wl = live * trib
        mu = max(1.4 * wd, 1.2 * wd + 1.6 * wl) * span**2 / 8
        ei = 200e3 * float(ix) * 1e6
        if (0.9 * fy * float(zx) / 1e3 >= mu and 5 * wl * L**4 / (384 * ei) <= L / 360
                and 5 * (wd + wl) * L**4 / (384 * ei) <= L / 240):
            return [live, mu, name, 5 * (wd + wl) * L**4 / (384 * ei)]
    raise AssertionError("no section works")


def check_pump_expert(q):
    t, m = tables(q), memo(q)
    kw = 0.0
    for name, load, status in t[1]:
        if status == "duty":
            x = float(load.split()[0])
            kw += x / 3412.14 if "BTU" in load else x * 3.516853 if "TR" in load else x
    ts = num(r"Supply at " + NUM + " °C", m)
    dt = num(r"return " + NUM + " K warmer", m)
    props = [[float(c) for c in r] for r in t[3]]
    tm = ts + dt / 2
    rho, cp, nu = (lin([r[0] for r in props], [r[k] for r in props], tm) for k in (1, 2, 3))
    nu *= 1e-6
    flow = kw / (rho * cp * dt)
    ids = dict((a, float(b)) for a, b in t[4])
    eps = num(r"roughness " + NUM + " mm", basis_rule(t, "pipe friction")) / 1000
    fric = minor = 0.0
    for seg, length, size, k in t[2]:
        x, unit = length.split()
        length = float(x) * (0.3048 if unit == "ft" else 1)
        d = ids[size] / 1000
        v = flow / (math.pi * d * d / 4)
        f = 0.25 / math.log10(eps / (3.7 * d) + 5.74 / (v * d / nu) ** 0.9) ** 2
        fric += f * length / d * v * v / 19.62
        minor += float(k) * v * v / 19.62
    evap = num(r"evaporator " + NUM + " kPa", m)
    coil = num(r"valve " + NUM + " psi", m)
    head = 1.1 * fric + minor + (evap + coil * 6.894757) * 1000 / (rho * 9.81)
    shaft = rho * 9.81 * flow * head / num(r"efficiency " + NUM, m) / 1000
    motors = [float(x) for x in re.search(r"kW: ([\d., ]+)\)", basis_rule(t, "motor")).group(1).split(",")]
    return [flow * 1000, head, shaft, next(x for x in motors if x >= 1.15 * shaft)]


EXPERT = {"feeder_packet": check_feeder_expert, "storm_packet": check_storm_expert,
          "floor_beam_packet": check_beam_expert, "pump_packet": check_pump_expert}

CHECKERS = {"feeder_packet": check_feeder, "storm_packet": check_storm, "floor_beam_packet": check_beam,
            "pump_packet": check_pump}


@pytest.mark.parametrize("name", PACKETS)
@pytest.mark.parametrize("diff", DIFFICULTIES)
def test_packet_matches_independent_solve(name, diff):
    for i in range(N):
        it = make_item(name, "test", diff, i)
        want = (EXPERT if diff == "expert" else CHECKERS)[name](it["question"])
        assert len(want) == len(it["parts"]) == len(it["answer"]), it["id"]
        for p, w in zip(it["parts"], want):
            if p["kind"] == "pick":
                assert w == p["answer"], (it["id"], p, w)
            else:
                assert math.isfinite(p["answer"]) and p["answer"] > 0, (it["id"], p)
                assert abs(w - p["answer"]) <= 2e-4 * abs(p["answer"]), (it["id"], p, w, it["question"])


def test_prompts_fit_the_context():
    """Packets must leave room for 16k of output inside max-model-len 17408 (chars/3 overestimates tokens)."""
    longest = max(len(it["prompt"]) for it in make_split("eval", 25, PACKETS))
    assert longest / 3 < 1024, longest


def answer_text(it, wrong=None):
    parts = []
    for k, p in enumerate(it["parts"]):
        ok = 1.004 if p["rtol"] >= 0.01 else 1
        v = p["answer"] if p["kind"] == "pick" else f"{p['answer'] * (1.05 if k == wrong else ok):.6g}"
        parts.append(f"so part {k + 1} is \\boxed{{{v}}}")
    return "working... \\boxed{999} " + "\n".join(parts)


def test_packet_grading():
    for name in PACKETS:
        it = make_item(name, "eval", "hard", 3)
        assert score(it, answer_text(it)) == 1.0
        assert grade_parts(it, answer_text(it, wrong=1)) == [True, False, True]
        assert score(it, answer_text(it, wrong=1)) == 0.0
        assert part_score(it, answer_text(it, wrong=1)) == pytest.approx(2 / 3)
        assert part_score(it, "only \\boxed{1}") == 0.0
        assert score(it, "") == 0.0


def test_pick_labels_are_forgiving_about_format():
    it = {"parts": [{"kind": "pick", "answer": "W530x74", "rtol": 0}]}
    for text in ("\\boxed{W530x74}", "\\boxed{\\text{W530×74}}", "\\boxed{w530 x 74}", "\\boxed{W530\\times74}"):
        assert score(it, text) == 1.0, text
    assert score(it, "\\boxed{W530x66}") == 0.0


def test_single_answer_items_unchanged():
    it = make_item("beam", "eval", "easy", 0)
    assert "parts" not in it and isinstance(it["answer"], float)
    assert part_score(it, f"\\boxed{{{it['answer']}}}") == score(it, f"\\boxed{{{it['answer']}}}") == 1.0


def test_packets_same_in_a_fresh_process():
    code = "import json; from engcalc import make_split; print(json.dumps(make_split('eval', 3, %r)))" % PACKETS
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert json.loads(outs.pop()) == json.loads(json.dumps(make_split("eval", 3, PACKETS)))


def test_picks_are_spread():
    """The table pick should not collapse onto one answer, or a model could guess it."""
    for name, k, diffs in (("feeder_packet", 1, ["medium", "hard"]), ("storm_packet", 2, ["medium", "hard"]),
                           ("floor_beam_packet", 2, ["medium", "hard"]), ("feeder_packet", 3, ["expert"]),
                           ("storm_packet", 3, ["expert"]), ("floor_beam_packet", 2, ["expert"]),
                           ("pump_packet", 3, ["expert"])):
        picks = [it["answer"][k] for it in make_split("spread", 120, [name], diffs)]
        top = max(picks.count(p) for p in set(picks))
        assert top / len(picks) < 0.35, (name, k, sorted(set(picks)))


def test_expert_size_check_fails_often_enough():
    """The voltage drop check has to push the pick up a size on a real share of feeders, or it tests nothing."""
    items = make_split("spread", 120, ["feeder_packet"], ["expert"])
    up = sum(it["answer"][3] != it["answer"][1] for it in items) / len(items)
    assert 0.15 < up < 0.6, up
