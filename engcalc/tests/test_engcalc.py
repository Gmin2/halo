"""Gold answers are re-derived from the question text alone, by a different method where one exists.

run: uv run --with numpy --with pytest pytest -q tests
"""

import hashlib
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

from engcalc import BASE_DIFFICULTIES, TASKS, extract, make_item, make_split, score  # noqa: E402

N = int(os.environ.get("ENGCALC_N", 60))


def nums(pattern, text):
    m = re.search(pattern, text)
    assert m, (pattern, text)
    return [float(g) for g in m.groups()]


def num(pattern, text):
    return nums(pattern, text)[0]


# --- structural


def beam_numeric(L, w, P, a, EI, n=200001):
    """Moment and deflection on a fine grid, curvature integrated twice, v(0) = v(L) = 0."""
    x = np.linspace(0, L, n)
    ra = w * L / 2 + P * (L - a) / L
    m = ra * x - w * x**2 / 2 - P * np.clip(x - a, 0, None)
    k = m / EI
    dx = x[1] - x[0]
    slope = np.concatenate([[0], np.cumsum((k[1:] + k[:-1]) / 2) * dx])
    v = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) / 2) * dx])
    v = v - x / L * v[-1]
    return x, m, -v


def check_beam(it):
    q = it["question"]
    L = num(r"spans? (?:of )?(\d+(?:\.\d+)?) m", q)
    w = num(r"(\d+(?:\.\d+)?) kN/m", q) if "kN/m" in q and "only a point" not in q else 0.0
    P, a = (nums(r"(\d+(?:\.\d+)?) kN located (\d+(?:\.\d+)?) m", q)) if "located" in q else (0.0, 0.0)
    E = num(r"E = (\d+(?:\.\d+)?) GPa", q) * 1e3 if "GPa" in q else 1.0
    if "× 10^6 mm^4" in q:
        I = num(r"I = (\d+(?:\.\d+)?) × 10\^6", q) * 1e6
    elif "cm^4" in q:
        I = num(r"I = (\d+(?:\.\d+)?) cm\^4", q) * 1e4
    elif "rectangle" in q:
        b, h = nums(r"rectangle (\d+(?:\.\d+)?) mm wide and (\d+(?:\.\d+)?) mm deep", q)
        I = b * h**3 / 12
    else:
        I = 1.0
    # mm and N throughout
    if "cantilever" in q.lower():
        x = np.linspace(0, L * 1e3, 200001)
        m = w * (L * 1e3 - x) ** 2 / 2
        k = m / (E * I)
        dx = x[1] - x[0]
        slope = np.concatenate([[0], np.cumsum((k[1:] + k[:-1]) / 2) * dx])
        v = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) / 2) * dx])
        return m.max() / 1e6 if "bending moment" in q else v[-1]
    x, m, v = beam_numeric(L * 1e3, w, P * 1e3, a * 1e3, E * I)
    if "bending moment" in q:
        return m.max() / 1e6
    if "right support" in q:
        return P * a / L
    if "midspan" in q:
        return np.interp(L * 1e3 / 2, x, v)
    if "under the load" in q:
        return np.interp(a * 1e3, x, v)
    if "maximum deflection" in q:
        return v.max()
    raise AssertionError(q)


def check_column(it):
    q = it["question"]
    E = num(r"E = (\d+(?:\.\d+)?) GPa", q) * 1e3
    K = 1.0 if "pinned at both" in q else 2.0 if "free at the top" in q else 0.5
    if "solid circular" in q:
        d = num(r"diameter (\d+(?:\.\d+)?) mm", q)
        I = math.pi * d**4 / 64
        A = math.pi * d**2 / 4
    elif "rectangular" in q:
        b, h = nums(r"(\d+(?:\.\d+)?) mm × (\d+(?:\.\d+)?) mm", q)
        I = min(b * h**3, h * b**3) / 12
        A = b * h
    else:
        do, t = nums(r"outside diameter (\d+(?:\.\d+)?) mm and wall thickness (\d+(?:\.\d+)?) mm", q)
        # thin ring integration as a cross-check of the hollow section formula
        r = np.linspace(do / 2 - t, do / 2, 20001)
        f = math.pi * r**3
        I = float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(r)))
        A = math.pi * (do**2 - (do - 2 * t) ** 2) / 4
    if "greatest length" in q:
        load = num(r"axial load of (\d+(?:\.\d+)?) kN", q) * 1e3
        fs = num(r"factor of safety of (\d+(?:\.\d+)?)", q)
        return math.pi * math.sqrt(E * I / (fs * load)) / K / 1e3
    L = num(r"(?:length of|length|is) (\d+(?:\.\d+)?) m(?: long| is|\.| and|,)", q) * 1e3
    pcr = math.pi**2 * E * I / (K * L) ** 2
    if "axial stress" in q:
        return pcr / A
    if "factor of safety" in q:
        return pcr / num(r"factor of safety of (\d+(?:\.\d+)?)", q) / 1e3
    return pcr / 1e3


def check_dc(it):
    """Modified nodal analysis with numpy, voltage sources as extra unknowns."""
    q = it["question"]
    nodes = ["G"] + re.search(r"has nodes ([A-Z, ]+) and a ground", q).group(1).split(", ")
    ix = {n: i for i, n in enumerate(nodes)}
    res = []
    for k, val, unit, p, r in re.findall(r"R(\d+) = (\d+(?:\.\d+)?) (k?)Ω between ([A-Z]) and ([A-Z])", q):
        res.append((int(k), float(val) * (1000 if unit else 1), p, r))
    vsrc = [("A", num(r"holds node A at \+(\d+(?:\.\d+)?) V", q))]
    m2 = re.search(r"second ideal source holds node ([A-Z]) at (-?\d+(?:\.\d+)?) V", q)
    if m2:
        vsrc.append((m2.group(1), float(m2.group(2))))
    isrc = re.search(r"(\d+(?:\.\d+)?) mA current source drives current from G into node ([A-Z])", q)
    n = len(nodes) - 1
    size = n + len(vsrc)
    a = np.zeros((size, size))
    b = np.zeros(size)
    for _, r, p, s in res:
        for u, v in ((p, s), (s, p)):
            if u != "G":
                a[ix[u] - 1, ix[u] - 1] += 1 / r
                if v != "G":
                    a[ix[u] - 1, ix[v] - 1] -= 1 / r
    for j, (node, volts) in enumerate(vsrc):
        a[ix[node] - 1, n + j] = 1
        a[n + j, ix[node] - 1] = 1
        b[n + j] = volts
    if isrc:
        b[ix[isrc.group(2)] - 1] += float(isrc.group(1)) / 1000
    x = np.linalg.solve(a, b)
    volt = {"G": 0.0, **{nd: x[ix[nd] - 1] for nd in nodes[1:]}}
    if "voltage at node" in q:
        return volt[re.search(r"voltage at node ([A-Z])", q).group(1)]
    k = int(re.search(r"(?:through|in) R(\d+)", q).group(1))
    _, r, p, s = next(t for t in res if t[0] == k)
    if "power" in q:
        return (volt[p] - volt[s]) ** 2 / r * 1000
    sign = 1 if re.search(rf"flows from {p} to {s}\b", q) else -1
    return sign * (volt[p] - volt[s]) / r * 1000


def check_pf(it):
    """Phasor arithmetic per phase; capacitor answers are checked by the power factor they produce."""
    q = it["question"]
    vl = num(r"(\d+) V", q)
    pf1 = num(r"power factor of (\d+(?:\.\d+)?) lagging", q) if "power factor of" in q else num(r"runs at (\d+(?:\.\d+)?) lagging", q)
    if "hp" in q:
        p = num(r"delivers (\d+(?:\.\d+)?) hp", q) * 745.7 / (num(r"efficiency of (\d+(?:\.\d+)?)%", q) / 100)
    else:
        p = num(r"(\d+(?:\.\d+)?) kW", q) * 1e3
    s1 = p / pf1 * complex(pf1, math.sin(math.acos(pf1)))
    i1 = abs(s1 / 3 / (vl / math.sqrt(3)))
    if "line current?" in q:
        return i1
    pf2 = num(r"(?:raise the power factor to|raises the power factor to) (\d+(?:\.\d+)?)", q)
    if "fall" in q:
        s2 = complex(p, p * math.tan(math.acos(pf2)))
        return i1 - abs(s2 / 3 / (vl / math.sqrt(3)))
    target = complex(p, p * math.tan(math.acos(pf2)))
    if "kvar" in it["unit"]:
        return (s1 - target).imag / 1e3
    f = num(r"(\d+) Hz", q)
    c = it["answer"] * 1e-6
    vph = vl if "delta" in q else vl / math.sqrt(3)
    qcap = 3 * vph**2 * 2 * math.pi * f * c
    s2 = s1 - 1j * qcap
    got_pf = s2.real / abs(s2)
    assert abs(got_pf - pf2) < 1e-6, (got_pf, pf2)
    return it["answer"]


def channel_numeric(b, y, z, n, s, k):
    a = (b + z * y) * y
    p = b + 2 * math.hypot(y, z * y)
    return k / n * a * (a / p) ** (2 / 3) * math.sqrt(s)


def check_manning(it):
    q = it["question"]
    n = num(r"n = (\d+(?:\.\d+)?)", q)
    m = re.search(r"1 in (\d+)", q)
    s = 1 / float(m.group(1)) if m else num(r"(?:slope is|bed slope) (\d+(?:\.\d+)?)", q)
    z = num(r"(\d+(?:\.\d+)?) (?:horizontal to 1 vertical|H : 1 V)", q) if ("horizontal" in q or "H : 1 V" in q) else 0.0
    k = 1.486 if "US customary" in q else 1.0
    if "normal depth" in q:
        qq = num(r"discharge of (\d+(?:\.\d+)?) m\^3/s", q)
        b = num(r"(\d+(?:\.\d+)?) m (?:wide|bottom width)", q)
        y = it["answer"]
        assert abs(channel_numeric(b, y, z, n, s, k) - qq) < 1e-6 * qq
        return y
    if "US customary" in q:
        b = num(r"bottom width of (\d+(?:\.\d+)?) ft", q)
        y = num(r"(\d+(?:\.\d+)?) ft deep", q)
    else:
        b = num(r"(\d+(?:\.\d+)?) m wide", q) if "m wide" in q else num(r"bottom width of (\d+(?:\.\d+)?) m", q)
        y = num(r"depth of (\d+(?:\.\d+)?) m", q)
    qq = channel_numeric(b, y, z, n, s, k)
    if "velocity" in q:
        return qq / ((b + z * y) * y)
    return qq


def check_wall(it):
    q = it["question"]
    h = num(r"retains (\d+(?:\.\d+)?) m", q)
    g = num(r"unit weight (\d+(?:\.\d+)?) kN", q)
    phi = math.radians(num(r"friction angle (\d+(?:\.\d+)?)°", q))
    ka = math.tan(math.pi / 4 - phi / 2) ** 2
    sur = num(r"surcharge of (\d+(?:\.\d+)?) kPa", q) if "surcharge" in q else 0.0
    d = num(r"water table is (\d+(?:\.\d+)?) m", q) if "water table" in q else h
    gs = num(r"saturated unit weight is (\d+(?:\.\d+)?)", q) if "water table" in q else g
    z = np.linspace(0, h, 400001)
    sv = sur + np.where(z <= d, g * z, g * d + (gs - 9.81) * (z - d))
    u = np.where(z <= d, 0, 9.81 * (z - d))
    p = ka * sv + u
    dz = z[1] - z[0]
    f = np.sum((p[1:] + p[:-1]) / 2) * dz
    arm = h - z
    m = np.sum((p[1:] * arm[1:] + p[:-1] * arm[:-1]) / 2) * dz
    if "at its base" in q:
        return p[-1]
    if "moment" in q:
        return m
    if "what height" in q:
        return m / f
    return f


def check_shaft(it):
    q = it["question"]
    rpm = num(r"at (\d+(?:\.\d+)?) rev/min", q)
    p = num(r"(\d+(?:\.\d+)?) hp", q) * 745.7 if " hp" in q else num(r"(\d+(?:\.\d+)?) kW", q) * 1e3
    t = p / (rpm * 2 * math.pi / 60) * 1e3
    g = num(r"G = (\d+(?:\.\d+)?) GPa", q) * 1e3 if "G =" in q else None

    def polar(do, di=0.0):
        r = np.linspace(di / 2, do / 2, 20001)
        f = 2 * math.pi * r**3
        return float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(r)))

    if "hollow" in q:
        kk = num(r"to be (\d+(?:\.\d+)?) times", q)
        ta = num(r"must not exceed (\d+(?:\.\d+)?) MPa", q)
        tw = math.radians(num(r"must not exceed (\d+(?:\.\d+)?)° per metre", q)) / 1e3
        do = it["answer"]
        j = polar(do, kk * do)
        stress = t * do / 2 / j
        twist = t / (g * j)
        assert stress <= ta * (1 + 1e-6) and twist <= tw * (1 + 1e-6)
        assert abs(stress / ta - 1) < 1e-4 or abs(twist / tw - 1) < 1e-4
        return do
    if "minimum shaft diameter" in q:
        ta = num(r"allowable shear stress is (\d+(?:\.\d+)?) MPa", q)
        d = it["answer"]
        assert abs(t * d / 2 / polar(d) / ta - 1) < 1e-4
        return d
    d = num(r"(?:diameter is|is) (\d+(?:\.\d+)?) mm", q)
    if "angle of twist" in q:
        L = num(r"and (\d+(?:\.\d+)?) m long", q) * 1e3
        return math.degrees(t * L / (g * polar(d)))
    return t * d / 2 / polar(d)


def check_heat(it):
    """Finite-volume conduction through the layers, convection as boundary conductances."""
    q = it["question"]
    layers = [(float(t), float(k)) for t, k in re.findall(r"(\d+(?:\.\d+)?) mm of [a-z ]+ \(k = (\d+(?:\.\d+)?) W/m·K\)", q)]
    if "thickness of" in q:
        k_ins = num(r"plus a layer of [a-z ]+ \(k = (\d+(?:\.\d+)?)", q)
        layers = layers + [(it["answer"], k_ins)]
    cells_t, cells_k = [], []
    for t, k in layers:
        cells_t += [t / 1e3 / 200] * 200
        cells_k += [k] * 200
    r_cells = np.array(cells_t) / np.array(cells_k)
    if "surface is at" in q:
        t1 = num(r"inner surface is at (-?\d+(?:\.\d+)?) °C", q)
        t2 = num(r"outer surface at (-?\d+(?:\.\d+)?) °C", q)
        r_in = r_out = 0.0
    else:
        t1, hi = nums(r"inside air is at (-?\d+(?:\.\d+)?) °C with a surface coefficient of (\d+(?:\.\d+)?)", q)
        t2, ho = nums(r"outside air is\s+at (-?\d+(?:\.\d+)?) °C with a surface coefficient of (\d+(?:\.\d+)?)", q)
        r_in, r_out = 1 / hi, 1 / ho
    # series chain of nodes solved as a tridiagonal linear system
    rs = np.concatenate([[r_in], r_cells, [r_out]])
    rs = rs[rs > 0]
    n = len(rs) - 1
    a = np.zeros((n, n))
    b = np.zeros(n)
    for i in range(n):
        a[i, i] = 1 / rs[i] + 1 / rs[i + 1]
        if i > 0:
            a[i, i - 1] = -1 / rs[i]
        else:
            b[i] += t1 / rs[i]
        if i < n - 1:
            a[i, i + 1] = -1 / rs[i + 1]
        else:
            b[i] += t2 / rs[i + 1]
    temps = np.linalg.solve(a, b)
    flux = (t1 - temps[0]) / rs[0]
    if "thickness of" in q:
        target = num(r"exactly (\d+(?:\.\d+)?) W/m\^2", q)
        assert abs(flux / target - 1) < 1e-6
        return it["answer"]
    if "interface between" in q:
        names = re.findall(r"mm of ([a-z ]+) \(k", q)
        first = re.search(r"interface between the ([a-z ]+) and the", q).group(1)
        j = names.index(first) + 1
        offset = 1 if r_in > 0 else 0
        return temps[offset + 200 * j - 1]
    if "area" in q:
        return flux * num(r"area (?:of )?(\d+(?:\.\d+)?) m\^2", q)
    return flux


CHECKERS = {
    "beam": check_beam,
    "column": check_column,
    "dc_circuit": check_dc,
    "pf_correction": check_pf,
    "manning": check_manning,
    "retaining_wall": check_wall,
    "shaft": check_shaft,
    "wall_heat": check_heat,
}


SINGLE = sorted(n for n in TASKS if not n.endswith("_packet"))


def test_every_task_has_a_checker():
    assert set(CHECKERS) == set(SINGLE)


@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("diff", BASE_DIFFICULTIES)
def test_gold_matches_independent_solve(name, diff):
    for i in range(N):
        it = make_item(name, "test", diff, i)
        want = CHECKERS[name](it)
        assert math.isfinite(it["answer"]) and it["answer"] != 0, it
        assert abs(want - it["answer"]) <= 2e-4 * abs(it["answer"]), (it["id"], it["question"], it["answer"], want)


def test_seeded_and_splits_disjoint():
    a = make_split("eval", 20)
    assert a == make_split("eval", 20)
    b = make_split("train", 200, exclude={x["question"] for x in a})
    assert not {x["question"] for x in a} & {x["question"] for x in b}
    assert len({x["question"] for x in b}) == len(b)


def test_same_items_in_a_fresh_process():
    """str hashing is salted per process, so any set iteration in a generator would show up here."""
    code = (
        "import hashlib, json; from engcalc import make_split; "
        "print(hashlib.sha256(json.dumps(make_split('eval', 5)).encode()).hexdigest())"
    )
    root = Path(__file__).resolve().parents[1]
    outs = {
        subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"}).stdout
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1
    assert outs.pop().strip() == hashlib.sha256(json.dumps(make_split("eval", 5)).encode()).hexdigest()


def test_param_space_is_wide():
    """Unexcluded, two independent splits should rarely draw the same question in any cell."""
    a = {x["question"] for x in make_split("space-a", 100)}
    b = make_split("space-b", 300)
    hits = sum(x["question"] in a for x in b)
    assert hits <= 0.005 * len(b), hits


@pytest.mark.parametrize(
    "text,val",
    [
        ("so \\boxed{12.5}", 12.5),
        ("\\boxed{1,234.5 \\text{ kN}}", 1234.5),
        ("\\boxed{-3.2}", -3.2),
        ("\\boxed{−3.2}", -3.2),
        ("\\boxed{4.1 \\times 10^{-3}}", 4.1e-3),
        ("\\boxed{2.5e3}", 2500.0),
        ("\\boxed{\\frac{1}{2}}", None),
        ("no box 12", None),
        ("\\boxed{1} then \\boxed{7}", 7.0),
    ],
)
def test_extract(text, val):
    got = extract(text)
    assert got == val if val is None else got == pytest.approx(val)


@pytest.mark.parametrize(
    "box,vals",
    [
        ("R_{R}\\approx 49.9\\ {\\rm kN}", [49.9]),
        ("\\,Q\\approx 3.5\\;{\\rm m^{3}/s}\\approx 3.53\\,", [3.53]),
        ("\\approx 3.7\\times10^{2}\\ {\\rm W}\\;\\text{about }369\\ {\\rm W}", [369.0]),
        ("P_a\\approx 6.1\\times10^{1}\\;\\approx\\;61\\!-\\!62\\ {\\rm kN/m}", [61.0, 62.0]),
        ("q\\approx 5.7\\!-\\!5.8\\times10^{1}\\ {\\rm W/m^{2}}", [57.0, 58.0]),
        ("Q_{p}\\approx0.708\\;{\\rm m^{3}/s}", [0.708]),
        ("x = -4.5", [-4.5]),
        ("Q\\approx 3.88\\times10^{5}\\;\\approx\\;388\\,150\\ {\\rm Btu/hr}", [388150.0]),
        ("q\\approx 592\\,{\\rm kBtu/hr}", [592.0]),
        ("1\\,234\\,567.5", [1234567.5]),
        ("0.5\\,\\text{m}", [0.5]),
        ("4.1 \\times 10^{-3}", [4.1e-3]),
        ("\\frac{1}{2}", None),
    ],
)
def test_parse_answer_reads_the_final_value(box, vals):
    from engcalc.check import parse_answer

    got = parse_answer(box)
    assert got == vals if vals is None else got == pytest.approx(vals)


def test_range_scores_only_when_both_ends_pass():
    it = {"answer": 186.5, "rtol": 0.01}
    assert score(it, "\\boxed{\\approx 186\\!-\\!187\\ {\\rm A}}") == 1.0
    assert score(it, "\\boxed{\\approx 180\\!-\\!190\\ {\\rm A}}") == 0.0


def test_score_tolerance():
    it = {"answer": 100.0, "rtol": 0.01}
    assert score(it, "\\boxed{100.9}") == 1.0
    assert score(it, "\\boxed{101.1}") == 0.0
    assert score(it, "\\boxed{-100}") == 0.0
