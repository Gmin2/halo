"""Civil and geotechnical packets: sheet pile shoring, compaction control, an emergency spillway, a cost estimate
and bid check, and a footing vs aggregate pier selection.

Each prompt carries its design basis (Table 0) with every rule a solver needs, so one answer follows from the prompt
alone. Items alternate between US customary and SI.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, interp_rows, num_part, packet, pick_part, table

IN3FT_CM3M = 16.387064 / 0.3048  # in^3 per ft of wall to cm^3 per m
PSF_KGM2 = 4.882428


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


def clear_of_steps(x, step, margin):
    """True when x is not within margin (absolute) of a multiple of step, so rounding up cannot flip."""
    r = x / step - math.floor(x / step)
    return margin / step < r < 1 - margin / step


def ceil_to(x, step):
    return round(math.ceil(x / step - 1e-9) * step, 6)


# --- shoring: cantilever sheet pile in sand, simplified (Teng) method

SHORING_SOURCE = (
    "Rankine Ka, Kp; cantilever sheet pile simplified method (Teng 1962, AASHTO LRFD C11.8.4.1, FHWA-NHI-07-071 "
    "8.9.2.4): active behind over H + D0, passive (Kp / FS) in front over D0, moments about the toe, D = 1.2 D0, "
    "max moment at zero shear: https://reuven.tools/tools/sheet-pile-wall, "
    "https://pilebuck.com/basic-configuration-sheet-pile-design-analysis, https://rischio.io/blog/sheet-piling; "
    "PZ / PZC / Larssen section properties: Caltrans Trenching and Shoring Manual Appendix D, "
    "https://dot.ca.gov/-/media/dot-media/programs/engineering/documents/structureconstruction/ts/ts-app-d-a11y.pdf"
)
# Caltrans T&S Manual Appendix D: section, S in^3 per ft of wall, wall weight psf
SHEETS = [
    ("Larssen II", 15.8, 25.0), ("Larssen III", 25.3, 31.8), ("Larssen IIIn", 29.8, 31.8), ("Larssen IV", 37.9, 38.3),
    ("Larssen IVs", 46.5, 36.1), ("Larssen V", 55.1, 48.7), ("Larssen Vs", 59.5, 43.4), ("Larssen VI", 78.1, 59.4),
    ("CZ 95", 15.53, 19.5), ("CZ 107", 17.48, 21.9), ("CZ 114", 31.62, 23.4), ("CZ 128", 35.34, 26.2),
    ("CZ 141", 39.06, 28.9), ("PZC 12", 22.4, 20.0), ("PZC 13", 24.2, 21.7), ("PZC 14", 26.0, 23.7),
    ("PZC 17", 31.0, 22.3), ("PZC 18", 33.5, 24.2), ("PZC 19", 36.1, 26.4), ("PZC 26", 48.4, 31.8),
    ("PZ 22", 18.4, 22.6), ("PZ 27", 31.0, 27.7), ("PZ 35", 48.9, 35.0), ("PZ 40", 61.3, 40.0),
]
SHEETS_SI = [(n, round(s * IN3FT_CM3M), round(w * PSF_KGM2, 1)) for n, s, w in SHEETS]


def rankine(phi):
    t = math.tan(math.radians(45 - phi / 2)) ** 2
    return t, 1 / t


def eff_stress(z, gamma, gamma_sub, hw):
    """Vertical effective stress at depth z below the retained surface, water table hw below it (None: dry)."""
    if hw is None or z <= hw:
        return gamma * z
    return gamma * hw + gamma_sub * (z - hw)


def active_fm(depth, ka, gamma, gamma_sub, hw, q=0.0):
    """Active force over 0..depth and its moment about depth (per unit wall), Ka (sigma_v' + q)."""
    cuts = [0.0] + ([hw] if hw is not None and 0 < hw < depth else []) + [depth]
    f = m = 0.0
    for a, b in zip(cuts, cuts[1:]):
        pa = ka * (eff_stress(a, gamma, gamma_sub, hw) + q)
        pb = ka * (eff_stress(b, gamma, gamma_sub, hw) + q)
        L = b - a
        f += (pa + pb) / 2 * L
        m += pa * L * (depth - (a + b) / 2) + (pb - pa) * L / 2 * (depth - (a + 2 * L / 3))
    return f, m


def _solve(fn, lo, hi):
    """Root of an increasing fn on [lo, hi] by bisection."""
    while fn(hi) < 0:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if fn(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sheet_pile(H, ka, kp_d, gamma, gamma_sub, hw, q=0.0):
    """Simplified cantilever analysis; the soil in front is buoyant when there is a water table (it stands above the
    dredge line). Returns D0 (moment balance about the toe), x (zero shear below the dredge line), Mmax."""
    g_front = gamma if hw is None else gamma_sub

    def toe(d):
        return kp_d * g_front * d**3 / 6 - active_fm(H + d, ka, gamma, gamma_sub, hw, q)[1]

    def shear(x):
        return kp_d * g_front * x * x / 2 - active_fm(H + x, ka, gamma, gamma_sub, hw, q)[0]

    d0 = _solve(toe, 1e-6, H)
    x = _solve(shear, 1e-6, H)
    mmax = active_fm(H + x, ka, gamma, gamma_sub, hw, q)[1] - kp_d * g_front * x**3 / 6
    return d0, x, mmax


@task("shoring_packet", "civil", SHORING_SOURCE, DIFFICULTIES)
def shoring_packet(rng, diff):
    return _retry(_shoring, rng, diff)


def _shoring(rng, diff):
    si = rng.random() < 0.5
    wet = diff != "easy"
    if si:
        H = pick(rng, 3, 6, 0.1)
        gamma, gsat, gw = pick(rng, 16.5, 19, 0.1), pick(rng, 19, 21, 0.1), 9.81
        q = pick(rng, 5, 20, 1) if diff == "expert" else 0.0
        fy = 345
        sheets = SHEETS_SI
        u = {"len": "m", "g": "kN/m^3", "q": "kPa", "m": "kN·m/m", "s": "cm^3/m", "w": "kg/m^2", "f": "MPa"}
        len_step = 0.5
    else:
        H = pick(rng, 10, 20, 0.5)
        gamma, gsat, gw = pick(rng, 105, 120, 1), pick(rng, 120, 135, 1), 62.4
        q = pick(rng, 100, 400, 10) if diff == "expert" else 0.0
        fy = 50
        sheets = SHEETS
        u = {"len": "ft", "g": "pcf", "q": "psf", "m": "kip-ft/ft", "s": "in^3/ft", "w": "psf", "f": "ksi"}
        len_step = 1.0
    if gsat - gamma < 1.5 if si else gsat - gamma < 10:
        return None
    gsub = gsat - gw
    phi = rng.choice([28, 29, 30, 31, 32, 33, 34, 35, 36])
    fs = 1.5 if diff in ("easy", "medium") else rng.choice([1.25, 1.5, 1.75, 2.0])
    hw = pick(rng, 0.2 * H, 0.8 * H, 0.1 if si else 0.5) if wet else None
    ka, kp = rankine(phi)
    kp_d = kp / fs
    d0, x, mmax = sheet_pile(H, ka, kp_d, gamma, gsub if wet else gamma, hw, q)
    D = 1.2 * d0
    # FHWA puts cantilever penetration at about 1.0 to 1.5 H (unfactored); a factored D can run a little past that
    m_out = mmax if si else mmax / 1000
    # past about 400 kN-m/m (90 kip-ft/ft) a designer would anchor the wall rather than cantilever it
    if not 0.8 <= D / H <= 2.2 or m_out > (400 if si else 90):
        return None
    ratio = rng.choice([0.5, 0.6, 0.65])
    fb = ratio * fy
    s_req = m_out * 1000 / fb if si else m_out * 12 / fb
    corr = pick(rng, 0.05, 0.2, 0.01) if diff == "expert" else 0.0
    s_new = s_req / (1 - corr)
    work = {"ka": ka, "kp": kp, "d0": d0, "x": x, "mmax": m_out, "s_req": s_req}

    rules = [
        ["earth pressure", "Rankine, smooth vertical wall, level ground: Ka = tan^2(45 - phi/2), Kp = tan^2(45 + "
                           f"phi/2); design passive coefficient Kp / FS with FS = {fmt(fs)}; c = 0"],
        ["embedment", "simplified (Teng) method: active pressure Ka (sigma_v' + q) acts behind the wall from the top "
                      "of the wall down to the toe (H + D0); passive pressure (Kp / FS) sigma_v' acts in front from the "
                      "dredge line down to the toe (D0); D0 is the depth below the dredge line at which their moments "
                      "about the toe balance; design embedment D = 1.2 D0"],
        ["moment", "Mmax at the depth below the dredge line where the active force behind equals the passive force "
                   "in front (zero shear), from the same two pressure diagrams"],
    ]
    if wet:
        rules.insert(1, ["water", "waterfront bulkhead: the water in front stands at the same level as the water "
                                  "table behind, so water pressures balance and are left out; sigma_v' uses gamma "
                                  "above the water table and gamma_sat - gamma_w below it, on both sides, gamma_w = "
                                  f"{fmt(gw)} {u['g']}"])
    else:
        rules.insert(1, ["water", "water table below the toe; dry unit weight throughout, on both sides"])
    if diff != "easy":
        rules.append(["section", f"S_req = Mmax / fb, fb = {fmt(ratio)} Fy, Fy = {fmt(fy)} {u['f']}, per "
                                 f"{'m' if si else 'ft'} of wall"])
    tables = []
    deliverables = [f"the design embedment D below the dredge line, in {u['len']}",
                    f"the maximum bending moment Mmax, in {u['m']}"]
    parts = [num_part("D", D, u["len"]), num_part("Mmax", m_out, u["m"])]
    if diff != "easy":
        deliverables.append(f"the required section modulus S_req, in {u['s']}")
        parts.append(num_part("S_req", s_req, u["s"]))

    if diff in ("hard", "expert"):
        shown = sorted(rng.sample(sheets, 8), key=lambda r: r[1])
        if len({r[2] for r in shown}) < 8:
            return None
        need = s_new
        caps = [r[1] * (1 - corr) for r in shown]
        if not clear_of(s_req, caps, 0.02):
            return None
        ok = [r for r, c in zip(shown, caps) if c >= s_req]
        if not ok:
            return None
        best = min(ok, key=lambda r: r[2])
        # a pick that is always the lightest row in the table teaches nothing
        if best[2] == min(r[2] for r in shown) and rng.random() < 0.7:
            return None
        pick_rule = "the lightest section (wall weight) in Table 2 with S >= S_req"
        if corr:
            pick_rule = (f"the lightest section (wall weight) in Table 2 whose S after corrosion, (1 - {fmt(corr)}) S, "
                         ">= S_req; S_new = S_req / (1 - " + fmt(corr) + ") is the section modulus to order")
        rules.append(["sheet pick", pick_rule + "; sections in Table 2 are per unit length of wall"])
        tables.append(table("Table 2: sheet pile sections", ["section", f"S {u['s']}", f"wall weight {u['w']}"],
                            [[r[0], fmt(r[1]), fmt(r[2])] for r in shown]))
        work.update({"pick": best[0], "need": need, "margin": min(abs(s_req / c - 1) for c in caps)})
        if diff == "expert":
            total = H + D
            if not clear_of_steps(total, len_step, 0.012 * D):
                return None
            order = ceil_to(total, len_step)
            rules.append(["pile length", f"order length = H + D rounded up to the next {fmt(len_step)} {u['len']}"])
            deliverables.insert(1, f"the sheet length to order, in {u['len']}")
            parts.insert(1, num_part("length", order, u["len"], 0.001))
            deliverables[-1] = f"S_new, the section modulus to order before corrosion, in {u['s']}"
            parts[-1] = num_part("S_new", s_new, u["s"])
        deliverables.append("the sheet pile section to use (give its designation)")
        parts.append(pick_part("section", best[0]))

    if si:
        h_text = f"{fmt(H)} m"
        hw_text = f"{fmt(hw)} m" if wet else None
        if diff == "expert":
            hw_text = f"{fmt(round(hw * 1000))} mm"
    else:
        h_text = f"{fmt(H)} ft"
        if diff == "expert":
            h_text = f"{int(H)} ft {fmt(round((H - int(H)) * 12))} in"
        hw_text = f"{fmt(hw)} ft" if wet else None
    memo = (f"Cantilever steel sheet pile wall retaining {h_text} of sand: H is from the top of the wall (the "
            "retained ground surface) down to the dredge line, all per unit length of wall.")
    if wet:
        memo += f" The water table behind the wall is {hw_text} below the top of the wall."
    soil = [["Sand, retained and below the dredge line", fmt(phi), fmt(gamma), fmt(gsat) if wet else "-", "this wall"]]
    if diff in ("hard", "expert"):
        soil.append(["Sand, boring B-7", fmt(phi + rng.choice([-3, -2, 2, 3])), fmt(gamma + (1 if si else 5)),
                     fmt(gsat + (1 if si else 5)) if wet else "-", "other wall line, not this wall"])
    tables.insert(0, table("Table 1: soil", ["layer", "phi deg", f"gamma {u['g']}", f"gamma_sat {u['g']}", "use"], soil))
    if q:
        memo += (f" A uniform surcharge q = {fmt(q)} {u['q']} acts on the retained surface; Ka q adds to the active "
                 "pressure everywhere from the top of the wall down to the toe.")
    if diff == "expert":
        memo += f" Permanent wall: allow a {fmt(corr * 100)}% loss of section modulus for corrosion over its life."
    tables.insert(0, basis(rules))
    return {"question": packet("sheet pile wall SP-1", memo, tables, deliverables), "parts": parts, "work": work}


# --- compaction control: Proctor curve, field density tests, lot acceptance

COMPACTION_SOURCE = (
    "ASTM D698 / D1557 compaction curve, peak read from a parabola through the densest trial and its two neighbours "
    "(https://rischio.io/academy/soil-laboratory/proctor-compaction), ASTM D1556 sand cone "
    "(https://certifiedmtp.com/resources/sand-cone-test-6step-procedure-formula-apparatus-certified-mtp), relative "
    "compaction FHWA-NHI-06-088 Eq. 5-19, ASTM D4718 oversize correction "
    "(https://geosystemsoftware.com/products/pr4/downloads/pr4calculations.pdf)"
)
MOLD_CM3 = 943.7
LB_G = 453.59237


def parabola_peak(pts):
    """Vertex of the parabola through the densest trial and its two neighbours; pts are (w %, dry density)."""
    i = max(range(len(pts)), key=lambda k: pts[k][1])
    if i in (0, len(pts) - 1):
        raise ValueError("peak at the edge of the trials")
    (w1, d1), (w2, d2), (w3, d3) = pts[i - 1:i + 2]
    s12 = (d2 - d1) / (w2 - w1)
    s23 = (d3 - d2) / (w3 - w2)
    a = (s23 - s12) / (w3 - w1)
    wopt = (w1 + w2) / 2 - s12 / (2 * a)
    return d1 + s12 * (wopt - w1) + a * (wopt - w1) * (wopt - w2), wopt


def sand_cone(sand_used, cone, sand_density, wet_soil, w):
    """Hole volume, wet and dry density; masses and sand density in one unit set (g and g/cm^3, or lb and pcf)."""
    vol = (sand_used - cone) / sand_density
    wet = wet_soil / vol
    return vol, wet, wet / (1 + w / 100)


def oversize_max(rho_f, pc, gm, rho_w):
    """ASTM D4718: maximum dry density of the total material from the maximum of the finer fraction."""
    k = gm * rho_w
    return 100 * rho_f * k / (rho_f * pc + k * (100 - pc))


def oversize_w(wf, wc, pc):
    return (wf * (100 - pc) + wc * pc) / 100


@task("compaction_packet", "civil", COMPACTION_SOURCE, DIFFICULTIES)
def compaction_packet(rng, diff):
    return _retry(_compaction, rng, diff)


def _lab_trials(rng, si):
    rho_max = pick(rng, 1700, 2050, 1) if si else pick(rng, 105, 128, 0.1)
    wopt = pick(rng, 8, 18, 0.1)
    curv = pick(rng, 4, 11, 0.5) if si else pick(rng, 0.25, 0.7, 0.05)
    step = pick(rng, 1.6, 2.4, 0.1)
    start = wopt - rng.choice([2.2, 2.6, 3.0, 3.4]) * step / 2 - step / 2
    pts = []
    for k in range(5):
        w = round(start + k * step + rng.uniform(-0.3, 0.3), 1)
        skew = 1.3 if w > wopt else 1.0  # the wet side falls faster, as along the zero air voids line
        d = rho_max - curv * skew * (w - wopt) ** 2 + rng.uniform(-0.4, 0.4) * curv
        pts.append((w, round(d) if si else round(d, 1)))
    return pts


def _compaction(rng, diff):
    si = rng.random() < 0.5
    u = {"d": "kg/m^3", "m": "g"} if si else {"d": "pcf", "m": "lb"}
    rho_w = 1000.0 if si else 62.4
    gs = pick(rng, 2.62, 2.75, 0.01)
    spec = rng.choice([90, 92, 95, 95, 95, 98])
    lo, hi = rng.choice([(-2, 2), (-1, 3), (-2, 1), (-3, 3), (0, 4)])
    proctor = rng.choice(["standard (ASTM D698)", "modified (ASTM D1557)"])
    work = {}

    if diff == "easy":
        rho_max = pick(rng, 1700, 2050, 1) if si else pick(rng, 105, 128, 0.1)
        wopt = pick(rng, 8, 18, 0.1)
    else:
        pts = _lab_trials(rng, si)
        try:
            rho_max, wopt = parabola_peak(pts)
        except ValueError:
            return None
        ws = [p[0] for p in pts]
        if sorted(ws) != ws or len(set(ws)) < 5 or min(b - a for a, b in zip(ws, ws[1:])) < 1.0:
            return None
        # every trial stays under the zero air voids line, with room (S below about 95%)
        if any(d >= 0.95 * gs * rho_w / (1 + w / 100 * gs) for w, d in pts):
            return None
        i = max(range(5), key=lambda k: pts[k][1])
        if not pts[i - 1][0] < wopt < pts[i + 1][0]:
            return None
        work["pts"] = pts
    rc_min = spec - 3

    good = []

    def field_moist():
        # most tests on a working job pass; about one in five is drawn anywhere near the limits
        good.append(rng.random() < 0.75)
        if good[-1]:
            return round(wopt + rng.uniform(lo + 0.4, hi - 0.4), 1)
        return round(wopt + rng.uniform(lo - 1.5, hi + 1.5), 1)

    def field_dry():
        if good[-1]:
            return rho_max * rng.uniform(spec + 1.5, min(spec + 5, 102)) / 100
        return rho_max * rng.uniform(spec - 4, min(spec + 5, 102)) / 100

    tests = []  # (label, kind, text cells, dry density, w, oversize %)

    def nuclear(label, oversize=0.0):
        w = field_moist()
        dry = field_dry()
        wet = round(dry * (1 + w / 100)) if si else round(dry * (1 + w / 100), 1)
        txt = f"wet density {fmt(wet)} {u['d']}, moisture {fmt(w)}%"
        tests.append((label, "nuclear", wet / (1 + w / 100), w, oversize, txt))

    def cone(label, oversize=0.0):
        w = field_moist()
        dry = field_dry()
        if si:
            vol = pick(rng, 1800, 3200, 1)  # cm^3
            sd = pick(rng, 1.38, 1.55, 0.01)
            cone_m = pick(rng, 1450, 1700, 1)
            wet_soil = round(dry / 1000 * (1 + w / 100) * vol)
            sand_used = round(vol * sd + cone_m)
            v, wet, d = sand_cone(sand_used, cone_m, sd, wet_soil, w)
            d *= 1000
            txt = (f"sand used {fmt(sand_used)} g (cone and plate take {fmt(cone_m)} g), sand density {fmt(sd)} "
                   f"g/cm^3, wet soil from the hole {fmt(wet_soil)} g")
        else:
            vol = pick(rng, 0.065, 0.11, 0.001)  # ft^3
            sd = pick(rng, 86, 97, 0.1)
            cone_m = pick(rng, 3.2, 3.8, 0.01)
            wet_soil = round(dry * (1 + w / 100) * vol, 2)
            sand_used = round(vol * sd + cone_m, 2)
            v, wet, d = sand_cone(sand_used, cone_m, sd, wet_soil, w)
            txt = (f"sand used {fmt(sand_used)} lb (cone and plate take {fmt(cone_m)} lb), sand density {fmt(sd)} pcf, "
                   f"wet soil from the hole {fmt(wet_soil)} lb")
        if diff == "expert":
            # moisture of the sand cone sample from the oven, in grams either way
            wet_g = pick(rng, 400, 900, 0.1)
            dry_g = round(wet_g / (1 + w / 100), 1)
            w = (wet_g - dry_g) / dry_g * 100
            v, wet, d = sand_cone(sand_used, cone_m, sd, wet_soil, w)
            if si:
                d *= 1000
            txt += f", moisture sample {fmt(wet_g)} g wet and {fmt(dry_g)} g oven dry"
        else:
            txt += f", moisture {fmt(w)}%"
        tests.append((label, "sand cone", d, w, oversize, txt))

    deliverables, parts = [], []
    tables = []
    rules = [["dry density", "rho_d = wet density / (1 + w/100)"],
             ["relative compaction", f"RC = 100 rho_d,field / rho_d,max, {proctor} maximum"]]
    accept_rule = (f"a test passes when RC >= {spec}% and the field moisture is within {lo:+d} to {hi:+d} points of "
                   "the optimum")

    if diff == "easy":
        nuclear("N-1")
        label, kind, d, w, _, txt = tests[0]
        rc = 100 * d / rho_max
        if not clear_of(rc, [spec], 0.012):
            return None
        memo = (f"Fill compaction check. Lab {proctor}: maximum dry density {fmt(rho_max)} {u['d']} at optimum "
                f"moisture {fmt(wopt)}%. Nuclear gauge test N-1 reads {txt}. Specification: {spec}% relative "
                "compaction.")
        deliverables = [f"the field dry density of N-1, in {u['d']}", "its relative compaction, in %"]
        parts = [num_part("rho_d", d, u["d"]), num_part("RC", rc, "%")]
        return {"question": packet("fill compaction, lot 4", memo, [basis(rules)], deliverables), "parts": parts,
                "work": {"rc": rc}}

    rules.insert(0, ["lab curve", "maximum dry density and optimum moisture at the vertex of the parabola through "
                                  "the densest trial and its two neighbours (dry density against w %)"])
    if diff == "medium":
        lab_rows = [[k + 1, fmt(w), fmt(dd)] for k, (w, dd) in enumerate(pts)]
        tables.append(table(f"Table 1: {proctor.split(' ')[0]} Proctor trials", ["trial", "w %", f"dry density {u['d']}"],
                            lab_rows))
        cone("SC-1")
        label, kind, d, w, _, txt = tests[0]
        rc = 100 * d / rho_max
        if not clear_of(rc, [spec], 0.012):
            return None
        memo = f"Fill compaction check, lot 4. Sand cone test SC-1: {txt}."
        rules.insert(2, ["sand cone", "hole volume = (sand used - cone and plate sand) / sand density; wet density = "
                                      "wet soil / hole volume"])
        deliverables = [f"the maximum dry density, in {u['d']}", "the optimum moisture, in %",
                        "the relative compaction of SC-1, in %"]
        parts = [num_part("rho_max", rho_max, u["d"]), num_part("w_opt", wopt, "%"), num_part("RC", rc, "%")]
        tables.insert(0, basis(rules))
        return {"question": packet("fill compaction, lot 4", memo, tables, deliverables), "parts": parts,
                "work": {"rc": rc}}

    # hard and expert: a lot of tests
    if diff == "hard":
        lab_rows = []
        for k, (w, dd) in enumerate(pts):
            wet = round(dd * (1 + w / 100)) if si else round(dd * (1 + w / 100), 1)
            lab_rows.append([k + 1, fmt(w), fmt(wet)])
        # the table gives wet density, so the curve is fitted to wet / (1 + w)
        pts = [(w, float(r[2]) / (1 + w / 100)) for (w, _), r in zip(pts, lab_rows)]
        tables.append(table(f"Table 1: {proctor.split(' ')[0]} Proctor trials", ["trial", "w %", f"wet density {u['d']}"],
                            lab_rows))
    else:
        mold = rng.choice([4215, 4190, 4236, 4270, 4302])
        lab_rows = []
        new_pts = []
        for k, (w, dd) in enumerate(pts):
            if si:
                soil = round(dd * (1 + w / 100) * MOLD_CM3 / 1000)
                wet = soil / MOLD_CM3 * 1000
            else:
                soil = round(dd * (1 + w / 100) / 30 * LB_G)
                wet = soil / LB_G * 30
            lab_rows.append([k + 1, fmt(w), fmt(mold + soil)])
            new_pts.append((w, wet / (1 + w / 100)))
        pts = new_pts
        vol_text = f"{fmt(MOLD_CM3)} cm^3" if si else "1/30 ft^3"
        tables.append(table(f"Table 1: {proctor.split(' ')[0]} Proctor trials, mold {mold} g, volume {vol_text}",
                            ["trial", "w %", "mold + wet soil g"], lab_rows))
    try:
        rho_max, wopt = parabola_peak(pts)
    except ValueError:
        return None
    i = max(range(5), key=lambda k: pts[k][1])
    if not pts[i - 1][0] < wopt < pts[i + 1][0]:
        return None

    n_nuc = 4 if diff == "hard" else 5
    cone("SC-1", pick(rng, 8, 25, 0.5) if diff == "expert" else 0.0)
    for k in range(n_nuc):
        nuclear(f"N-{k + 1}", pick(rng, 0, 4.5, 0.5) if diff == "expert" else 0.0)
    gm = pick(rng, 2.55, 2.75, 0.01)
    wc = pick(rng, 0.5, 2.5, 0.1)
    results = []
    for label, kind, d, w, pc, txt in tests:
        if pc >= 5:
            rmax = oversize_max(rho_max, pc, gm, rho_w)
            wo = oversize_w(wopt, wc, pc)
        else:
            rmax, wo = rho_max, wopt
        rc = 100 * d / rmax
        dw = w - wo
        if not clear_of(rc, [spec], 0.012) or not clear_of(rc, [rc_min], 0.012):
            return None
        if min(abs(dw - lo), abs(dw - hi)) < 0.3:
            return None
        ok = rc >= spec and lo <= dw <= hi
        results.append((label, ok, rc, d, rmax, wo))
    passing = sum(r[1] for r in results)
    if passing == 0 or len({t[5] for t in tests}) < len(tests):
        return None
    sc = results[0]
    rules.insert(3, ["sand cone", "hole volume = (sand used - cone and plate sand) / sand density; wet density = wet "
                                  "soil / hole volume" + ("; w = (wet - dry) / dry × 100 from the oven sample"
                                                         if diff == "expert" else "")])
    rules.append(["test acceptance", accept_rule])
    rows = [[lab, kind, txt] + ([fmt(pc)] if diff == "expert" else []) for lab, kind, d, w, pc, txt in tests]
    if diff == "expert":
        if si:
            rules.insert(1, ["lab densities", f"wet density = (mold + soil - mold) / {fmt(MOLD_CM3)} cm^3, in g/cm^3 "
                                              "× 1000 for kg/m^3"])
        else:
            rules.insert(1, ["lab densities", f"wet density in pcf = (mold + soil - mold) / {fmt(LB_G)} g/lb × 30 "
                                              "(mold volume 1/30 ft^3)"])
        rules.append(["oversize", f"ASTM D4718, only for a test whose material has 5% or more (dry mass) retained on "
                                  "the 3/4 in (19 mm) sieve: rho_max,T = 100 rho_max k / (rho_max Pc + k (100 - Pc)), "
                                  f"k = Gm rho_w, Gm = {fmt(gm)}, rho_w = {fmt(rho_w)} {u['d']}; w_opt,T = (w_opt (100 - "
                                  f"Pc) + {fmt(wc)} Pc) / 100; use rho_max,T and w_opt,T for that test, the lab values "
                                  "for the others"])
        rules.append(["lot", f"accept the lot when at most one test fails and no test has RC below {rc_min}%"])
        accept = (len(results) - passing) <= 1 and all(r[2] >= rc_min for r in results)
        # keep accept and reject about even
        if not accept and rng.random() < 0.55:
            return None
        decision = "ACCEPT" if accept else "REJECT"
    else:
        decision = None
    tables.append(table("Table 2: field density tests, lot 4", ["test", "method", "data"] +
                        (["oversize Pc %"] if diff == "expert" else []), rows))
    t_w = round(wopt + rng.uniform(-1, 1), 1)
    t_wet = rho_max * rng.uniform(0.9, 1.0) * (1 + t_w / 100)
    other = [["T-31", "nuclear", f"wet density {fmt(round(t_wet) if si else round(t_wet, 1))} {u['d']}, moisture "
                                 f"{fmt(t_w)}% (lot 3 retest, not lot 4)"]]
    if diff == "expert":
        other[0].append("0")
    tables.append(table("Table 3: tests outside this lot",
                        ["test", "method", "note"] + (["oversize Pc %"] if diff == "expert" else []), other))

    memo = (f"Fill compaction check for lot 4 of the embankment. Lab tests in Table 1, field tests in Table 2. "
            f"Specification: {spec}% relative compaction, moisture {lo:+d} to {hi:+d} points of optimum.")
    if diff == "hard":
        deliverables = [f"the maximum dry density, in {u['d']}", f"the dry density of SC-1, in {u['d']}",
                        "the relative compaction of SC-1, in %", "the number of tests in lot 4 that pass"]
        parts = [num_part("rho_max", rho_max, u["d"]), num_part("rho_d SC-1", sc[3], u["d"]),
                 num_part("RC SC-1", sc[2], "%"), num_part("passing", float(passing), "tests", 0.001)]
    else:
        deliverables = [f"the lab maximum dry density (from Table 1), in {u['d']}", "the lab optimum moisture, in %",
                        f"the maximum dry density used for SC-1, in {u['d']}", "the relative compaction of SC-1, in %",
                        "the number of tests in lot 4 that pass", "the lot decision (ACCEPT or REJECT)"]
        parts = [num_part("rho_max", rho_max, u["d"]), num_part("w_opt", wopt, "%"),
                 num_part("rho_max SC-1", sc[4], u["d"]), num_part("RC SC-1", sc[2], "%"),
                 num_part("passing", float(passing), "tests", 0.001), pick_part("lot", decision)]
    work.update({"rho_max": rho_max, "wopt": wopt, "results": results})
    tables.insert(0, basis(rules))
    return {"question": packet("fill compaction, lot 4", memo, tables, deliverables), "parts": parts, "work": work}


# --- emergency spillway: rational inflow, broad-crested weir, freeboard, exit riprap

SPILLWAY_SOURCE = (
    "Rational method Q = C i A (cfs, in/h, ac) or C i A / 360 (m^3/s, mm/h, ha), Kirpich tc = 0.0078 L^0.77 S^-0.385 "
    "(https://reuven.tools/tools/rational-runoff); broad-crested weir Q = C L H^1.5 "
    "(https://deltahydro.tech/tools/weir-flow-calculator); wide channel Manning normal depth; Isbash stone size "
    "D50 = V^2 / (2 g C^2 (Gs - 1)), C = 0.86 high turbulence "
    "(https://www.engr.colostate.edu/CIVE510/Lectures/RIP-RAP%20Summary.pdf); FHWA HEC-23 Table 4.1 riprap classes "
    "(https://drainagecalculators.com/calculators/tier-2/riprap-sizing)"
)
RIPRAP = [("I", 6), ("II", 9), ("III", 12), ("IV", 15), ("V", 18), ("VI", 21), ("VII", 24), ("VIII", 30), ("IX", 36),
          ("X", 42)]
LAND = [("Pasture", 0.30), ("Row crops", 0.40), ("Woodland", 0.20), ("Farmstead roofs and yards", 0.60),
        ("Gravel county road", 0.55), ("Meadow", 0.25), ("Orchard", 0.30), ("Bare graded ground", 0.50)]
DURS = [10, 15, 30, 60, 90, 120]
RPS = [10, 25, 50, 100]


def rational(c, i, area, si):
    return c * i * area / (360 if si else 1)


def kirpich(length, slope, si):
    return (0.0195 if si else 0.0078) * length**0.77 * slope**-0.385


def weir_length(q, cw, h):
    return q / (cw * h**1.5)


def weir_head(q, cw, length):
    return (q / (cw * length)) ** (2 / 3)


def wide_channel_velocity(q, width, n, s, si):
    """Normal flow in a wide rectangular channel (R taken as y): y = (q n / (k sqrt S))^(3/5), V = q / y."""
    unit_q = q / width
    y = (unit_q * n / ((1.0 if si else 1.486) * math.sqrt(s))) ** 0.6
    return unit_q / y, y


def isbash_d50(v, gs, c=0.86, g=32.2):
    return v * v / (2 * g * c * c * (gs - 1))


@task("spillway_packet", "civil", SPILLWAY_SOURCE, DIFFICULTIES)
def spillway_packet(rng, diff):
    return _retry(_spillway, rng, diff)


def _spillway(rng, diff):
    si = rng.random() < 0.5
    u = ({"a": "ha", "i": "mm/h", "q": "m^3/s", "len": "m", "v": "m/s", "d": "mm", "el": "m"} if si else
         {"a": "ac", "i": "in/h", "q": "cfs", "len": "ft", "v": "ft/s", "d": "in", "el": "ft"})
    rp = 100
    tables, rules = [], []
    # watershed
    if diff in ("easy", "medium"):
        c = pick(rng, 0.25, 0.55, 0.01)
        area = pick(rng, 8, 80, 0.5) if si else pick(rng, 20, 200, 1)
        i = pick(rng, 60, 150, 1) if si else pick(rng, 2.5, 6, 0.1)
        q_in = rational(c, i, area, si)
        shed = (f"The watershed is {fmt(area)} {u['a']} with runoff coefficient C = {fmt(c)}; the {rp}-year storm "
                f"intensity at its time of concentration is {fmt(i)} {u['i']}.")
        work = {"c": c, "i": i}
    else:
        rows, ca, a_tot = [], 0.0, 0.0
        for name, cc in rng.sample(LAND, 3):
            a = pick(rng, 2, 30, 0.5) if si else pick(rng, 5, 75, 1)
            ca += cc * a
            a_tot += a
            text = f"{fmt(a)} {u['a']}"
            if diff == "expert" and not rows:
                text = f"{fmt(round(a * 10000))} m^2" if si else f"{fmt(round(a * 43560))} ft^2"
            rows.append([name, text, fmt(cc), "to the reservoir"])
        name, cc = rng.choice([x for x in LAND if x[0] not in {r[0] for r in rows}])
        rows.append([name, f"{fmt(pick(rng, 3, 20, 0.5) if si else pick(rng, 8, 50, 1))} {u['a']}", fmt(cc),
                     "to the next valley, not this reservoir"])
        rng.shuffle(rows)
        c = ca / a_tot
        area = a_tot
        tables.append(table("Table 1: watershed", ["cover", "area", "C", "drains"], rows))
        base = pick(rng, 2400, 4200, 10) if si else pick(rng, 95, 165, 1)
        b = pick(rng, 8, 15, 0.5)
        ex = pick(rng, 0.78, 0.9, 0.01)
        idf = [[d] + [round(base * (0.62 + 0.12 * k) / (d + b) ** ex, 1 if si else 2) for k in range(4)] for d in DURS]
        tables.append(table(f"Table 2: rainfall intensity ({u['i']})", ["duration min"] + [f"{r}-year" for r in RPS],
                            [[x[0]] + [fmt(v) for v in x[1:]] for x in idf]))
        if diff == "expert":
            flow_len = pick(rng, 600, 2500, 10) if si else pick(rng, 2000, 8000, 50)
            drop = pick(rng, 6, 60, 0.5) if si else pick(rng, 20, 200, 1)
            slope = drop / flow_len
            if not 0.004 <= slope <= 0.05:
                return None
            tc = kirpich(flow_len, slope, si)
            shed = (f"Longest flow path {fmt(flow_len)} {u['len']} with a fall of {fmt(drop)} {u['len']} along it.")
            rules.append(["time of concentration", f"Kirpich: tc = {'0.0195' if si else '0.0078'} L^0.77 S^-0.385 "
                                                   f"min, L in {u['len']}, S = fall / L"])
        else:
            tc = pick(rng, 12, 110, 1)
            shed = f"Time of concentration {fmt(tc)} min."
        if not DURS[0] < tc < DURS[-1]:
            return None
        i = interp_rows([(x[0], x[RPS.index(rp) + 1]) for x in idf], tc)[0]
        q_in = rational(c, i, area, si)
        rules.append(["intensity", f"Table 2, {rp}-year column, linear between the durations either side of tc"])
        work = {"c": c, "i": i, "tc": tc}
    if not (1.5 <= q_in <= 25 if si else 50 <= q_in <= 900):
        return None
    rules.insert(0, ["inflow", ("rational method Q = C i A / 360 (m^3/s, mm/h, ha)" if si else
                                "rational method Q = C i A (cfs, in/h, ac, factor 1.008 taken as 1)") +
                     ("; C area-weighted over the covers that drain to the reservoir" if diff in ("hard", "expert") else "")
                     + "; peak outflow taken equal to peak inflow (no routing credit)"])

    cw = rng.choice([1.44, 1.49, 1.55, 1.6, 1.66, 1.7] if si else [2.6, 2.7, 2.8, 2.9, 3.0, 3.09])
    qp = 0.0
    if diff in ("hard", "expert"):
        qp = round(q_in * rng.uniform(0.1, 0.3), 2 if si else 0)
        rules.append(["principal spillway", f"the riser and pipe pass {fmt(qp)} {u['q']} at the design stage; the "
                                            "emergency spillway carries the rest"])
    q_es = q_in - qp
    rules.append(["weir", f"broad-crested emergency spillway, Q = C L H^1.5, C = {fmt(cw)} "
                          f"({'m^0.5/s, L and H in m' if si else 'ft^0.5/s, L and H in ft'}), H measured above the crest"])
    step = 0.5 if si else 5
    work.update({"q_in": q_in, "q_es": q_es})

    if diff == "easy":
        h = pick(rng, 0.4, 1.2, 0.05) if si else pick(rng, 1.5, 4, 0.1)
        L = weir_length(q_es, cw, h)
        if not (3 <= L <= 60 if si else 10 <= L <= 200):
            return None
        memo = shed + f" Size the emergency spillway crest for a design head of {fmt(h)} {u['len']}."
        deliverables = [f"the peak inflow, in {u['q']}", f"the required crest length L, in {u['len']}"]
        parts = [num_part("Q", q_in, u["q"]), num_part("L", L, u["len"])]
        return {"question": packet("emergency spillway, Pond 3 dam", memo, [basis(rules)], deliverables),
                "parts": parts, "work": work}

    crest = pick(rng, 180, 400, 0.05) if si else pick(rng, 600, 1300, 0.1)
    fb = pick(rng, 0.3, 0.9, 0.05) if si else pick(rng, 1, 3, 0.5)
    hmax = pick(rng, 0.4, 1.2, 0.05) if si else pick(rng, 1.5, 4, 0.1)
    top = round(crest + hmax + fb, 2)
    L_req = weir_length(q_es, cw, hmax)
    if not (3 <= L_req <= 60 if si else 10 <= L_req <= 200):
        return None
    if not clear_of_steps(L_req, step, 0.012 * L_req):
        return None
    L = ceil_to(L_req, step)
    h = weir_head(q_es, cw, L)
    fb_prov = top - crest - h
    rules.append(["crest length", f"the largest head allowed is top of dam - required freeboard - crest; L is the "
                                  f"length that passes the flow at that head, built rounded up to the next "
                                  f"{fmt(step)} {u['len']}"])
    memo = (shed + f" Emergency spillway crest at elevation {fmt(crest)} {u['el']}, top of dam at {fmt(top)} "
            f"{u['el']}; required freeboard from the design water surface to the top of dam {fmt(fb)} {u['len']}.")
    work.update({"L_req": L_req, "h": h})

    if diff == "medium":
        deliverables = [f"the peak inflow, in {u['q']}", f"the crest length to build, in {u['len']}",
                        f"the design head on the built crest, in {u['len']}"]
        parts = [num_part("Q", q_in, u["q"]), num_part("L", L, u["len"], 0.001), num_part("H", h, u["len"])]
        return {"question": packet("emergency spillway, Pond 3 dam", memo, [basis(rules)], deliverables),
                "parts": parts, "work": work}

    n = rng.choice([0.03, 0.035, 0.04])
    s = rng.choice([0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05])
    gs = pick(rng, 2.5, 2.75, 0.05)
    v, y = wide_channel_velocity(q_es, L, n, s, si)
    d50 = isbash_d50(v, gs, 0.86, 9.81 if si else 32.2) * (1000 if si else 12)
    if not (1.2 <= v <= 5 if si else 4 <= v <= 16):
        return None
    rules.append(["exit channel", f"rectangular, as wide as the built crest, Manning n = {fmt(n)}, slope {fmt(s)}; wide "
                                  f"channel normal depth y = (q n / ({'1' if si else '1.486'} S^0.5))^(3/5) with q = Q / "
                                  "width (emergency spillway flow), V = q / y"])
    rules.append(["riprap", f"Isbash, high turbulence: D50 = V^2 / (2 g 0.86^2 (Gs - 1)), Gs = {fmt(gs)}, g = "
                            f"{'9.81 m/s^2' if si else '32.2 ft/s^2'}"])
    tables.append(table("Table 3: Pond 4 dam (same owner, not this dam)", ["item", "value"],
                        [["Crest length", f"{fmt(round(L * 1.3 / step) * step)} {u['len']}"],
                         ["Exit slope", fmt(rng.choice([0.02, 0.03, 0.06]))]]))
    work.update({"v": v, "y": y, "d50": d50})
    if diff == "hard":
        deliverables = [f"the peak inflow, in {u['q']}", f"the crest length to build, in {u['len']}",
                        f"the exit channel velocity, in {u['v']}", f"the required riprap D50, in {u['d']}"]
        parts = [num_part("Q", q_in, u["q"]), num_part("L", L, u["len"], 0.001), num_part("V", v, u["v"]),
                 num_part("D50", d50, u["d"])]
        tables.insert(0, basis(rules))
        return {"question": packet("emergency spillway, Pond 3 dam", memo, tables, deliverables), "parts": parts,
                "work": work}

    sizes = [(name, round(x * 25.4) if si else x) for name, x in RIPRAP]
    if d50 > sizes[-1][1] or not clear_of(d50, [x for _, x in sizes], 0.03):
        return None
    k_floor = rng.choice([0, 1, 1, 2])
    floor = sizes[k_floor][1]
    best = next(name for name, x in sizes if x >= max(d50, floor))
    # the owner minimum should decide only some of the picks
    if d50 < floor and rng.random() < 0.6:
        return None
    rules.append(["riprap class", "the smallest HEC-23 class in Table 4 whose nominal D50 >= the Isbash D50"
                  + (f", and not smaller than Class {sizes[k_floor][0]} (owner minimum for spillway exits)"
                     if k_floor else "")])
    tables.append(table("Table 4: HEC-23 riprap classes", ["class", f"nominal D50 {u['d']}"],
                        [[name, fmt(round(x))] for name, x in sizes]))
    deliverables = [f"the peak inflow, in {u['q']}", f"the crest length to build, in {u['len']}",
                    f"the freeboard provided at the design flow, in {u['len']}", f"the exit channel velocity, in {u['v']}",
                    "the riprap class (give its designation)"]
    parts = [num_part("Q", q_in, u["q"]), num_part("L", L, u["len"], 0.001), num_part("freeboard", fb_prov, u["len"]),
             num_part("V", v, u["v"]), pick_part("class", best)]
    work.update({"class": best, "margin": min(abs(d50 / x - 1) for _, x in sizes)})
    tables.insert(0, basis(rules))
    return {"question": packet("emergency spillway, Pond 3 dam", memo, tables, deliverables), "parts": parts,
            "work": work}


# --- estimate check: takeoff, unit prices, bid tab extensions

ESTIMATE_SOURCE = (
    "average end area earthwork V = (A1 + A2) / 2 × L, / 27 for yd^3 (FDOT Design Manual 216.4, "
    "https://miragemetrics.com/tools/cut-and-fill-calculator); RCP Wall B thickness ID/12 + 1 in (ASTM C76); "
    "unit price governs over an extension (https://rfpmanagement.com/blog/bid-tabulation-guide)"
)
PIPE_US = [12, 15, 18, 24, 30, 36]
PIPE_SI = [300, 375, 450, 600, 750, 900]


def end_area_volume(stations, areas):
    return sum((a1 + a2) / 2 * (s2 - s1) for s1, s2, a1, a2 in zip(stations, stations[1:], areas, areas[1:]))


def rcp_od(d, si):
    """ASTM C76 Wall B: wall = ID/12 + 1 in (25 mm in SI here)."""
    return d + 2 * (d / 12 + (25 if si else 1))


def station_text(x, si):
    x = int(round(x))
    return f"{x // 1000}+{x % 1000:03d}" if si else f"{x // 100}+{x % 100:02d}"


def bid_error(rng, amount):
    """A plausible extension slip: two digits swapped, a dropped zero, or a carry."""
    kind = rng.choice(["swap", "swap", "carry", "decimal"])
    cents = round(amount * 100)
    if kind == "decimal" and amount > 2000:
        return round(amount / 10, 2)
    if kind == "carry":
        return round(amount + rng.choice([-1, 1]) * 10 ** rng.randint(2, 3), 2)
    digits = list(f"{int(amount)}")
    for _ in range(10):
        k = rng.randint(0, len(digits) - 2)
        if digits[k] != digits[k + 1]:
            digits[k], digits[k + 1] = digits[k + 1], digits[k]
            return round(int("".join(digits)) + (cents % 100) / 100, 2)
    return round(amount + 100, 2)


@task("estimate_packet", "civil", ESTIMATE_SOURCE, DIFFICULTIES)
def estimate_packet(rng, diff):
    return _retry(_estimate, rng, diff)


def _estimate(rng, diff):
    si = rng.random() < 0.5
    u = ({"len": "m", "a": "m^2", "v": "m^3", "pipe": "mm", "lf": "m"} if si else
         {"len": "ft", "a": "ft^2", "v": "yd^3", "pipe": "in", "lf": "LF"})
    vol_div = 1 if si else 27
    # earthwork stations
    spacing = 20 if si else 50
    n_st = {"easy": 5, "medium": 6, "hard": 6, "expert": 7}[diff]
    start = pick(rng, 100, 900, 20) if si else pick(rng, 1000, 3000, 50)
    stations = [start + k * spacing for k in range(n_st)]
    if diff == "expert":
        stations[-2] = stations[-2] - spacing / 2  # an intermediate section at a grade break
    areas = [pick(rng, 8, 30, 0.1) if si else pick(rng, 80, 320, 1)]
    for _ in stations[1:]:
        a = areas[-1] * rng.uniform(0.6, 1.5)
        areas.append(min(max(round(a, 1) if si else round(a), 3 if si else 30), 45 if si else 480))
    extra = None
    if diff != "easy":
        extra = (stations[-1] + spacing, pick(rng, 4, 40, 0.1) if si else pick(rng, 40, 420, 1))
    cut = end_area_volume(stations, areas) / vol_div
    st_rows = [[station_text(s, si), fmt(a)] for s, a in zip(stations, areas)]
    if extra:
        st_rows.append([station_text(extra[0], si), fmt(extra[1])])
    limits = f"{station_text(stations[0], si)} to {station_text(stations[-1], si)}"

    # pipe runs
    sizes = PIPE_SI if si else PIPE_US
    n_runs = {"easy": 2, "medium": 3, "hard": 3, "expert": 3}[diff]
    runs = []
    for k in range(n_runs):
        d = rng.choice(sizes[:4] if diff != "expert" else sizes)
        length = pick(rng, 40, 120, 0.5) if si else pick(rng, 120, 400, 1)
        d1 = pick(rng, 1.5, 4.5, 0.05) if si else pick(rng, 5, 14, 0.1)
        d2 = pick(rng, 1.5, 4.5, 0.05) if si else pick(rng, 5, 14, 0.1)
        runs.append((f"MH-{k + 1} to MH-{k + 2}", d, length, d1, d2))
    pipe_len = {}
    for _, d, length, _, _ in runs:
        pipe_len[d] = pipe_len.get(d, 0) + length
    n_mh = n_runs + 1
    run_rows = [[r[0], f"{r[1]}", fmt(r[2]), fmt(r[3]), fmt(r[4]), "this section"] for r in runs]
    if len({r[1] for r in runs}) == 1 and diff != "easy":
        return None
    if diff != "easy":
        run_rows.append([f"MH-{n_runs + 1} to MH-{n_runs + 2}", f"{rng.choice(sizes[:4])}",
                         fmt(pick(rng, 40, 120, 0.5) if si else pick(rng, 120, 400, 1)),
                         fmt(pick(rng, 1.5, 4.5, 0.05) if si else pick(rng, 5, 14, 0.1)),
                         fmt(pick(rng, 1.5, 4.5, 0.05) if si else pick(rng, 5, 14, 0.1)),
                         "next section"])

    # trench and bedding
    clear_side = rng.choice([225, 300]) if si else rng.choice([9, 12])
    w_min = rng.choice([750, 900]) if si else rng.choice([30, 36])
    t_bed = rng.choice([100, 150]) if si else rng.choice([4, 6])
    k = 1000 if si else 12
    trench = bedding = 0.0
    for _, d, length, d1, d2 in runs:
        od = rcp_od(d, si)
        w_raw = od + 2 * clear_side
        if diff == "expert" and not clear_of(w_raw, [w_min], 0.03):
            return None
        w = max(w_raw, w_min) if diff == "expert" else w_raw
        depth = (d1 + d2) / 2 + t_bed / k
        trench += w / k * depth * length
        if diff == "expert":
            bedding += (w / k * (t_bed / k + od / 2 / k) - math.pi * (od / k) ** 2 / 8) * length
        else:
            bedding += w / k * t_bed / k * length
    trench /= vol_div
    bedding /= vol_div

    # the engineer unit prices
    if si:
        p_cut, p_tr, p_bed = pick(rng, 8, 25, 0.5), pick(rng, 20, 45, 0.5), pick(rng, 40, 80, 1)
        rate = pick(rng, 0.35, 0.55, 0.01)
        p_pipe = {d: round(d * rate * rng.uniform(0.95, 1.05)) for d in sizes}
        p_mh = pick(rng, 4000, 9000, 50)
    else:
        p_cut, p_tr, p_bed = pick(rng, 6, 18, 0.25), pick(rng, 15, 35, 0.25), pick(rng, 30, 60, 0.5)
        rate = pick(rng, 3.2, 5.0, 0.05)
        p_pipe = {d: round(d * rate * rng.uniform(0.95, 1.05)) for d in sizes}
        p_mh = pick(rng, 3000, 7500, 50)
    mob = pick(rng, 8000, 40000, 500)
    est_items = [("Roadway excavation", cut, u["v"], p_cut)]
    if diff != "easy":
        est_items += [("Trench excavation", trench, u["v"], p_tr), ("Pipe bedding", bedding, u["v"], p_bed)]
    est_items += [(f"{d} {u['pipe']} RCP", pipe_len[d], u["lf"], p_pipe[d]) for d in sorted(pipe_len)]
    est_items += [("Manhole", n_mh, "EA", p_mh), ("Mobilization", 1, "LS", mob)]
    estimate = sum(q * p for _, q, _, p in est_items)

    rules = [["earthwork", f"average end area between consecutive stations of Table 1 within {limits}"
                           + ("" if si else "; yd^3 = ft^3 / 27")],
             ["pipe", "pay length manhole centre to centre (Table 2)"]]
    if diff != "easy":
        if diff == "expert":
            w_rule = (f"trench width = RCP outside diameter + 2 × {fmt(clear_side)} {'mm' if si else 'in'}, not less "
                      f"than {fmt(w_min)} {'mm' if si else 'in'}")
            bed_rule = (f"trench bottom up to the springline less the half pipe: (W (t + OD/2) - pi OD^2 / 8) × "
                        f"length, t = {fmt(t_bed)} {'mm' if si else 'in'}")
        else:
            w_rule = f"trench width = RCP outside diameter + 2 × {fmt(clear_side)} {'mm' if si else 'in'}"
            bed_rule = f"bedding layer under the pipe: trench width × {fmt(t_bed)} {'mm' if si else 'in'} × length"
        rules.append(["trench", w_rule + f"; depth = mean of the two invert depths + {fmt(t_bed)} "
                                         f"{'mm' if si else 'in'} bedding (pipe wall ignored); vertical sides; per run"])
        rules.append(["bedding", bed_rule])
        rules.append(["RCP OD", "ASTM C76 Wall B: OD = ID + 2 (ID/12 + " + ("25 mm)" if si else "1 in)")])
    rules.append(["engineer's estimate", "sum of quantity × Table 3 unit price, quantities unrounded"])
    price_rows = [[name, unit, f"{fmt(p)}"] for name, _, unit, p in est_items if unit != "LS"]
    price_rows.append(["Mobilization", "LS", fmt(mob)])
    tables = [table("Table 1: cut end areas", ["station", f"cut area {u['a']}"], st_rows),
              table(f"Table 2: storm sewer runs (invert depths below ground, {u['len']})",
                    ["run", f"RCP ID {u['pipe']}", f"length {u['len']}", "depth up", "depth down", "status"], run_rows),
              table("Table 3: engineer's unit prices ($)", ["item", "unit", "unit price"], price_rows)]
    work = {"cut": cut, "trench": trench, "bedding": bedding, "estimate": estimate}

    memo = (f"Engineer's estimate check, Elm Street drainage, Section 2: stations {limits}"
            + (", with every station of Table 1 inside the limits" if diff == "easy" else "")
            + f". The section has {n_mh} new manholes (MH-1 to MH-{n_mh}).")
    deliverables = [f"the roadway excavation (cut) volume, in {u['v']}"]
    parts = [num_part("cut", cut, u["v"])]
    if diff == "easy":
        deliverables.append("the engineer's estimate for the section, in $")
        parts.append(num_part("estimate", estimate, "$"))
    elif diff == "medium":
        deliverables += [f"the trench excavation volume, in {u['v']}", "the engineer's estimate for the section, in $"]
        parts += [num_part("trench", trench, u["v"]), num_part("estimate", estimate, "$")]
    else:
        # the low bid: unit price governs, some extensions are wrong
        bid = [("Mobilization", 1, "LS", round(mob * rng.uniform(0.8, 1.3), -2)),
               ("Grading", 1, "LS", round(cut * p_cut * rng.uniform(0.8, 1.3), -2))]
        bid += [(f"{d} {u['pipe']} RCP", round(pipe_len[d], 1), u["lf"],
                 round(p_pipe[d] * rng.uniform(1.1, 1.7), 2)) for d in sorted(pipe_len)]
        bid += [("Manholes", n_mh, "EA", round(p_mh * rng.uniform(0.8, 1.3), -1)),
                ("Traffic control", 1, "LS", round(pick(rng, 3000, 15000, 100), 2)),
                ("Pavement restoration", round(pick(rng, 120, 600, 1) if si else pick(rng, 150, 700, 1)),
                 "m^2" if si else "SY", round(pick(rng, 25, 70, 0.5), 2))]
        right = [round(q * p, 2) for _, q, _, p in bid]
        n_err = 1 if diff == "hard" else rng.choice([2, 3])
        idx = rng.sample([k for k, b in enumerate(bid) if b[2] != "LS"], n_err)
        shown = list(right)
        for k in idx:
            shown[k] = bid_error(rng, right[k])
            if shown[k] == right[k]:
                return None
        corrected = sum(right)
        submitted = sum(shown)
        pct = abs(corrected - submitted) / submitted * 100
        if not 0.2 <= pct <= 30:
            return None
        bid_rows = [[k + 1, name, fmt(q), unit, f"{p:,.2f}", f"{a:,.2f}"]
                    for k, ((name, q, unit, p), a) in enumerate(zip(bid, shown))]
        bid_rows.append(["", "Total as submitted", "", "", "", f"{submitted:,.2f}"])
        tables.append(table("Table 4: low bid, Section 2 ($; pipe items include trench and bedding)",
                            ["item", "description", "quantity", "unit", "unit price", "amount"], bid_rows))
        rules.append(["bid check", "unit price governs: amount = quantity × unit price; corrected total = sum of "
                                   "corrected amounts; percent difference = |corrected - submitted| / submitted × 100"])
        work.update({"corrected": corrected, "submitted": submitted, "errors": idx})
        if diff == "hard":
            deliverables += [f"the trench excavation volume, in {u['v']}", "the corrected bid total, in $",
                             "the percent difference between the corrected and submitted totals, in %"]
            parts += [num_part("trench", trench, u["v"]), num_part("corrected", corrected, "$"),
                      num_part("pct", pct, "%")]
        else:
            deliverables += [f"the trench excavation volume, in {u['v']}", f"the bedding volume, in {u['v']}",
                             "the engineer's estimate for the section, in $", "the corrected bid total, in $",
                             "the percent difference between the corrected and submitted totals, in %"]
            parts += [num_part("trench", trench, u["v"]), num_part("bedding", bedding, u["v"]),
                      num_part("estimate", estimate, "$"), num_part("corrected", corrected, "$"),
                      num_part("pct", pct, "%")]
    tables.insert(0, basis(rules))
    return {"question": packet("engineer's estimate check, Elm Street Section 2", memo, tables, deliverables),
            "parts": parts, "work": work}


# --- footing vs rammed aggregate piers

FOUNDATION_SOURCE = (
    "Rammed aggregate pier two-zone settlement (Lawton and Fox 1994): upper zone s = q_g / k_g, q_g = q Rs / (Ra Rs + "
    "1 - Ra), Rs = k_g / k_m; lower zone elastic s = I q H / E (Geopier Technical Bulletin 8, "
    "https://www.geopier.com/getmedia/7a03bb69-3c5d-4fe0-a653-c9540be15744/TB8.pdf); worked example Iowa DOT TR-443 "
    "Appendix H, https://rosap.ntl.bts.gov/view/dot/38801/dot_38801_DS1.pdf; 2:1 stress spread"
)


def pier_stress(q, ra, rs):
    """Stress on top of the piers under a rigid footing, Lawton and Fox (1994)."""
    return q * rs / (ra * rs + 1 - ra)


def lower_zone(q, B, h_uz, h_lz, e, si):
    """Elastic settlement of the lower zone, 2:1 spread to its middle; mm (kPa, m, MPa) or in (psf, ft, psf)."""
    z = h_uz + h_lz / 2
    dq = q * B * B / (B + z) ** 2
    return dq * h_lz / (e * 1000) * 1000 if si else dq * h_lz / e * 12


def upper_zone(q, k, si):
    """q / k: mm from kPa and MN/m^3, or in from psf (to psi) and pci."""
    return q / k if si else q / 144 / k


def footing_settlement(P, B, km, h_uz, h_lz, e, si, ra=0.0, kg=None):
    q = P / (B * B)
    if ra:
        s_uz = upper_zone(pier_stress(q, ra, kg / km), kg, si)
    else:
        s_uz = upper_zone(q, km, si)
    return s_uz + lower_zone(q, B, h_uz, h_lz, e, si)


@task("foundation_select_packet", "civil", FOUNDATION_SOURCE, DIFFICULTIES)
def foundation_select_packet(rng, diff):
    return _retry(_foundation, rng, diff)


def _foundation(rng, diff):
    si = rng.random() < 0.5
    if si:
        P = pick(rng, 350, 1800, 10)
        qa, qr = pick(rng, 75, 150, 5), pick(rng, 200, 350, 10)
        km, kg = pick(rng, 2.5, 8, 0.1), pick(rng, 25, 70, 1)
        dia = rng.choice([0.6, 0.75, 0.9])
        h_uz, h_lz = pick(rng, 2.5, 5, 0.1), pick(rng, 1.5, 6, 0.1)
        e = pick(rng, 2, 20, 0.5)
        limit = rng.choice([25, 25, 30, 40])
        t1, t2 = pick(rng, 0.6, 0.9, 0.05), pick(rng, 0.5, 0.75, 0.05)
        conc, pier_rate = pick(rng, 450, 850, 5), pick(rng, 115, 260, 5)
        step = 0.1
        u = {"p": "kN", "q": "kPa", "k": "MN/m^3", "len": "m", "s": "mm", "e": "MPa", "v": "m^3", "c": "$"}
    else:
        P = pick(rng, 80, 400, 1)
        qa, qr = pick(rng, 1500, 3000, 250), pick(rng, 4000, 7000, 500)
        km, kg = pick(rng, 8, 30, 0.5), pick(rng, 100, 250, 5)
        dia = rng.choice([2.0, 2.5, 3.0])
        h_uz, h_lz = pick(rng, 8, 16, 0.5), pick(rng, 5, 20, 0.5)
        e = pick(rng, 40, 400, 5) * 1000  # psf
        limit = rng.choice([1.0, 1.0, 1.25, 1.5])
        t1, t2 = pick(rng, 2, 3, 0.25), pick(rng, 1.5, 2.5, 0.25)
        conc, pier_rate = pick(rng, 350, 650, 5), pick(rng, 35, 80, 1)
        step = 0.5
        u = {"p": "kip", "q": "psf", "k": "pci", "len": "ft", "s": "in", "e": "psf", "v": "yd^3", "c": "$"}
    if kg / km < 4 or kg / km > 25:
        return None
    Pq = P if si else P * 1000  # kN, or lb for psf pressures
    a_pier = math.pi * dia * dia / 4
    vol_div = 1 if si else 27

    def settle(B, ra=0.0):
        return footing_settlement(Pq, B, km, h_uz, h_lz, e, si, ra, kg)

    # spread footing
    b_bear = math.sqrt(Pq / qa)
    if not clear_of_steps(b_bear, step, 0.012 * b_bear):
        return None
    if diff == "easy":
        B1 = ceil_to(b_bear, step)
        s1 = settle(B1)
        if not (5 <= s1 <= 80 if si else 0.2 <= s1 <= 3):
            return None
    else:
        lo_b = b_bear
        if settle(lo_b) > limit:
            b_set = _solve(lambda b: limit - settle(b), lo_b, 3 * lo_b)
            if not clear_of_steps(b_set, step, 0.012 * b_set):
                return None
            b_raw = b_set
        else:
            if not clear_of(settle(ceil_to(b_bear, step)), [limit], 0.03):
                return None
            b_raw = b_bear
        B1 = ceil_to(b_raw, step)
        s1 = settle(B1)
    if not (1.2 <= B1 <= 6 if si else 4 <= B1 <= 20):
        return None

    rules = [["bearing pressure", f"q = P / B^2 on a square footing, P the service column load; footing and soil "
                                  f"weights neglected; widths in steps of {fmt(step)} {u['len']}"],
             ["upper zone", f"the soil from the footing base down {fmt(h_uz)} {u['len']}"
                            + (": " if diff == "easy" else " (the pier length): ")
                            + "s_uz = q / k_m unreinforced" + ("" if si else " (q in psi = psf / 144, k in pci)")],
             ["lower zone", f"the {fmt(h_lz)} {u['len']} layer below the upper zone: s_lz = dq H / E, dq = q B^2 / (B + "
                            "z)^2 (2:1 spread), z from the footing base to the middle of the lower zone; "
                            + ("E in kPa (MPa × 1000)" if si else "dq and E in psf, H in ft, s × 12 for in")],
             ["settlement", "total s = s_uz + s_lz"]]
    soil = [["matrix soil modulus k_m (upper zone)", f"{fmt(km)} {u['k']}"],
            ["lower zone elastic modulus E", f"{fmt(e if si else e / 1000)} {'MPa' if si else 'ksf'}"]]
    work = {"b_bear": b_bear, "B1": B1, "s1": s1}
    memo = (f"Building pad 2, interior columns B-2 to B-6: service load P = {fmt(P)} {u['p']} per column, each on a "
            f"square spread footing.")
    if diff == "easy":
        rules.insert(1, ["footing width", f"B = sqrt(P / q_allow) rounded up to the step, q_allow = {fmt(qa)} {u['q']}"])
        deliverables = [f"the footing width B, in {u['len']}", f"the total settlement of that footing, in {u['s']}"]
        parts = [num_part("B", B1, u["len"], 0.001), num_part("s", s1, u["s"])]
        tables = [basis(rules), table("Table 1: soil", ["property", "value"], soil)]
        return {"question": packet("foundation choice, building pad 2", memo, tables, deliverables), "parts": parts,
                "work": work}

    qa_text = f"{fmt(qa / 1000)} ksf" if diff == "expert" and not si else f"{fmt(qa)} {u['q']}"
    rules.append(["option SF", "spread footing on the native soil: smallest B (in the steps) with q <= "
                               f"{qa_text} and total settlement <= {fmt(limit)} {u['s']}"])
    # pier option
    B2 = ceil_to(math.sqrt(Pq / qr), step)
    if not clear_of_steps(math.sqrt(Pq / qr), step, 0.012 * math.sqrt(Pq / qr)):
        return None
    if diff == "medium":
        n = rng.choice([2, 3, 4, 4, 5, 6])
        ra_target = None
    else:
        ra_target = pick(rng, 0.2, 0.35, 0.01)
        raw_n = ra_target * B2 * B2 / a_pier
        if abs(raw_n - round(raw_n)) < 0.03 * raw_n:
            return None
        n = math.ceil(raw_n)
    ra = n * a_pier / (B2 * B2)
    if not (n >= 2 and 0.12 <= ra <= 0.45):
        return None
    q2 = Pq / (B2 * B2)
    q_g = pier_stress(q2, ra, kg / km)
    s2 = settle(B2, ra)
    if not clear_of(s2, [limit], 0.03) or not (0.4 * limit < s2 < 2 * limit):
        return None
    rules.append(["option RAP", f"footing on rammed aggregate piers {fmt(dia)} {u['len']} diameter, {fmt(h_uz)} "
                                   f"{u['len']} long: smallest B (in the steps) with q <= {fmt(qr)} {u['q']} (reinforced "
                                   "allowable); "
                                   + (f"n piers = Ra,target B^2 / pier area rounded up, Ra,target = {fmt(ra_target)}; "
                                      if ra_target else "")
                                   + "Ra = n × pier area / B^2; upper zone s_uz = q_g / k_g, q_g = q Rs / (Ra Rs + 1 - "
                                   f"Ra), Rs = k_g / k_m, k_g = {fmt(kg)} {u['k']}; lower zone as for SF; B is set by "
                                   f"bearing only: the option fails if total settlement > {fmt(limit)} {u['s']} (do not "
                                   "enlarge B)"])
    work.update({"B2": B2, "n": n, "ra": ra, "q_g": q_g, "s2": s2})
    tables = [table("Table 1: soil", ["property", "value"], soil)]

    if diff == "medium":
        memo += f" Option RAP puts {n} piers under each footing."
        deliverables = [f"the option SF footing width, in {u['len']}", f"the option RAP footing width, in {u['len']}",
                        f"the option RAP total settlement, in {u['s']}"]
        parts = [num_part("B SF", B1, u["len"], 0.001), num_part("B RAP", B2, u["len"], 0.001),
                 num_part("s RAP", s2, u["s"])]
        tables.insert(0, basis(rules))
        return {"question": packet("foundation choice, building pad 2", memo, tables, deliverables), "parts": parts,
                "work": work}

    # costs and the pick
    cost1 = B1 * B1 * t1 / vol_div * conc
    n_foot = rng.randint(12, 40)
    mob = pick(rng, 6000, 20000, 500) if diff == "expert" else 0.0
    cost2 = B2 * B2 * t2 / vol_div * conc + n * h_uz * pier_rate + mob / n_foot
    ok1, ok2 = True, s2 <= limit
    bmax = None
    if diff == "expert":
        bmax = round(rng.choice([B1 - step * rng.randint(1, 3), B1 + step * rng.randint(1, 4)]) + step / 2, 6)
        ok1 = B1 <= bmax
    if not (ok1 or ok2):
        return None
    if ok1 and ok2:
        if abs(cost1 - cost2) < 0.04 * min(cost1, cost2):
            return None
        choice = "SF" if cost1 < cost2 else "RAP"
    else:
        choice = "SF" if ok1 else "RAP"
    # keep the two answers about even
    if choice == "RAP" and rng.random() < (0.5 if diff == "hard" else 0.68):
        return None
    rules.append(["cost", f"concrete in place {fmt(conc)} $/{u['v']} over B^2 × thickness (SF {fmt(t1)} {u['len']}, RAP "
                          f"footing {fmt(t2)} {u['len']}); piers {fmt(pier_rate)} $ per {u['len']} of pier"
                          + (f"; RAP mobilization {fmt(mob)} $ shared equally over the {n_foot} RAP footings of the "
                             "building" if mob else "")])
    rules.append(["choice", "the cheaper per footing of the options that meet their limits" +
                            (f"; SF also needs B <= {fmt(bmax)} {u['len']} (clear of the utility trench between "
                             "footings)" if bmax else "")])
    tables.append(table("Table 2: options", ["option", "designation"],
                        [["spread footing on native soil", "SF"], ["footing on rammed aggregate piers", "RAP"]]))
    loads = [["B-2 to B-6", "interior", f"{fmt(P)} {u['p']}", "pad 2, this check"],
             ["A-1 to A-6", "exterior", f"{fmt(round(P * 0.6))} {u['p']}", "pad 1, separate check"]]
    if diff == "expert":
        loads.append(["C-2 to C-6", "interior", f"{fmt(round(P * 1.2))} {u['p']}", "pad 3, separate check"])
        tables.append(table("Table 3: column loads (service)", ["columns", "type", "P", "use"], loads))
        memo = ("Building pad 2, interior columns B-2 to B-6, each on a square footing; loads in Table 3.")
    work.update({"cost1": cost1, "cost2": cost2, "choice": choice, "ok1": ok1, "ok2": ok2})
    tables.insert(0, basis(rules))
    if diff == "hard":
        deliverables = [f"the option SF footing width, in {u['len']}", "the number of piers per RAP footing",
                        f"the option RAP total settlement, in {u['s']}", "the option to use (SF or RAP)"]
        parts = [num_part("B SF", B1, u["len"], 0.001), num_part("n", float(n), "piers", 0.001),
                 num_part("s RAP", s2, u["s"]), pick_part("option", choice)]
    else:
        deliverables = [f"the option SF footing width, in {u['len']}", "the number of piers per RAP footing",
                        f"the option RAP total settlement, in {u['s']}", "the option SF cost per footing, in $",
                        "the option RAP cost per footing, in $", "the option to use (SF or RAP)"]
        parts = [num_part("B SF", B1, u["len"], 0.001), num_part("n", float(n), "piers", 0.001),
                 num_part("s RAP", s2, u["s"]), num_part("cost SF", cost1, "$"), num_part("cost RAP", cost2, "$"),
                 pick_part("option", choice)]
    return {"question": packet("foundation choice, building pad 2", memo, tables, deliverables), "parts": parts,
            "work": work}

