"""Structural packets, v4: an NDS sawn lumber beam and an AISC 360-22 F2 steel beam with lateral-torsional buckling.

Each prompt carries its design basis (Table 0): the load combination, every adjustment factor, the unbraced length
of each segment and the pick rule, so one answer follows from the prompt alone. Reference design values and shape
properties are packet tables rounded from published data.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, num_part, packet, pick_part, table

FT = 0.3048
IN_MM = 25.4
KIP_KN = 4.448222
KIPFT_KNM = 1.355818


def _targeted(gen, rng, diff, choices):
    """Draw the wanted pick first and redraw until the item lands on it, so the picks spread evenly."""
    tries = 0
    while True:
        if tries % 3000 == 0:
            target = rng.choice(choices)
        tries += 1
        out = gen(rng, diff, target)
        if out:
            return out


def ft_in(x):
    """Feet as feet and inches text, to the nearest inch."""
    f = int(x)
    i = round((x - f) * 12)
    return f"{f} ft {i} in" if i else f"{f} ft"


# --- NDS sawn lumber beam

TIMBER_SOURCE = (
    "NDS 2018/2024 ASD: F'b = Fb CD CM Ct CL CF Cr, F'v = Fv CD CM Ct, E' = E CM Ct, beam stability CL from RB = "
    "sqrt(le d / b^2), FbE = 1.20 E'min / RB^2, le per Table 3.3.3, CD by load duration, CM and Ct tables, "
    "long-term deflection Kcr: https://calcs.com/docs/calculators/us/beams/timberBeamASDNDS-2024, "
    "https://staticstructures.net/guides/wood-floor-joist-design-example, AWC Structural Wood Design ASD/LRFD "
    "problem 10 (CL): https://web-media.awc.org/wp-content/uploads/2021/12/17210643/WDF-2004-UsingASDandLRFD-0512.pdf, "
    "https://sites.esm.psu.edu/courses/emch213d/links/materials/wood.php"
)
# species and grade, Fb, Fv, E, Emin (psi), 2 in to 4 in thick, visually graded. packet table
SPECIES = [
    ("DF-L Select Structural", 1500, 180, 1900000, 690000), ("DF-L No.1", 1000, 180, 1700000, 620000),
    ("DF-L No.2", 900, 180, 1600000, 580000), ("Hem-Fir No.1", 975, 150, 1500000, 550000),
    ("Hem-Fir No.2", 850, 150, 1300000, 470000), ("SPF No.1/No.2", 875, 135, 1400000, 510000),
]
DEPTHS = {6: 5.5, 8: 7.25, 10: 9.25, 12: 11.25, 14: 13.25}
# size factor CF on Fb by nominal depth, for 2x and for 4x members. packet table
CF = {2: {6: 1.3, 8: 1.2, 10: 1.1, 12: 1.0, 14: 0.9}, 4: {6: 1.3, 8: 1.3, 10: 1.2, 12: 1.1, 14: 1.0}}
THICK = {2: 1.5, 4: 3.5}


def wet_factors(fb, cf):
    """CM for (Fb, Fv, E): Fb 0.85 unless Fb CF <= 1150 psi."""
    return (1.0 if fb * cf <= 1150 else 0.85), 0.97, 0.9


def temp_factors(hot, wet):
    """Ct for (Fb, Fv, E) at 100 F < T <= 125 F, else 1."""
    if not hot:
        return 1.0, 1.0, 1.0
    f = 0.7 if wet else 0.8
    return f, f, 0.9


def effective_length(lu, d):
    """NDS Table 3.3.3, single span, uniformly distributed load."""
    return 2.06 * lu if lu / d < 7 else 1.63 * lu + 3 * d


def beam_stability(fb_star, emin_adj, le, b, d):
    """(RB, CL) from NDS 3.3.3."""
    rb = math.sqrt(le * d / b**2)
    a = 1.20 * emin_adj / rb**2 / fb_star
    c = (1 + a) / 1.9
    return rb, c - math.sqrt(c * c - a / 0.95)


def timber_check(sp, thick, nom, span, w_str, cd, wet, hot, repetitive, lu, w_def):
    """Adjusted values, stresses and deflections for one size.

    w_str plf for strength with its CD; w_def (D plf, variable plf) for deflection. span and lu in ft.
    """
    _, fb, fv, e, emin = sp
    b, d = THICK[thick], DEPTHS[nom]
    cf = CF[thick][nom]
    cm = wet_factors(fb, cf) if wet else (1.0, 1.0, 1.0)
    ct = temp_factors(hot, wet)
    cr = 1.15 if repetitive else 1.0
    fb_star = fb * cd * cm[0] * ct[0] * cf * cr
    e_adj, emin_adj = e * cm[2] * ct[2], emin * cm[2] * ct[2]
    if lu:
        le = effective_length(lu * 12, d)
        rb, cl = beam_stability(fb_star, emin_adj, le, b, d)
    else:
        le, rb, cl = 0.0, 0.0, 1.0
    fb_adj = fb_star * cl
    fv_adj = fv * cd * cm[1] * ct[1]
    s, area, i = b * d * d / 6, b * d, b * d**3 / 12
    L = span * 12
    m = w_str * span**2 / 8 * 12
    v = w_str * span / 2
    defl = [5 * (w / 12) * L**4 / (384 * e_adj * i) for w in w_def]
    return {"fb_adj": fb_adj, "fv_adj": fv_adj, "e_adj": e_adj, "emin_adj": emin_adj, "cl": cl, "rb": rb, "le": le,
            "fb": m / s, "fv": 1.5 * v / area, "d_dead": defl[0], "d_var": defl[1], "cf": cf, "cm": cm, "ct": ct}


@task("timber_packet", "structural", TIMBER_SOURCE, DIFFICULTIES)
def timber_packet(rng, diff):
    return _targeted(_timber, rng, diff, [None] if diff == "easy" else [6, 8, 10, 12, 14])


def _timber(rng, diff, target):
    sp = rng.choice(SPECIES)
    roof = diff == "expert"
    thick = 4 if roof else 2
    noms = [6, 8, 10, 12, 14]
    trial = rng.choice(noms[1:4])
    wet = diff in ("hard", "medium") and rng.random() < 0.4
    hot = diff in ("hard", "expert") and rng.random() < 0.4
    kcr = 2.0 if wet else 1.5
    work = {}

    if roof:
        span = pick(rng, 8, 18, 1 / 12)
        trib_in = rng.randint(36, 120)
        trib = trib_in / 12
        dead_items = [("roofing", pick(rng, 2.5, 6, 0.5)), ("sheathing", pick(rng, 1.5, 3, 0.5)),
                      ("rafters and insulation", pick(rng, 3, 8, 0.5))]
        dead_psf = sum(x for _, x in dead_items)
        self_plf = pick(rng, 3, 8, 0.5)
        lr = rng.choice([12, 16, 20])
        snow = pick(rng, 10, 50, 5)
        wd = dead_psf * trib + self_plf
        combos = [("D", wd, 0.9), ("D + Lr", wd + lr * trib, 1.25), ("D + S", wd + snow * trib, 1.15)]
        name, w_str, cd = max(combos, key=lambda c: c[1] / c[2])
        if not clear_of(sorted(c[1] / c[2] for c in combos)[-1], [sorted(c[1] / c[2] for c in combos)[-2]], 0.03):
            return None
        w_def = (wd, snow * trib)
        brace = rng.choice(["ends", "mid"])
        lu = span if brace == "ends" else span / 2
        repetitive = False
        work.update({"combo": name, "w": w_str, "cd": cd})
    else:
        span = pick(rng, 8, 20, 0.5)
        spacing = rng.choice([12, 16, 24])
        dead = pick(rng, 8, 20, 1)
        live = rng.choice([30, 40, 50, 60, 80, 100])
        trib = spacing / 12
        w_str = (dead + live) * trib
        cd = 1.0
        w_def = (dead * trib, live * trib)
        lu = 0.0
        repetitive = True

    res = {n: timber_check(sp, thick, n, span, w_str, cd, wet, hot, repetitive, lu, w_def) for n in noms}
    if lu:
        for n in noms:
            if not clear_of(lu * 12 / DEPTHS[n], [7], 0.02) or res[n]["rb"] > 50:
                return None
    t = res[trial]
    work.update({"trial": trial, "res": res})
    total_lim, var_lim = (180, 240) if roof else (240, 360)

    def passes(r, deflection):
        checks = [r["fb"] / r["fb_adj"], r["fv"] / r["fv_adj"]]
        if deflection:
            span_in = span * 12
            checks += [r["d_var"] / (span_in / var_lim), (kcr * r["d_dead"] + r["d_var"]) / (span_in / total_lim)]
        if not clear_of(max(checks), [1.0], 0.02):
            return None
        return max(checks) <= 1

    if diff != "easy":
        ok = [passes(res[n], diff in ("hard", "expert")) for n in noms]
        if None in ok or not any(ok):
            return None
        best = noms[ok.index(True)]
        if best != target:
            return None
        work["best"] = best
    elif not 0.4 < t["fb"] / t["fb_adj"] < 1.3:
        return None

    size = f"{thick}x"
    spname = sp[0]
    rows = [["bending", "F'b = Fb CD CM Ct CL CF Cr; fb = M / S, M = w L^2 / 8, S = b d^2 / 6 with the dressed "
                        "sizes of Table 2"]]
    if diff != "easy":
        rows.append(["shear", "F'v = Fv CD CM Ct; fv = 1.5 V / (b d) with V = w L / 2 at the support (no reduction "
                              "for loads near the support)"])
    if diff in ("hard", "expert"):
        rows.append(["stiffness", "E' = E CM Ct, E'min = Emin CM Ct; deflection 5 w L^4 / (384 E' I), I = b d^3 / 12"])
        var = "snow S" if roof else "live L"
        rows.append(["deflection", f"{var} alone at most L/{var_lim}; long-term Kcr x (dead deflection) + {var} "
                                   f"deflection at most L/{total_lim}, Kcr = {fmt(kcr)}"])
    if roof:
        rows.append(["combinations", "D (CD 0.9), D + Lr (CD 1.25), D + S (CD 1.15); the governing one has the largest "
                                     "w / CD; use its w and CD for bending and shear"])
    else:
        rows.append(["combination", "D + L, CD = 1.0 (occupancy live load)"])
    cm_text = "wet service (MC > 19%): CM = 0.85 on Fb (1.0 where Fb CF <= 1150 psi), 0.97 on Fv, 0.9 on E and Emin"
    rows.append(["moisture", cm_text if wet else "dry service, CM = 1.0"])
    if hot:
        rows.append(["temperature", "sustained 100 to 125 °F: Ct = " + ("0.7" if wet else "0.8")
                                    + " on Fb and Fv, 0.9 on E and Emin"])
    else:
        rows.append(["temperature", "at most 100 °F, Ct = 1.0"])
    if repetitive:
        rows.append(["repetitive", f"joists at {spacing} in on centre share load through the subfloor: Cr = 1.15; "
                                   "compression edge braced by the subfloor, CL = 1.0"])
    else:
        rows.append(["stability", "single member, Cr = 1.0; lu = " + ("span (braced at the supports only)"
                                                                     if brace == "ends" else
                                                                     "span / 2 (blocking at midspan)")
                                  + "; le (single span, uniform load): lu/d < 7: 2.06 lu, lu/d >= 7: 1.63 lu + 3d, lu and d in in; RB = "
                                    "sqrt(le d / b^2); FbE = 1.20 E'min / RB^2; CL = (1 + a)/1.9 - sqrt(((1 + a)/1.9)^2 "
                                    "- a/0.95), a = FbE / Fb*, Fb* = Fb times every factor except CL; use these "
                                    "equations even where depth/breadth rules would allow CL = 1"])
    if diff != "easy":
        what = "bending, shear and the deflection limits" if diff in ("hard", "expert") else "bending and shear"
        rows.append(["size", f"the lightest {size} size in Table 2 passing {what}, sizes in table order"])
    tables = [basis(rows)]
    tables.append(table("Table 1: reference design values, psi (packet table)", ["species and grade", "Fb", "Fv", "E",
                                                                                "Emin"],
                        [[s[0], s[1], s[2], fmt(s[3]), fmt(s[4])] for s in SPECIES]))
    tables.append(table(f"Table 2: {size} sizes and size factor CF on Fb (packet table)",
                        ["size", "b in", "d in", "CF"],
                        [[f"{thick}x{n}", fmt(THICK[thick]), fmt(DEPTHS[n]), fmt(CF[thick][n])] for n in noms]))

    if roof:
        memo = (f"Roof beam, {spname}, simply supported over {ft_in(span)}, carrying a tributary width of "
                f"{ft_in(trib)}. Dead load: " + ", ".join(f"{a} {fmt(x)} psf" for a, x in dead_items)
                + f", plus beam self-weight {fmt(self_plf)} plf. Roof live load Lr = {lr} psf, design snow load "
                  f"S = {fmt(snow)} psf. Trial size {thick}x{trial}.")
    else:
        memo = (f"Floor joists, {spname}, {spacing} in on centre, simply supported over {fmt(span)} ft. Dead load "
                f"{fmt(dead)} psf including self-weight, live load {live} psf. Trial size 2x{trial}.")
    if wet:
        memo += " The joists are in a covered open porch: wet service."
    if hot:
        memo += " The space runs hot: sustained temperature between 100 and 125 °F."

    trial_s = f"{thick}x{trial}"
    if diff == "easy":
        deliverables = [f"the adjusted bending design value F'b of the {trial_s}, in psi",
                        f"the bending stress fb in the {trial_s}, in psi"]
        parts = [num_part("F'b", t["fb_adj"], "psi"), num_part("fb", t["fb"], "psi")]
    elif diff == "medium":
        deliverables = [f"the adjusted bending design value F'b of the {trial_s}, in psi",
                        "the adjusted shear design value F'v, in psi",
                        "the lightest adequate size (give its designation from Table 2)"]
        parts = [num_part("F'b", t["fb_adj"], "psi"), num_part("F'v", t["fv_adj"], "psi"),
                 pick_part("size", f"{thick}x{best}")]
    elif diff == "hard":
        deliverables = [f"the adjusted bending design value F'b of the {trial_s}, in psi",
                        "the adjusted modulus of elasticity E', in psi",
                        f"the live-load deflection of the {trial_s}, in in",
                        "the lightest adequate size (give its designation from Table 2)"]
        parts = [num_part("F'b", t["fb_adj"], "psi"), num_part("E'", t["e_adj"], "psi"),
                 num_part("live deflection", t["d_var"], "in"), pick_part("size", f"{thick}x{best}")]
    else:
        deliverables = ["the governing ASD line load w, in plf",
                        f"the beam stability factor CL of the {trial_s}",
                        f"the adjusted bending design value F'b of the {trial_s}, in psi",
                        f"the long-term deflection Kcr x dead + snow of the {trial_s}, in in",
                        "the lightest adequate size (give its designation from Table 2)"]
        parts = [num_part("w", w_str, "plf"), num_part("CL", t["cl"], "-"), num_part("F'b", t["fb_adj"], "psi"),
                 num_part("long-term deflection", kcr * t["d_dead"] + t["d_var"], "in"),
                 pick_part("size", f"{thick}x{best}")]
    title = "roof beam" if roof else "floor joists"
    return {"question": packet(f"sawn lumber {title}", memo, tables, deliverables), "parts": parts, "work": work}


# --- AISC 360-22 F2 lateral-torsional buckling

LTB_SOURCE = (
    "AISC 360-22 F2: Mp = Fy Zx, Lp = 1.76 ry sqrt(E/Fy), Lr = 1.95 rts (E / 0.7Fy) sqrt(Jc/(Sx ho) + "
    "sqrt((Jc/(Sx ho))^2 + 6.76 (0.7Fy/E)^2)), inelastic and elastic LTB (F2-2, F2-3, F2-4), Cb (F1-1); Design "
    "Examples F.1-2B: https://static1.squarespace.com/static/5b50dee412b13f916dbf6993/t/5b8c7b6970a6adae1d34926d/"
    "1535933289992/AISC+14th+Ed+Design+Examples+-+Spec+Ch+F.pdf, https://www.aisc.org/publications/steel-standards/"
)
# designation, lb/ft, Zx in^3, Sx in^3, Ix in^4, ry in, rts in, J in^4, ho in. packet table rounded from published
# shape data; every shape is compact in flexure for Fy = 50 ksi
SHAPES = [
    ("W12x26", 26, 37.2, 33.4, 204, 1.51, 1.75, 0.300, 11.8), ("W12x35", 35, 51.2, 45.6, 285, 1.54, 1.79, 0.741, 12.0),
    ("W12x40", 40, 57.0, 51.5, 307, 1.94, 2.21, 0.906, 11.4), ("W12x45", 45, 64.2, 57.7, 348, 1.95, 2.23, 1.26, 11.5),
    ("W12x50", 50, 71.9, 64.2, 391, 1.96, 2.25, 1.71, 11.6), ("W14x22", 22, 33.2, 29.0, 199, 1.04, 1.27, 0.208, 13.4),
    ("W14x30", 30, 47.3, 42.0, 291, 1.49, 1.74, 0.380, 13.4), ("W14x34", 34, 54.6, 48.6, 340, 1.53, 1.78, 0.569, 13.5),
    ("W14x38", 38, 61.5, 54.6, 385, 1.55, 1.82, 0.798, 13.6), ("W16x26", 26, 44.2, 38.4, 301, 1.12, 1.36, 0.262, 15.4),
    ("W16x31", 31, 54.0, 47.2, 375, 1.17, 1.39, 0.461, 15.4), ("W16x36", 36, 64.0, 56.5, 448, 1.52, 1.79, 0.545, 15.5),
    ("W16x40", 40, 73.0, 64.7, 518, 1.57, 1.82, 0.794, 15.5), ("W16x45", 45, 82.3, 72.7, 586, 1.57, 1.83, 1.11, 15.5),
    ("W18x35", 35, 66.5, 57.6, 510, 1.22, 1.51, 0.506, 17.3), ("W18x40", 40, 78.4, 68.4, 612, 1.27, 1.56, 0.810, 17.4),
    ("W18x46", 46, 90.7, 78.8, 712, 1.29, 1.58, 1.22, 17.5), ("W18x50", 50, 101, 88.9, 800, 1.65, 1.98, 1.24, 17.4),
    ("W18x55", 55, 112, 98.3, 890, 1.67, 2.00, 1.66, 17.5), ("W21x44", 44, 95.4, 81.6, 843, 1.26, 1.60, 0.770, 20.2),
    ("W21x50", 50, 110, 94.5, 984, 1.30, 1.64, 1.14, 20.3), ("W21x55", 55, 126, 110, 1140, 1.73, 2.11, 1.24, 20.3),
    ("W21x57", 57, 129, 111, 1170, 1.35, 1.68, 1.77, 20.4), ("W21x62", 62, 144, 127, 1330, 1.77, 2.15, 1.83, 20.4),
    ("W21x68", 68, 160, 140, 1480, 1.80, 2.17, 2.45, 20.4), ("W24x55", 55, 134, 114, 1350, 1.34, 1.71, 1.18, 23.1),
    ("W24x62", 62, 153, 131, 1550, 1.38, 1.75, 1.71, 23.1), ("W24x68", 68, 177, 154, 1830, 1.87, 2.30, 1.87, 23.2),
]
METRIC_W = {
    "W12x26": "W310x38.7", "W12x35": "W310x52", "W12x40": "W310x60", "W12x45": "W310x67", "W12x50": "W310x74",
    "W14x22": "W360x32.9", "W14x30": "W360x44", "W14x34": "W360x51", "W14x38": "W360x57.8", "W16x26": "W410x38.8",
    "W16x31": "W410x46.1", "W16x36": "W410x53", "W16x40": "W410x60", "W16x45": "W410x67", "W18x35": "W460x52",
    "W18x40": "W460x60", "W18x46": "W460x68", "W18x50": "W460x74", "W18x55": "W460x82", "W21x44": "W530x66",
    "W21x50": "W530x74", "W21x55": "W530x82", "W21x57": "W530x85", "W21x62": "W530x92", "W21x68": "W530x101",
    "W24x55": "W610x82", "W24x62": "W610x92", "W24x68": "W610x101",
}
# SI: kg/m, Zx and Sx 10^3 mm^3, Ix 10^6 mm^4, ry rts ho mm, J 10^3 mm^4
SHAPES_SI = [
    (METRIC_W[n], float(METRIC_W[n].split("x")[1]), round(zx * 16.387064), round(sx * 16.387064),
     round(ix * 0.416231, 1), round(ry * IN_MM, 1), round(rts * IN_MM, 1), round(j * 416.231, 1), round(ho * IN_MM))
    for n, _, zx, sx, ix, ry, rts, j, ho in SHAPES
]
BRACING = {1: "at the supports only", 2: "at the supports and midspan", 3: "at the supports and third points",
           4: "at the supports and quarter points"}


def lp_lr(ry, rts, j, sx, ho, fy, e):
    lp = 1.76 * ry * math.sqrt(e / fy)
    jc = j / (sx * ho)
    lr = 1.95 * rts * e / (0.7 * fy) * math.sqrt(jc + math.sqrt(jc * jc + 6.76 * (0.7 * fy / e) ** 2))
    return lp, lr


def ltb_mn(shape, lb, cb, fy, e):
    """Nominal flexural strength (force x length in the shape's units) for compact doubly symmetric I, c = 1."""
    _, _, zx, sx, _, ry, rts, j, ho = shape
    mp = fy * zx
    lp, lr = lp_lr(ry, rts, j, sx, ho, fy, e)
    if lb <= lp:
        return mp
    if lb <= lr:
        return min(cb * (mp - (mp - 0.7 * fy * sx) * (lb - lp) / (lr - lp)), mp)
    s = lb / rts
    fcr = cb * math.pi**2 * e / s**2 * math.sqrt(1 + 0.078 * j / (sx * ho) * s**2)
    return min(fcr * sx, mp)


def cb_factor(mmax, ma, mb, mc):
    return 12.5 * mmax / (2.5 * mmax + 3 * ma + 4 * mb + 3 * mc)


def beam_moment(x, span, w, loads):
    """Simple span, uniform w plus point loads [(P, a)], downward positive."""
    m = w * x * (span - x) / 2
    for p, a in loads:
        m += p * x * (span - a) / span if x <= a else p * a * (span - x) / span
    return m


def segment_mmax(x0, x1, span, w, loads):
    """Exact largest moment in [x0, x1]: ends, load points and the zero-shear point of each piece."""
    pts = [x0, x1] + [a for _, a in loads if x0 < a < x1]
    if w > 0:
        ra = w * span / 2 + sum(p * (span - a) / span for p, a in loads)
        cuts = sorted([x0, x1] + [a for _, a in loads if x0 < a < x1])
        for lo, hi in zip(cuts, cuts[1:]):
            left = sum(p for p, a in loads if a <= lo + 1e-12)
            x = (ra - left) / w
            if lo < x < hi:
                pts.append(x)
    return max(abs(beam_moment(x, span, w, loads)) for x in pts)


def segments(span, n_seg, w, loads):
    """Per segment: (Lb, Mmax, Cb)."""
    out = []
    for k in range(n_seg):
        x0, x1 = span * k / n_seg, span * (k + 1) / n_seg
        lb = x1 - x0
        mm = segment_mmax(x0, x1, span, w, loads)
        ma, mb, mc = (abs(beam_moment(x0 + f * lb, span, w, loads)) for f in (0.25, 0.5, 0.75))
        out.append((lb, mm, cb_factor(mm, ma, mb, mc)))
    return out


@task("ltb_packet", "structural", LTB_SOURCE, DIFFICULTIES)
def ltb_packet(rng, diff):
    # easy and medium: spread the trial over the three LTB zones; hard and expert: spread the pick over the table
    return _targeted(_ltb, rng, diff, [1, 2, 3] if diff in ("easy", "medium") else list(range(1, 7)))


def _ltb(rng, diff, target):
    si = rng.random() < 0.5 and diff != "easy"
    fy, e = (345.0, 200000.0) if si else (50.0, 29000.0)
    table_src = SHAPES_SI if si else SHAPES
    # length conversions: shape lengths in in (US) or mm (SI); spans in ft or m
    to_len = 12.0 if not si else 1000.0

    span = pick(rng, 18, 45, 0.5) if not si else pick(rng, 6, 14, 0.1)
    n_seg = {"easy": rng.choice([1, 2, 3, 4]), "medium": rng.choice([1, 2, 3, 4]), "hard": rng.choice([2, 3, 4]),
             "expert": rng.choice([3, 4])}[diff]
    point = diff in ("hard", "expert") and rng.random() < 0.6 or diff == "expert"
    if si:
        wd, wl = pick(rng, 4, 20, 0.5), pick(rng, 4, 25, 0.5)
    else:
        wd, wl = pick(rng, 0.3, 1.5, 0.05), pick(rng, 0.3, 1.8, 0.05)
    if wl < 0.3 * wd:
        return None
    pd = pl = 0.0
    p_at = []
    if point:
        if si:
            pd, pl = pick(rng, 10, 60, 5), pick(rng, 10, 80, 5)
        else:
            pd, pl = pick(rng, 2, 15, 0.5), pick(rng, 2, 18, 0.5)
        if pl < 0.3 * pd:
            return None
        p_at = [span / 2] if rng.random() < 0.5 else [span / 3, 2 * span / 3]
    wu = 1.2 * wd + 1.6 * wl
    pu = 1.2 * pd + 1.6 * pl
    loads = [(pu, a) for a in p_at]
    segs = segments(span, n_seg, wu, loads)
    mu = max(s[1] for s in segs)
    # the asked segment: the one that holds midspan, or the left of two equal ones
    ask = (n_seg - 1) // 2
    work = {"segs": segs, "mu": mu, "ask": ask}

    def base(shape):
        """The shape in in / in^3 / in^4 (US) or mm / mm^3 / mm^4 (SI)."""
        if not si:
            return shape
        n, wt, zx, sx, ix, ry, rts, j, ho = shape
        return n, wt, zx * 1e3, sx * 1e3, ix * 1e6, ry, rts, j * 1e3, ho

    def phi_mn(shape, lb, cb):
        mn = ltb_mn(base(shape), lb * to_len, cb, fy, e)
        return 0.9 * (mn / 12 if not si else mn / 1e6)

    if diff in ("easy", "medium"):
        trial = rng.choice(table_src)
        lb, _, cb = segs[ask]
        cb_used = 1.0 if diff == "easy" else cb
        cap = phi_mn(trial, lb, cb_used)
        if not 0.5 < mu / cap < 1.5:
            return None
        _, _, _, sx, _, ry, rts, j, ho = base(trial)
        lp, lr = lp_lr(ry, rts, j, sx, ho, fy, e)
        zone = 1 if lb * to_len <= lp else 2 if lb * to_len <= lr else 3
        if zone != target:
            return None
        work["zone"] = zone
        shown = None
    else:
        shown = sorted(rng.sample(table_src, 8), key=lambda s: s[1])
        if len({s[1] for s in shown}) < 8:
            return None
        ratios = []
        for s in shown:
            r = max(sm / phi_mn(s, lb, cb) for lb, sm, cb in segs)
            if diff == "expert":
                ix = s[4] * (1 if not si else 1e6)
                L = span * to_len
                wl_n = wl / 12 if not si else wl  # kip/in or N/mm
                pl_n = pl if not si else pl * 1000
                defl = 5 * wl_n * L**4 / (384 * e * ix)
                if len(p_at) == 1:
                    defl += pl_n * L**3 / (48 * e * ix)
                elif p_at:
                    defl += 23 * pl_n * L**3 / (648 * e * ix)
                r = max(r, defl / (L / 360))
            ratios.append(r)
        if not all(clear_of(r, [1.0], 0.02) for r in ratios):
            return None
        ok = [r <= 1 for r in ratios]
        if not any(ok):
            return None
        k = ok.index(True)
        if k != target:
            return None
        trial = shown[max(0, k - rng.choice([0, 1]))] if diff == "expert" else shown[k]
        work.update({"ratios": ratios, "best": shown[k][0]})

    lu = "m" if si else "ft"
    fu, mu_u = ("kN", "kN·m") if si else ("kips", "kip-ft")
    wu_u = "kN/m" if si else "kip/ft"
    rows = [["load combination", "LRFD 1.2D + 1.6L (governs here); the uniform D given already includes the beam "
                                         "self-weight; do not add it again"],
            ["flexure", f"AISC 360-22 F2, compact doubly symmetric I-shape, Fy = {fmt(fy)} {'MPa' if si else 'ksi'}, "
                        f"E = {fmt(e)} {'MPa' if si else 'ksi'}, phi = 0.90, c = 1; Mp = Fy Zx; Lp = 1.76 ry sqrt(E/Fy); "
                        "Lr = 1.95 rts (E/0.7Fy) sqrt(Jc/(Sx ho) + sqrt((Jc/(Sx ho))^2 + 6.76 (0.7Fy/E)^2)); "
                        "Lp < Lb <= Lr: Mn = Cb [Mp - (Mp - 0.7 Fy Sx)(Lb - Lp)/(Lr - Lp)] <= Mp; Lb > Lr: Mn = Fcr "
                        "Sx <= Mp, Fcr = Cb pi^2 E / (Lb/rts)^2 sqrt(1 + 0.078 (Jc/(Sx ho))(Lb/rts)^2)"],
            ["unbraced length", f"compression flange braced {BRACING[n_seg]}: {n_seg} equal segment"
                                + ("s" if n_seg > 1 else "") + f", Lb = span / {n_seg}"]]
    if diff == "easy":
        rows.append(["Cb", "take Cb = 1.0"])
    else:
        rows.append(["Cb", "per segment, Cb = 12.5 Mmax / (2.5 Mmax + 3 MA + 4 MB + 3 MC), MA, MB, MC the absolute "
                           "moments at the quarter, centre and three-quarter points of that segment, Mmax the "
                           "largest absolute moment anywhere in the segment, including its ends"])
    if diff in ("hard", "expert"):
        check = "every segment carries its own Mmax with its own Cb and Lb"
        if diff == "expert":
            check += ("; live-load deflection at most span/360 with 5 wL L^4 / (384 E Ix) plus PL L^3 / (48 E Ix) for "
                      "one midspan load or 23 PL L^3 / (648 E Ix) for two third-point loads")
        rows.append(["selection", f"lightest (least weight) shape in Table 1 where {check}"])
    tables = [basis(rows)]
    hdr = (["shape", "kg/m", "Zx 10^3 mm^3", "Sx 10^3 mm^3", "Ix 10^6 mm^4", "ry mm", "rts mm", "J 10^3 mm^4", "ho mm"]
           if si else ["shape", "lb/ft", "Zx in^3", "Sx in^3", "Ix in^4", "ry in", "rts in", "J in^4", "ho in"])
    rows_t = [list(s[:1]) + [fmt(x) for x in s[1:]] for s in (shown or [trial])]
    tables.append(table("Table 1: shape properties (packet table)" if shown else "Table 1: trial shape properties "
                                                                                 "(packet table)", hdr, rows_t))

    names = "ABCDE"[: n_seg + 1]
    seg_name = names[ask] + names[ask + 1]
    loads_text = f"uniform D = {fmt(wd)} {wu_u} and L = {fmt(wl)} {wu_u}"
    if p_at:
        where = "at midspan" if len(p_at) == 1 else "at each third point"
        loads_text += f", plus a point load {where} of D = {fmt(pd)} {fu} and L = {fmt(pl)} {fu}"
    memo = (f"Simply supported steel floor beam, span {fmt(span)} {lu}, {loads_text}. Brace points are named A (left "
            f"support) to {names[-1]} (right support)" + (f", segment {seg_name} holds midspan" if n_seg % 2 else "")
            + ".")
    if not shown:
        memo += f" Trial shape {trial[0]}."
    elif diff == "expert":
        memo += f" Trial shape {trial[0]}."

    lb_ask, _, cb_ask = segs[ask]
    if diff == "easy":
        deliverables = [f"the maximum factored moment Mu, in {mu_u}",
                        f"the design strength phi Mn of the {trial[0]} for segment {seg_name}, in {mu_u}"]
        parts = [num_part("Mu", mu, mu_u), num_part("phi Mn", phi_mn(trial, lb_ask, 1.0), mu_u)]
    elif diff == "medium":
        deliverables = [f"the maximum factored moment Mu, in {mu_u}", f"Cb for segment {seg_name}",
                        f"the design strength phi Mn of the {trial[0]} for segment {seg_name}, in {mu_u}"]
        parts = [num_part("Mu", mu, mu_u), num_part("Cb", cb_ask, "-"),
                 num_part("phi Mn", phi_mn(trial, lb_ask, cb_ask), mu_u)]
    elif diff == "hard":
        _, _, _, sx, _, ry, rts, j, ho = base(trial)
        lr = lp_lr(ry, rts, j, sx, ho, fy, e)[1] / to_len
        deliverables = [f"the maximum factored moment Mu, in {mu_u}", f"Cb for segment {seg_name}",
                        f"Lr of the {trial[0]}, in {lu}", "the lightest adequate shape (give its designation)"]
        parts = [num_part("Mu", mu, mu_u), num_part("Cb", cb_ask, "-"), num_part("Lr", lr, lu),
                 pick_part("shape", work["best"])]
    else:
        end = segs[0]
        deliverables = [f"the maximum factored moment Mu, in {mu_u}", f"Cb for segment {seg_name}",
                        "Cb for end segment AB",
                        f"the design strength phi Mn of the {trial[0]} for segment {seg_name}, in {mu_u}",
                        "the lightest adequate shape (give its designation)"]
        parts = [num_part("Mu", mu, mu_u), num_part("Cb", cb_ask, "-"), num_part("Cb end", end[2], "-"),
                 num_part("phi Mn", phi_mn(trial, lb_ask, cb_ask), mu_u), pick_part("shape", work["best"])]
    return {"question": packet("steel beam, lateral-torsional buckling", memo, tables, deliverables), "parts": parts,
            "work": work}
