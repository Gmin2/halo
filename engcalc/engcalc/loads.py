"""Structural load packets to ASCE 7-22: MWFRS wind, seismic ELF, roof snow with a drift, a flexible roof diaphragm.

Every packet states its own design basis (Table 0) with the clauses and table rows it needs, so the answer does not
hang on which edition of the code the model remembers. Where 7-22 changed a rule from 7-16 the basis gives the 7-22 one.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, interp_rows, num_part, packet, pick_part, table

FT = 0.3048
LB_KN = 4.448222e-3
PSF_KPA = 0.0478803
PLF_KNM = 0.0145939


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


# --- wind: MWFRS, directional procedure (ASCE 7-22 ch 26-27)

WIND_SOURCE = (
    "ASCE 7-22 26.10 qz = 0.00256 Kz Kzt Ke V^2 (Kd moved out of qz) and 27.3-1 p = q Kd G Cp - qi Kd (GCpi); "
    "Kz rows of Table 26.10-1 (C and D as 7-16, B lowered above 30 ft): "
    "https://pdfcoffee.com/asce-7-22-ch-26-for-pc-sou-pdf-free.html, "
    "https://seau.org/images/meeting/022024/seau_2024_asce_7_22_updates.pdf, "
    "worked example https://structsuite.com/guides/wind-load-calculation-example-asce7-22-chapter-27-gable-roof-house"
)
KZ_FT = [15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 120]
KZ_M = [4.6, 6.1, 7.6, 9.1, 12.2, 15.2, 18.3, 21.3, 24.4, 27.4, 30.5, 36.6]
KZ = {
    "B": [0.57, 0.62, 0.66, 0.70, 0.75, 0.80, 0.84, 0.87, 0.90, 0.93, 0.96, 1.00],
    "C": [0.85, 0.90, 0.94, 0.98, 1.04, 1.09, 1.13, 1.17, 1.21, 1.24, 1.26, 1.31],
    "D": [1.03, 1.08, 1.12, 1.16, 1.22, 1.27, 1.31, 1.34, 1.38, 1.40, 1.43, 1.48],
}
LEEWARD = [(1, -0.5), (2, -0.3), (4, -0.2)]
KE_FT = [(0, 1.0), (1000, 0.96), (2000, 0.93), (3000, 0.90), (4000, 0.86), (5000, 0.83), (6000, 0.80)]
KE_M = [(0, 1.0), (305, 0.96), (610, 0.93), (914, 0.90), (1219, 0.86), (1524, 0.83), (1829, 0.80)]
GUST, KD, GCPI, CP_WW = 0.85, 0.85, 0.18, 0.8


def velocity_pressure(kz, kzt, ke, v, si=False):
    """ASCE 7-22 26.10-1: psf with V in mph, or Pa with V in m/s. No Kd here in 7-22."""
    return (0.613 if si else 0.00256) * kz * kzt * ke * v * v


def wall_pressure(q, cp, qi, gcpi, kd=KD, g=GUST):
    """ASCE 7-22 27.3-1."""
    return q * kd * g * cp - qi * kd * gcpi


def leeward_cp(l_over_b):
    if l_over_b <= 1:
        return -0.5
    if l_over_b >= 4:
        return -0.2
    return interp_rows(LEEWARD, l_over_b)[0]


def kz_at(heights, kz, z):
    if z <= heights[0]:
        return kz[0]
    return interp_rows(list(zip(heights, kz)), z)[0]


def windward_bands(heights, kz, h):
    """Windward wall split at the table heights below h, each band at Kz of its top: [(z0, z1, Kz)]."""
    tops = [z for z in heights if z < h] + [h]
    out, z0 = [], 0.0
    for z1 in tops:
        out.append((z0, z1, kz_at(heights, kz, z1)))
        z0 = z1
    return out


def wind_force(bands, qfac, qh, cp_lw, width, h):
    """Net along-wind MWFRS force and base moment, external pressures only (internal cancels). qfac turns Kz into qz."""
    force = moment = 0.0
    for z0, z1, k in bands:
        f = qfac * k * KD * GUST * CP_WW * width * (z1 - z0)
        force += f
        moment += f * (z0 + z1) / 2
    lw = qh * KD * GUST * abs(cp_lw) * width * h
    return force + lw, moment + lw * h / 2


@task("wind_mwfrs_packet", "structural", WIND_SOURCE, DIFFICULTIES)
def wind_mwfrs_packet(rng, diff):
    return _retry(_wind, rng, diff)


def _wind(rng, diff):
    si = rng.random() < 0.5
    exp = rng.choice("BCD")
    heights = KZ_M if si else KZ_FT
    hu, pu, fu = ("m", "kPa", "kN") if si else ("ft", "psf", "kips")
    if si:
        v = pick(rng, 40, 75, 1)
        span = lambda lo, hi: pick(rng, round(lo * FT), round(hi * FT), 0.5)  # noqa: E731
    else:
        v = pick(rng, 95, 170, 5)
        span = lambda lo, hi: pick(rng, lo, hi, 5)  # noqa: E731
    width = span(40, 300)
    depth = span(40, 300)
    ratio = depth / width
    if diff in ("easy", "medium"):
        h = rng.choice(heights[1:9])
    else:
        h = pick(rng, heights[1], heights[10], 0.1 if si else 0.5)
    if diff == "medium" and not (ratio <= 0.98 or ratio >= 4.08 or abs(ratio - 2) < 1e-9):
        return None
    if diff in ("hard", "expert") and not clear_of(ratio, [1, 2, 4], 0.02):
        return None
    if diff == "easy":
        ratio = 1.0
    kzt = pick(rng, 1.0, 1.2, 0.01) if diff in ("hard", "expert") else 1.0
    if diff == "expert":
        elev = pick(rng, 0, 1800, 10) if si else pick(rng, 0, 6000, 50)
        ke = interp_rows(KE_M if si else KE_FT, elev)[0]
    else:
        elev = None
        ke = 1.0 if diff == "easy" else rng.choice([1.0, 0.96, 0.93, 0.9])
    kz_col = KZ[exp]
    kh = kz_at(heights, kz_col, h)
    qfac = velocity_pressure(1, kzt, ke, v, si) / (1000 if si else 1)
    qh = qfac * kh
    cp_lw = leeward_cp(ratio)
    p_ww = wall_pressure(qh, CP_WW, qh, -GCPI)
    p_lw = -wall_pressure(qh, cp_lw, qh, GCPI)
    force, moment = wind_force(windward_bands(heights, kz_col, h), qfac, qh, cp_lw, width, h)
    if not si:
        force, moment = force / 1000, moment / 1000
    # 7-22 dropped Kd from qz; a 7-16 habit gives 0.85 qh, far outside 1%
    q_rule = ("qz = 0.613 Kz Kzt Ke V^2 in Pa with V in m/s" if si else
              "qz = 0.00256 Kz Kzt Ke V^2 in psf with V in mph")
    rows = [
        ["velocity pressure", f"ASCE 7-22 26.10-1: {q_rule}. Kd is not part of qz in 7-22"],
        ["design pressure", "ASCE 7-22 27.3-1: p = q Kd G Cp - qi Kd (GCpi), Kd = 0.85, G = 0.85 (rigid), "
                            "q = qz on the windward wall and qh elsewhere, qi = qh"],
        ["enclosure", "enclosed, GCpi = +0.18 or -0.18, take the sign that gives the larger magnitude"],
        ["wall Cp", "windward 0.8; leeward from Table 2 by L/B (L along the wind), linear between rows"],
    ]
    if diff == "medium":
        rows.append(["Kz", "Table 1 for the exposure at the mean roof height"])
    if diff in ("hard", "expert"):
        rows.append(["Kz", "Table 1 for the exposure, linear between the listed heights; the first row holds for "
                           "every height up to its top"])
        rows.append(["along-wind force", "windward wall split at the Table 1 heights below h, each band at qz of "
                                         "its top height (top band at qh); leeward at qh over the full height; "
                                         "internal pressure cancels; walls only, no roof or parapet"])
    if diff == "expert":
        rows.append(["Ke", "Table 3 at the ground elevation, linear between rows"])
    tables = [basis(rows)]
    if diff != "easy":
        hdr = ["z (m)" if si else "z (ft)"] + [f"Exposure {e}" for e in "BCD"]
        tables.append(table("Table 1: Kz (ASCE 7-22 Table 26.10-1 excerpt)", hdr,
                            [[("0-" if i == 0 else "") + fmt(z)] + [fmt(KZ[e][i]) for e in "BCD"]
                             for i, z in enumerate(heights)]))
        tables.append(table("Table 2: wall Cp (Figure 27.3-1 excerpt)", ["surface", "L/B", "Cp"], [
            ["windward", "all", "0.8"], ["leeward", "0 to 1", "-0.5"], ["leeward", "2", "-0.3"],
            ["leeward", "4 or more", "-0.2"], ["side walls", "all", "-0.7"]]))
    if diff == "expert":
        tables.append(table("Table 3: Ke (Table 26.9-1)", [f"elevation ({hu})", "Ke"],
                            [[fmt(a), fmt(b)] for a, b in (KE_M if si else KE_FT)]))

    vtxt = f"{fmt(v)} {'m/s' if si else 'mph'}"
    memo = (f"Enclosed rigid building with a flat roof, mean roof height {fmt(h)} {hu}, {fmt(width)} {hu} wide normal "
            f"to the wind and {fmt(depth)} {hu} along it. Basic wind speed {vtxt}, Exposure {exp}, Kzt = {fmt(kzt)}")
    if diff == "easy":
        memo += f", Ke = 1.0, and Kz at roof height is {fmt(kh)} (given)."
    elif diff == "expert":
        memo += f", ground elevation {fmt(elev)} {hu}."
    else:
        memo += f", Ke = {fmt(ke)}."
    deliverables = [f"qh, the velocity pressure at mean roof height, in {pu}",
                    f"the design windward wall pressure at roof height, in {pu}"]
    parts = [num_part("qh", qh, pu), num_part("windward pressure", p_ww, pu)]
    if diff != "easy":
        deliverables.append(f"the magnitude of the design leeward wall pressure (suction), in {pu}")
        parts.append(num_part("leeward pressure", p_lw, pu))
    if diff in ("hard", "expert"):
        deliverables.append(f"the net along-wind MWFRS force on the walls, in {fu}")
        parts.append(num_part("wall force", force, fu))
    if diff == "expert":
        deliverables.append(f"the overturning moment of that force about the base, in {fu}·{hu}")
        parts.append(num_part("base moment", moment, f"{fu}·{hu}"))
    return {"question": packet("MWFRS wind on the main building", memo, tables, deliverables), "parts": parts,
            "work": {"kh": kh, "ke": ke, "cp_lw": cp_lw, "ratio": ratio}}


# --- seismic: equivalent lateral force (ASCE 7-22 12.8)

SEISMIC_SOURCE = (
    "ASCE 7-22 12.8 ELF: Ta = Ct hn^x (Table 12.8-2), T no more than Cu Ta (Table 12.8-1), Method 2 Cs = SDS/(R/Ie) "
    "capped by SD1/(T R/Ie) or SD1 TL/(T^2 R/Ie), floor 0.044 SDS Ie >= 0.01 and 0.5 S1/(R/Ie) where S1 >= 0.6, "
    "V = Cs W, Fx = wx hx^k / sum wi hi^k V: https://seau.org/images/meeting/022024/seau_2024_asce_7_22_updates.pdf, "
    "worked example https://structsuite.com/guides/seismic-base-shear-example-asce7-22-two-story-wood-house"
)
# (system, Ct for hn in ft, x, R)
SYSTEMS = [
    ("Steel special moment frame", 0.028, 0.8, 8), ("Concrete special moment frame", 0.016, 0.9, 8),
    ("Steel eccentrically braced frame", 0.03, 0.75, 8), ("Steel buckling-restrained braced frame", 0.03, 0.75, 8),
    ("Special reinforced concrete shear wall", 0.02, 0.75, 5), ("Steel special concentrically braced frame", 0.02,
                                                                  0.75, 6),
]
CU = [(0.1, 1.7), (0.15, 1.6), (0.2, 1.5), (0.3, 1.4), (0.4, 1.4)]
IMPORTANCE = [("I or II", 1.0), ("III", 1.25), ("IV", 1.5)]


def approx_period(ct, x, hn_ft):
    return ct * hn_ft**x


def cu_factor(sd1):
    if sd1 <= 0.1:
        return 1.7
    if sd1 >= 0.4:
        return 1.4
    return interp_rows(CU, sd1)[0]


def seismic_cs(sds, sd1, t, tl, r, ie, s1=0.0):
    """Method 2 Cs with both bounds; returns (Cs, basic, cap, floor)."""
    basic = sds / (r / ie)
    cap = sd1 / (t * r / ie) if t <= tl else sd1 * tl / (t * t * r / ie)
    floor = max(0.044 * sds * ie, 0.01)
    if s1 >= 0.6:
        floor = max(floor, 0.5 * s1 / (r / ie))
    return max(min(basic, cap), floor), basic, cap, floor


def k_exponent(t):
    if t <= 0.5:
        return 1.0
    if t >= 2.5:
        return 2.0
    return 1 + (t - 0.5) / 2


def story_forces(weights, heights, v, k):
    s = [w * h**k for w, h in zip(weights, heights)]
    return [v * x / sum(s) for x in s]


@task("seismic_elf_packet", "structural", SEISMIC_SOURCE, DIFFICULTIES)
def seismic_elf_packet(rng, diff):
    return _retry(_seismic, rng, diff)


def _seismic(rng, diff):
    si = diff == "expert" and rng.random() < 0.5
    name, ct, x, r = rng.choice(SYSTEMS)
    n = {"easy": rng.randint(1, 3), "medium": rng.randint(2, 5), "hard": rng.randint(3, 8),
         "expert": rng.randint(3, 10)}[diff]
    first = pick(rng, 12, 18, 0.5)
    typ = pick(rng, 10, 14, 0.5)
    hts_ft = [first + typ * i for i in range(n)]
    if si:
        hts = [round(h * FT, 2) for h in hts_ft]
        hts_ft = [h / FT for h in hts]
    else:
        hts = hts_ft
    hn_ft = hts_ft[-1]
    floor_w = pick(rng, 400, 2500, 10)
    weights = [floor_w] * (n - 1) + [round(floor_w * pick(rng, 0.6, 0.9, 0.05), -1)]
    if diff == "expert":
        weights = [round(w * pick(rng, 0.9, 1.1, 0.01), -1) for w in weights[:-1]] + weights[-1:]
    sds = pick(rng, 0.25, 1.5, 0.01)
    sd1 = round(sds * pick(rng, 0.3, 0.9, 0.01), 2)
    if sd1 < 0.08:
        return None
    tl = rng.choice([4, 6, 8, 12])
    risk, ie = rng.choice(IMPORTANCE) if diff != "easy" else ("II", 1.0)
    ta = approx_period(ct, x, hn_ft)
    t, cu, t_comp, s1 = ta, cu_factor(sd1), None, 0.0
    if diff == "expert":
        t_comp = round(ta * pick(rng, 1.0, 1.8, 0.01), 2)
        if not clear_of(t_comp, [cu * ta], 0.02) or not clear_of(sd1, [c[0] for c in CU], 0.02):
            return None
        t = min(t_comp, cu * ta)
        s1 = round(sd1 * 1.5 / pick(rng, 1.0, 1.7, 0.05), 2)
        if not clear_of(s1, [0.6], 0.02):
            return None
    cs, basic, cap, floor = seismic_cs(sds, sd1, t, tl, r, ie, s1)
    lower = [0.044 * sds * ie, 0.01] + ([0.5 * s1 / (r / ie)] if s1 >= 0.6 else [])
    if not clear_of(basic, [cap], 0.02) or not clear_of(min(basic, cap), lower, 0.02):
        return None
    if not clear_of(0.044 * sds * ie, [0.01], 0.02) or not clear_of(t, [tl, 0.5, 2.5], 0.02):
        return None
    w_tot = sum(weights)
    v = cs * w_tot
    k = k_exponent(t)
    f_roof = story_forces(weights, hts, v, k)[-1]

    wu, hu = ("kN", "m") if si else ("kips", "ft")
    if si:
        weights = [round(w * 4.448222, -1) for w in weights]
        w_tot = sum(weights)
        v, f_roof = cs * w_tot, story_forces(weights, hts, cs * w_tot, k)[-1]
    rows = [
        ["base shear", "ASCE 7-22 12.8.1, V = Cs W, W = sum of the level weights above the seismic base in Table 2; the structure is regular, so ELF is permitted (Table 12.6-1)"],
        ["Cs", "12.8.1.1 Method 2 (two-period spectrum, as 7-16): SDS/(R/Ie), not more than SD1/(T R/Ie) for T <= TL "
               "or SD1 TL/(T^2 R/Ie) for T > TL, not less than 0.044 SDS Ie nor 0.01"],
        ["period", "Ta = Ct hn^x from Table 1 with hn in ft"],
        ["vertical distribution", "12.8.3: Fx = V wx hx^k / sum wi hi^k; k = 1 for T <= 0.5 s, 2 for T >= 2.5 s, "
                                  "linear between"],
    ]
    if diff == "expert":
        rows[1][1] += "; where S1 >= 0.6 also not less than 0.5 S1/(R/Ie). This floor applies to Method 1 and 2"
        rows[2][1] += ("; a computed period may be used but not above Cu Ta, Cu from Table 3 (linear in SD1 between "
                       "rows); T = min(computed, Cu Ta) is used for Cs and k")
    if diff != "easy":
        rows.append(["Ie", "Table 1.5-2: risk category I or II 1.0, III 1.25, IV 1.5"])
    tables = [basis(rows),
              table("Table 1: Ct and x (Table 12.8-2 excerpt, hn in ft)", ["structure type", "Ct", "x"],
                    [["Steel moment frames", "0.028", "0.8"], ["Concrete moment frames", "0.016", "0.9"],
                     ["Steel eccentrically or buckling-restrained braced frames", "0.03", "0.75"],
                     ["All other structural systems", "0.02", "0.75"]])]
    lv = [[f"Level {i + 1}" if i < n - 1 else "Roof", fmt(h), fmt(w)] for i, (h, w) in enumerate(zip(hts, weights))]
    if diff in ("hard", "expert"):
        lv.insert(0, ["Basement (below the seismic base)", "0", fmt(round(weights[0] * 1.3, -1))])
    tables.append(table("Table 2: levels", ["level", f"height above base ({hu})", f"weight ({wu})"], lv))
    if diff == "expert":
        tables.append(table("Table 3: Cu (Table 12.8-1)", ["SD1", "Cu"],
                            [[">= 0.4", "1.4"], ["0.3", "1.4"], ["0.2", "1.5"], ["0.15", "1.6"], ["<= 0.1", "1.7"]]))
    memo = (f"{name} building, R = {r}, risk category {risk}. SDS = {fmt(sds)}, SD1 = {fmt(sd1)}, TL = {tl} s"
            + (f", S1 = {fmt(s1)}" if diff == "expert" else "") + ".")
    if diff == "expert":
        memo += f" The analysis model gives a fundamental period of {fmt(t_comp)} s."
    deliverables = ["the approximate period Ta, in s", f"the seismic base shear V, in {wu}"]
    parts = [num_part("Ta", ta, "s"), num_part("base shear", v, wu)]
    if diff != "easy":
        deliverables.insert(1, "the seismic response coefficient Cs")
        parts.insert(1, num_part("Cs", cs, "-"))
    if diff == "expert":
        deliverables[0] = "the period T used for Cs, in s"
        parts[0] = num_part("T", t, "s")
        deliverables.append("the distribution exponent k")
        parts.append(num_part("k", k, "-"))
    if diff in ("hard", "expert"):
        deliverables.append(f"the lateral force at the roof level, in {wu}")
        parts.append(num_part("roof force", f_roof, wu))
    return {"question": packet("seismic base shear, ELF", memo, tables, deliverables), "parts": parts,
            "work": {"ta": ta, "t": t, "basic": basic, "cap": cap, "floor": floor, "k": k}}


# --- snow: flat and sloped roofs, leeward drift on a lower roof (ASCE 7-22 ch 7)

SNOW_SOURCE = (
    "ASCE 7-22 ch 7: pf = 0.7 Ce Ct pg with risk-category ground snow loads and no Is, pm = 20 psf for pg > 20 as a "
    "separate case, ps = Cs pf, gamma = 0.13 pg + 14 <= 30 pcf, drift Eq 7.6-1 hd = 1.5 sqrt(pg^0.74 lu^0.70 W2^1.7 "
    "/ gamma), w = 4 hd or 4 hd^2/hc <= 8 hc, windward 0.75 hd over 8 x its height: "
    "https://support.tekla.com/doc/tekla-structural-designer/2026/asce7_22_updates, "
    "https://www.structuremag.org/article/snow-and-rain-loads-in-asce-7-22, "
    "https://www.mitek-us.com/wp-content/uploads/2025/07/Changes-in-Flat-Roof-Snow-Calculation-in-ASCE-7-22.pdf, "
    "worked example https://www.youtube.com/watch?v=35ocNXmSkYI"
)
CE = {"B": (0.9, 1.0, 1.2), "C": (0.9, 1.0, 1.1), "D": (0.8, 0.9, 1.0)}
EXPOSURES = ["fully exposed", "partially exposed", "sheltered"]
# Cs = 1 up to this slope (degrees), then linear to 0 at 70 degrees: (Ct, slippery) -> slope
CS_START = {(1.0, True): 5, (1.0, False): 30, (1.1, True): 10, (1.1, False): 37.5, (1.2, True): 15, (1.2, False): 45}
RC_FACTORS = {"I": 0.85, "II": 1.0, "III": 1.12, "IV": 1.22}


def flat_snow(ce, ct, pg):
    return 0.7 * ce * ct * pg


def snow_density(pg):
    return min(0.13 * pg + 14, 30)


def drift_height(pg, lu, w2):
    """ASCE 7-22 Eq 7.6-1, ft with pg in psf and lu in ft. No 20 ft floor on lu in 7-22."""
    return 1.5 * math.sqrt(pg**0.74 * lu**0.70 * w2**1.7 / snow_density(pg))


def leeward_shape(hd, hc):
    """(drift height used, width) for a leeward drift with clear height hc."""
    if hd <= hc:
        return hd, 4 * hd
    return hc, min(4 * hd * hd / hc, 8 * hc)


def slope_factor(slope, start):
    if slope <= start:
        return 1.0
    return max(0.0, (70 - slope) / (70 - start))


def joist_moment(span, s, p_bal, pd, w):
    """Max moment, simply supported joist from the step (x = 0) under s p_bal plus a triangle s pd falling to 0 at w."""
    u, tri = s * p_bal, s * pd
    ra = u * span / 2 + tri * w / 2 * (span - w / 3) / span

    def shear(x):
        return ra - u * x - (tri * (x - x * x / (2 * w)) if x < w else tri * w / 2)

    def moment(x):
        if x < w:
            m_tri = tri * (x * x / 2 - x**3 / (6 * w))
        else:
            m_tri = tri * w / 2 * (x - w / 3)
        return ra * x - u * x * x / 2 - m_tri

    lo, hi = 0.0, span
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if shear(mid) > 0 else (lo, mid)
    return moment(lo)


@task("snow_packet", "structural", SNOW_SOURCE, DIFFICULTIES)
def snow_packet(rng, diff):
    return _retry(_snow, rng, diff)


def _snow(rng, diff):
    pg2 = pick(rng, 25, 70, 1)
    rc = rng.choice(list(RC_FACTORS))
    pgs = {k: round(pg2 * f) for k, f in RC_FACTORS.items()}
    pg = pgs[rc]
    terrain = rng.choice("BCD")
    exposure = rng.randrange(3)
    ce = CE[terrain][exposure]
    ct = rng.choice([1.0, 1.1, 1.2])
    pf = flat_snow(ce, ct, pg)
    if not clear_of(pf, [20], 0.02):
        return None
    design_flat = max(pf, 20.0)

    rows = [["flat roof snow", "ASCE 7-22 7.3: pf = 0.7 Ce Ct pg. There is no importance factor Is in 7-22; pg is the "
                               "ground snow load for the building's risk category (Table 1)"],
            ["minimum roof snow", "7.3.4, slopes under 15 degrees: pm = pg for pg <= 20 psf, 20 psf for pg > 20 psf. "
                                  "A separate uniform case, never combined with drift"]]
    tables = []
    pg_tbl = table("Table 1: ground snow load pg (psf) by risk category", ["risk category", "pg"],
                   [[k, pgs[k]] for k in RC_FACTORS])
    ce_tbl = table("Table 2: Ce (Table 7.3-1 excerpt)", ["terrain"] + EXPOSURES,
                   [[t] + [fmt(c) for c in CE[t]] for t in "BCD"])
    ct_text = {1.0: "heated, poorly insulated roof", 1.1: "heated, well insulated roof", 1.2: "unheated"}[ct]
    memo = (f"Risk category {rc} building, surface roughness {terrain}, roof {EXPOSURES[exposure]}. "
            f"Ct = {fmt(ct)} ({ct_text}, from Tables 7.3-2 and 7.3-3, given).")
    if diff == "easy":
        memo = (f"Low-slope roof (2 degrees). pg = {pg} psf for this risk category, Ce = {fmt(ce)}, Ct = {fmt(ct)}, "
                "no rain-on-snow surcharge.")
        tables = [basis(rows)]
        deliverables = ["the flat roof snow load pf, in psf",
                        "the design uniform roof snow load, the larger of pf and pm, in psf"]
        parts = [num_part("pf", pf, "psf"), num_part("design uniform load", design_flat, "psf")]
        return {"question": packet("roof snow", memo, tables, deliverables), "parts": parts, "work": {"pf": pf}}
    tables += [pg_tbl, ce_tbl]

    if diff == "medium":
        slippery = rng.random() < 0.5
        start = CS_START[(ct, slippery)]
        slope = pick(rng, 15, 55, 0.5)
        if not clear_of(slope, [start], 0.02):
            return None
        ps = slope_factor(slope, start) * pf
        rows.append(["sloped roof", "7.4: ps = Cs pf, Cs from Table 3 for the roof's Ct and surface"])
        tables.insert(0, basis(rows))
        tables.append(table("Table 3: Cs (Figure 7.4-1 as curve points: Cs = 1 up to the slope given, then linear "
                            "to 0 at 70 degrees)", ["Ct", "slippery unobstructed", "other surfaces"],
                            [[fmt(c), fmt(CS_START[(c, True)]), fmt(CS_START[(c, False)])] for c in (1.0, 1.1, 1.2)]))
        memo += (f" Main roof: low slope (2 degrees), no rain-on-snow surcharge. Canopy roof: {fmt(slope)} degrees, "
                 f"{'metal standing seam (slippery, unobstructed)' if slippery else 'asphalt shingles'}, same Ct.")
        deliverables = ["the flat roof snow load pf, in psf",
                        "the design uniform snow load on the main roof, the larger of pf and pm, in psf",
                        "the sloped roof snow load ps on the canopy, in psf"]
        parts = [num_part("pf", pf, "psf"), num_part("design uniform load", design_flat, "psf"),
                 num_part("ps", ps, "psf")]
        return {"question": packet("roof snow", memo, tables, deliverables), "parts": parts,
                "work": {"pf": pf, "cs": ps / pf}}

    # hard and expert: lower flat roof beside a taller one, joists spanning away from the step
    gamma = snow_density(pg)
    hb = pf / gamma
    step = pick(rng, 3, 14, 0.5)
    hc = step - hb
    if hc / hb < 0.3:
        return None
    lu = pick(rng, 40, 400, 5)
    w2 = pick(rng, 0.25, 0.65, 0.01)
    hd_lee = drift_height(pg, lu, w2)
    span = pick(rng, 18, 40, 1)
    s = rng.choice([2, 4, 5, 6, 8])
    lower_len = None
    governs = "leeward"
    if diff == "expert":
        lower_len = pick(rng, 15, 60, 0.5)  # m
        hd_ww = 0.75 * drift_height(pg, lower_len / FT, w2)
        if not clear_of(hd_lee, [hd_ww], 0.02):
            return None
        if hd_ww > hd_lee:
            governs = "windward"
            if hd_ww > 0.98 * hc:
                return None
            hd, w = hd_ww, 8 * hd_ww
        else:
            if not clear_of(hd_lee, [hc], 0.02) or not clear_of(4 * hd_lee**2 / hc, [8 * hc], 0.02):
                return None
            if hd_lee > hc and hd_ww > 0.98 * hc:
                return None
            hd, w = leeward_shape(hd_lee, hc)
    else:
        if hd_lee > 0.98 * hc:
            return None
        hd, w = hd_lee, 4 * hd_lee
    if w > 0.9 * span:
        return None
    pd = hd * gamma
    mmax = joist_moment(span, s, pf, pd, w) / 1000  # kip ft

    rows += [["snow density", "7.7.1: gamma = 0.13 pg + 14, not more than 30 pcf"],
             ["balanced snow", "lower roof balanced load pf (flat); its depth hb = pf / gamma; clear height hc = "
                               "roof step height minus hb; no drift where hc/hb < 0.2"],
             ["drift height", "ASCE 7-22 Eq 7.6-1: hd = 1.5 sqrt(pg^0.74 lu^0.70 W2^1.7 / gamma), hd and lu in ft, "
                              "no minimum on lu. Leeward: lu = length of the upper roof"],
             ["drift shape", "triangle on top of the balanced load, peak pd = hd gamma at the step. Leeward: width "
                             "4 hd; where hd > hc, hd = hc and width 4 hd^2/hc (with the uncapped hd), at most 8 hc"]]
    if diff == "expert":
        rows.append(["windward drift", "lu = lower roof length; height 0.75 hd, width 8 times that height (7-22). "
                                       "Use the larger of the leeward and windward heights; a windward drift is capped at hc like a leeward one"])
    tables.insert(0, basis(rows))
    memo += (f" Flat lower roof, no rain-on-snow surcharge, with a {fmt(step)} ft step up to an upper roof {fmt(lu)} ft "
             f"long (upwind). Winter wind parameter W2 = {fmt(w2)}. Lower roof joists span {fmt(span)} ft, simply "
             f"supported, perpendicular to the step, from the step wall outward, at {fmt(s)} ft centres.")
    if diff == "expert":
        memo += f" The lower roof is {fmt(lower_len)} m long in the wind direction."
    deliverables = ["the balanced lower roof snow load pf, in psf"]
    parts = [num_part("pf", pf, "psf")]
    if diff == "expert":
        deliverables.append("the clear height hc, in ft")
        parts.append(num_part("hc", hc, "ft"))
    deliverables += ["the design drift height, in ft", "the drift width, in ft"]
    parts += [num_part("drift height", hd, "ft"), num_part("drift width", w, "ft")]
    if diff == "expert":
        deliverables.pop()
        parts.pop()
        deliverables.append("the peak drift surcharge pd, in psf")
        parts.append(num_part("pd", pd, "psf"))
    deliverables.append("the maximum moment in a lower roof joist under balanced plus drift snow, in kip·ft")
    parts.append(num_part("joist moment", mmax, "kip·ft"))
    return {"question": packet("roof snow and drift at a step", memo, tables, deliverables), "parts": parts,
            "work": {"gamma": gamma, "hb": hb, "hc": hc, "hd_lee": hd_lee, "w": w, "governs": governs}}


# --- diaphragm: flexible roof diaphragm between two end shear walls

DIAPHRAGM_SOURCE = (
    "flexible diaphragm as a simple beam: v = wL/(2b), M = wL^2/8, chord force M/b; ASD 0.6W and 0.7E (ASCE 7-22 "
    "2.4); hold-down T = (v b h - k wD b^2/2)/b with k = 0.6 (wind) or 0.6 - 0.14 SDS (seismic, combo 10 with Ev = "
    "0.2 SDS D); SDPWS 2021 aspect ratios: https://www.apawood.org/designing-engineered-wood-diaphragm-systems, "
    "https://structsuite.com/guides/how-to-design-a-wood-shear-wall-sdpws-2021, "
    "https://seau.org/images/meeting/022024/seau_2024_asce_7_22_updates.pdf"
)
# illustrative supplier table, allowable ASD unit shear in plf: (label, description, seismic, wind)
DECKS = [
    ("D1", "15/32 Struct I, 8d at 6 in, unblocked", 240, 335),
    ("D2", "15/32 Struct I, 10d at 6 in, unblocked", 285, 400),
    ("D3", "15/32 Struct I, 10d at 6 in, blocked", 380, 530),
    ("D4", "19/32 Struct I, 10d at 4 in, blocked", 505, 705),
    ("D5", "19/32 Struct I, 10d at 2-1/2 in, blocked", 755, 1055),
    ("D6", "23/32 Struct I, 10d at 2 in, blocked, 3x framing", 860, 1205),
]
ASPECT = 2.0


def diaphragm(w, length, depth):
    """Unit shear at the end walls and chord force of a simple-span flexible diaphragm."""
    return w * length / (2 * depth), w * length**2 / 8 / depth


def holddown(v, b, h, wd, k, arm_t=None, arm_d=None):
    """Tension from overturning of one segment: (v b h - k wD b arm_d) / arm_t, arms default b and b/2."""
    arm_t = b if arm_t is None else arm_t
    arm_d = b / 2 if arm_d is None else arm_d
    return (v * b * h - k * wd * b * arm_d) / arm_t


@task("diaphragm_packet", "structural", DIAPHRAGM_SOURCE, DIFFICULTIES)
def diaphragm_packet(rng, diff):
    return _retry(_diaphragm, rng, diff)


def _diaphragm(rng, diff):
    si = diff in ("easy", "medium") and rng.random() < 0.4
    if si:
        length_s, depth_s = pick(rng, 12, 73, 0.5), pick(rng, 9, 36, 0.5)
        length, depth = length_s / FT, depth_s / FT
    else:
        length, depth = pick(rng, 40, 240, 2), pick(rng, 30, 120, 2)
    if not 0.8 <= length / depth <= 3:
        return None
    seismic = rng.random() < 0.5
    kind = "seismic" if seismic else "wind"
    factor = 0.7 if seismic else 0.6
    if diff == "easy":
        if si:
            w_kn = pick(rng, 1.5, 9, 0.05)
            w, wtxt = w_kn / PLF_KNM, f"{fmt(w_kn)} kN/m"
        else:
            w = pick(rng, 100, 600, 5)
            wtxt = f"{fmt(w)} plf"
    else:
        force = pick(rng, 5, 200, 0.5)  # kips, strength level
        force_text = f"{fmt(force)} kips"
        lb = force * 1000
        if diff == "expert" and rng.random() < 0.5:
            kn = pick(rng, 20, 900, 1)
            force_text, lb = f"{fmt(kn)} kN", kn / LB_KN
        w = factor * lb / length
        if not 80 <= w <= 1200:
            return None
    v, chord = diaphragm(w, length, depth)
    sds = pick(rng, 0.3, 1.5, 0.01) if seismic else None

    rows = [["diaphragm", "flexible, a simple beam spanning between the end shear walls, uniform line load w; "
                          "v = wL/(2b) at the walls, M = wL^2/8, chord force M/b (b = depth between chords)"]]
    if diff != "easy":
        rows.append(["load level", "ASCE 7-22 2.4 ASD: wind at 0.6W, seismic at 0.7E; the story force is spread "
                                   "uniformly over L"])
    tables = []
    lu, vu, fu = ("m", "kN/m", "kN") if si else ("ft", "plf", "kips")
    memo_dims = (f"{fmt(length_s if si else length)} {lu} between the end shear walls, depth "
                 f"{fmt(depth_s if si else depth)} {lu}")
    if diff == "easy":
        memo = f"Flat wood roof diaphragm, {memo_dims}. ASD {kind} line load w = {wtxt} (already factored)."
    else:
        memo = f"Flat wood roof diaphragm, {memo_dims}. Strength-level {kind} story force on the roof: {force_text}."
    v_out = v * PLF_KNM if si else v
    chord_out = chord * LB_KN if si else chord / 1000
    deliverables = [f"the diaphragm unit shear at the end walls, in {vu}", f"the chord force, in {fu}"]
    parts = [num_part("diaphragm shear", v_out, vu), num_part("chord force", chord_out, fu)]

    wall_v = None
    if diff in ("hard", "expert"):
        h = pick(rng, 8, 14, 0.5)
        segs = [pick(rng, 4, 24, 0.5) for _ in range(rng.randint(2, 4))]
        segs.append(pick(rng, 2, 0.45 * h, 0.5))
        rng.shuffle(segs)
        if not clear_of(h / ASPECT, segs, 0.02):
            return None
        counted = [b for b in segs if h / b <= ASPECT]
        if not counted:
            return None
        wall_v = w * length / 2 / sum(counted)
        # past about 870 plf no one-sided wood shear wall carries it (SDPWS 2021 Table 4.3A, 2 in. edge nailing)
        if wall_v > 850:
            return None
        rows.append(["shear walls", f"both end walls alike, height {fmt(h)} ft. Only full-height segments with h/b "
                                    f"<= {fmt(ASPECT)} count (no aspect ratio reduction then, SDPWS 2021 4.3.3); the "
                                    "wall reaction is shared by length over the counted segments"])
        tables.append(table("Table 2: end wall segments (full height)", ["segment", "length (ft)"],
                            [[f"S{i + 1}", fmt(b)] for i, b in enumerate(segs)]))
        deliverables.append("the shear wall unit shear, in plf")
        parts.append(num_part("wall shear", wall_v, "plf"))
    if diff == "expert":
        b_hd = min(counted)
        idx = segs.index(b_hd) + 1
        wd = pick(rng, 150, 600, 10)
        k = 0.6 - 0.14 * sds if seismic else 0.6
        t = holddown(wall_v, b_hd, h, wd, k)
        if t < 0.15 * wall_v * h:
            return None
        if seismic:
            rows.append(["hold-down", "ASCE 7-22 2.4.5 combo 10, 0.6D - 0.7Ev + 0.7Eh with Ev = 0.2 SDS D, so the "
                                      "resisting dead load is (0.6 - 0.14 SDS) D. Moment arm = segment length, dead "
                                      "load acts at mid-length"])
            memo += f" SDS = {fmt(sds)}."
        else:
            rows.append(["hold-down", "ASCE 7-22 2.4.1 combo 7, 0.6D + 0.6W, so 0.6 D resists. Moment arm = "
                                      "segment length, dead load acts at mid-length"])
        memo += f" Dead load on top of the wall segments {fmt(wd)} plf, including the wall."
        deliverables.append(f"the hold-down tension at segment S{idx}, in lb")
        parts.append(num_part("hold-down", t, "lb"))
    if diff != "easy":
        col = 2 if seismic else 3
        caps = [d[col] for d in DECKS]
        if v > caps[-1] or not clear_of(v, caps, 0.02):
            return None
        best = next(d for d in DECKS if d[col] >= v)
        rows.append(["diaphragm sheathing", f"lightest option in Table 1 (listed lightest first) whose {kind} "
                                            "allowable unit shear is at least v"])
        if si:
            dt = table("Table 1: diaphragm options, allowable ASD unit shear (kN/m)", ["option", "sheathing and "
                       "nailing", "seismic", "wind"], [[d[0], d[1], fmt(round(d[2] * PLF_KNM, 2)),
                                                        fmt(round(d[3] * PLF_KNM, 2))] for d in DECKS])
        else:
            dt = table("Table 1: diaphragm options, allowable ASD unit shear (plf)", ["option", "sheathing and nailing",
                       "seismic", "wind"], [[d[0], d[1], d[2], d[3]] for d in DECKS])
        tables.insert(0, dt)
        deliverables.append("the diaphragm option to use (give its label)")
        parts.append(pick_part("diaphragm option", best[0]))
    tables.insert(0, basis(rows))
    return {"question": packet("roof diaphragm and end walls", memo, tables, deliverables), "parts": parts,
            "work": {"w": w, "v": v, "wall_v": wall_v}}
