"""Electrical power packets, v4: inverse-time overcurrent relay coordination, a substation ground grid to IEEE 80 and
the voltage dip of a starting motor with the starter pick.

Each prompt carries its design basis (Table 0) with every equation, constant and pick rule, so one answer follows
from the prompt alone. Code letter, conductor and tap tables are packet tables with illustrative values.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, num_part, packet, pick_part, table

SQRT3 = math.sqrt(3)
FT = 0.3048
IN_MM = 25.4
HP_KW = 0.746


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


def _list(xs):
    return ", ".join(fmt(x) for x in xs)


# --- inverse-time overcurrent coordination, IEEE C37.112

RELAY_SOURCE = (
    "IEEE C37.112 inverse-time characteristic t = TD (A / (M^p - 1) + B) with the MI, VI and EI constants: "
    "https://www.gridapm.com/blog/ieee-c37-112-curves-explained, "
    "https://wiki.testguy.net/t/inverse-time-overcurrent-relays-and-curves-explained/64; coordination time interval "
    "0.3-0.4 s at the maximum through fault (IEEE 242): "
    "https://www.gevernova.com/electrification/sites/default/files/resources/products/support/f60/get8398.pdf; "
    "worked time multiplier example: https://wiringuru.com/time-multiplier-setting"
)
# code, name, A, B, p
CURVES = [
    ("MI", "IEEE moderately inverse", 0.0515, 0.114, 0.02), ("VI", "IEEE very inverse", 19.61, 0.491, 2.0),
    ("EI", "IEEE extremely inverse", 28.2, 0.1217, 2.0), ("SI", "IEC standard inverse", 0.14, 0.0, 0.02),
    ("LI", "IEC long-time inverse", 120.0, 0.0, 1.0),
]
CURVE = {c[0]: c[2:] for c in CURVES}
TAPS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 12]
CT_PRIMARY = [100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1600, 2000]


def curve_time(code, td, m):
    """Operating time in s at M times pickup."""
    a, b, p = CURVE[code]
    return td * (a / (m**p - 1) + b)


def pickup_tap(need):
    return next(t for t in TAPS if t >= need - 1e-9)


def _pickup(rng, load, k):
    """(CT primary, tap, primary pickup A) for a relay carrying load A with pickup at least k x load."""
    cts = [c for c in CT_PRIMARY if 1.0 <= k * load / (c / 5) <= 10 and c >= load]
    if not cts:
        return None
    ct = rng.choice(cts)
    need = k * load / (ct / 5)
    if not clear_of(need, TAPS, 0.02):
        return None
    tap = pickup_tap(need)
    return ct, tap, tap * ct / 5


@task("relay_packet", "electrical", RELAY_SOURCE, DIFFICULTIES)
def relay_packet(rng, diff):
    tries = 0
    while True:
        if tries % 2000 == 0:
            push = rng.random() < 0.5
        tries += 1
        out = _relay(rng, diff, push)
        if out:
            return out


def _relay(rng, diff, push):
    kv = rng.choice([12.47, 13.2, 13.8, 24.94])
    k = rng.choice([1.25, 1.5, 2.0]) if diff in ("hard", "expert") else 1.5
    growth = rng.choice([0.1, 0.2, 0.25]) if diff == "expert" else 0.0
    load2 = pick(rng, 60, 400, 5)
    load1 = load2 + pick(rng, 80, 600, 5)
    r2 = _pickup(rng, load2 * (1 + growth), k)
    r1 = _pickup(rng, load1 * (1 + growth), k)
    if not r1 or not r2:
        return None
    ct2, tap2, pu2 = r2
    ct1, tap1, pu1 = r1
    if pu1 < 1.3 * pu2:
        return None

    if diff in ("easy", "medium"):
        c2 = rng.choice(["MI", "VI", "EI"])
        c1 = c2
    elif diff == "hard":
        c2, c1 = rng.choice(["MI", "VI", "EI"]), rng.choice(["MI", "VI", "EI"])
    else:
        c2, c1 = rng.choice(["VI", "EI"]), rng.choice(["MI", "VI"])
    f2 = pick(rng, 1.5, 9, 0.05)
    f1 = pick(rng, max(4.0, 1.3 * f2), 25, 0.1)
    m2 = f2 * 1000 / pu2
    m12 = f2 * 1000 / pu1
    m11 = f1 * 1000 / pu1
    if not (2.5 <= m2 <= 40 and 1.8 <= m12 and m11 <= 60):
        return None
    td2 = pick(rng, 0.1, 1.0, 0.05)
    cti = rng.choice([0.25, 0.3, 0.35, 0.4])
    t2 = curve_time(c2, td2, m2)
    td1 = (t2 + cti) / curve_time(c1, 1, m12)
    work = {"pu1": pu1, "pu2": pu2, "t2": t2, "td_f2": td1, "m2": m2, "m12": m12}

    f3 = t23 = None
    if diff == "expert":
        f3 = pick(rng, 0.6, 0.75 * f2, 0.05)
        i3 = 0.866 * f3 * 1000
        m23, m13 = i3 / pu2, i3 / pu1
        if m23 < 1.8 or m13 < 1.5:
            return None
        t23 = curve_time(c2, td2, m23)
        td_f3 = (t23 + cti) / curve_time(c1, 1, m13)
        if not clear_of(td_f3, [td1], 0.03) or (td_f3 > td1) != push:
            return None
        work.update({"td_f3": td_f3, "t23": t23, "m23": m23, "m13": m13})
        td1 = max(td1, td_f3)
    if not 0.05 <= td1 <= 2.0:
        return None
    t1 = curve_time(c1, td1, m11)
    if t1 > 4:
        return None
    work.update({"td1": td1, "t1": t1})

    used = {c2, c1}
    shown = [c for c in CURVES if c[0] in used or c[0] in ("SI", "LI") or diff != "easy"]
    rows = [["method", "IEEE C37.112 inverse time: t = TD x (A / (M^p - 1) + B) in s, M = fault current / primary "
                       "pickup current; A, B, p from Table 1; TD is a plain multiplier (no /7 scaling)"],
            ["pickup", f"tap = smallest setting at least {fmt(k)} x maximum load / (CT primary / 5)"
                       + (f", maximum load including {fmt(growth * 100)}% growth" if growth else "")
                       + f"; primary pickup = tap x CT primary / 5; taps (A secondary): {_list(TAPS)}"]]
    if diff != "easy":
        rows.append(["coordination", f"R1 must operate at least CTI = {fmt(cti)} s after R2 for the maximum through "
                                     "fault F2 (both relays carry the F2 current); TD1 is the smallest value that does "
                                     "it, not rounded"])
    if diff == "expert":
        rows.append(["minimum fault", "also hold the CTI for the minimum through fault: the line-to-line fault at F3, "
                                      "current 0.866 x the F3 three-phase value; if F2 does not cover it, raise TD1 "
                                      "until F3 meets the CTI (TD1 is the larger of the two requirements)"])
    rows.append(["faults", f"three-phase symmetrical currents at {fmt(kv)} kV, the voltage of both relays"])
    tables = [basis(rows),
              table("Table 1: inverse-time constants", ["curve", "name", "A", "B", "p"],
                    [[c[0], c[1], fmt(c[2]), fmt(c[3]), fmt(c[4])] for c in shown])]

    relay_rows = [["R2", f"recloser relay at bus B2 on feeder line L1", f"{ct2}/5", fmt(load2), c2, fmt(td2)]]
    if diff != "easy":
        relay_rows.insert(0, ["R1", "feeder breaker relay at substation bus B1, feeds L1 and the B1 laterals",
                              f"{ct1}/5", fmt(load1), c1, "to be set"])
    relay_rows.append(["R3", "ground relay at B1 (residual, not part of this study)", "600/5", "-", "VI", "2"])
    tables.append(table("Table 2: relays", ["relay", "location", "CT", "maximum load A", "curve", "TD"], relay_rows))

    fault_rows = [["F1", "bus B1", fmt(f1)], ["F2", "bus B2, just beyond R2", fmt(f2)]]
    if diff == "expert":
        fault_rows.append(["F3", "end of the section protected by R2", fmt(f3)])
    fault_rows.append(["F0", "115 kV source bus (upstream of the transformer, not through R1 or R2)",
                       fmt(pick(rng, 8, 30, 0.5))])
    tables.append(table("Table 3: three-phase fault currents", ["fault", "location", "kA"], fault_rows))

    memo = (f"Radial {fmt(kv)} kV distribution feeder. Substation bus B1 feeds line L1 through breaker relay R1; a "
            "recloser with relay R2 at bus B2 protects the far section of L1. Set the time overcurrent elements.")
    if diff == "easy":
        deliverables = ["the primary pickup current of R2, in A", "the operating time of R2 for the F2 fault, in s"]
        parts = [num_part("R2 pickup", pu2, "A", 0.001), num_part("R2 time", t2, "s")]
    elif diff == "medium":
        deliverables = ["the primary pickup current of R2, in A", "the operating time of R2 for the F2 fault, in s",
                        "the time dial TD1 of R1 (dimensionless)"]
        parts = [num_part("R2 pickup", pu2, "A", 0.001), num_part("R2 time", t2, "s"), num_part("TD1", td1, "-")]
    elif diff == "hard":
        deliverables = ["the primary pickup current of R1, in A", "the operating time of R2 for the F2 fault, in s",
                        "the time dial TD1 of R1 (dimensionless)", "the operating time of R1 for the F1 fault, in s"]
        parts = [num_part("R1 pickup", pu1, "A", 0.001), num_part("R2 time", t2, "s"), num_part("TD1", td1, "-"),
                 num_part("R1 time F1", t1, "s")]
    else:
        deliverables = ["the primary pickup current of R1, in A", "the operating time of R2 for the F2 fault, in s",
                        "the operating time of R2 for the minimum (line-to-line) fault at F3, in s",
                        "the time dial TD1 of R1 (dimensionless)", "the operating time of R1 for the F1 fault, in s"]
        parts = [num_part("R1 pickup", pu1, "A", 0.001), num_part("R2 time", t2, "s"), num_part("R2 time F3", t23, "s"),
                 num_part("TD1", td1, "-"), num_part("R1 time F1", t1, "s")]
    return {"question": packet("overcurrent coordination, feeder L1", memo, tables, deliverables), "parts": parts,
            "work": work}


# --- substation ground grid, IEEE 80

GROUND_SOURCE = (
    "IEEE Std 80-2013: tolerable touch and step (1000 + 1.5 or 6 Cs rho_s) k / sqrt(ts), k 0.116 (50 kg) or 0.157 "
    "(70 kg), Cs = 1 - 0.09 (1 - rho / rho_s) / (2 hs + 0.09), Sverak grid resistance, decrement factor, mesh and step "
    "voltage with Km, Ks, Ki, Kii, Kh, n = na nb: Annex B example 1 as reproduced in "
    "https://pdfcoffee.com/ieee-std-80-2013-guide-for-safety-of-ac-substation-grounding-annex-b-sample-calculation-b1-pdf-free.html, "
    "https://ieccalc.com/content/articles/guide-earthing-grid-ieee-80, "
    "https://amperis.com/en/resources/tools/earthing-resistance-calculator"
)
# grid conductor, diameter mm. packet table
CONDUCTORS = [("2/0 AWG copper", 10.5), ("4/0 AWG copper", 13.4), ("250 kcmil copper", 14.6),
              ("70 mm^2 copper", 10.7), ("95 mm^2 copper", 12.6), ("120 mm^2 copper", 14.2)]
CONDUCTOR_IN = {"2/0 AWG copper": 0.414, "4/0 AWG copper": 0.528, "250 kcmil copper": 0.575}
# grid outlines (m) with at least three spacings that divide both sides
OUTLINES_M = [(60, 40, (10, 5, 4)), (72, 48, (12, 8, 6, 4)), (84, 56, (14, 7, 4)), (90, 60, (10, 6, 5)),
              (96, 72, (12, 8, 6, 4)), (100, 60, (10, 5, 4)), (120, 80, (10, 8, 5, 4)), (60, 60, (12, 10, 6, 5)),
              (70, 70, (10, 7, 5)), (80, 48, (8, 4)), (108, 72, (12, 9, 6, 4)), (120, 90, (15, 10, 6, 5))]
OUTLINES_FT = [(240, 160, (40, 20, 16)), (300, 200, (50, 25, 20)), (240, 180, (30, 20, 15, 12)),
               (360, 240, (40, 30, 24, 20)), (300, 300, (50, 30, 25, 20)), (320, 240, (40, 20, 16))]


def tolerable(rho, rho_s, hs, ts, kg):
    """(Cs, tolerable touch V, tolerable step V)."""
    k = 0.116 if kg == 50 else 0.157
    cs = 1 - 0.09 * (1 - rho / rho_s) / (2 * hs + 0.09)
    touch = (1000 + 1.5 * cs * rho_s) * k / math.sqrt(ts)
    step = (1000 + 6 * cs * rho_s) * k / math.sqrt(ts)
    return cs, touch, step


def sverak(rho, lt, area, h):
    return rho * (1 / lt + 1 / math.sqrt(20 * area) * (1 + 1 / (1 + h * math.sqrt(20 / area))))


def decrement(xr, tf, f=60):
    ta = xr / (2 * math.pi * f)
    return math.sqrt(1 + ta / tf * (1 - math.exp(-2 * tf / ta)))


def grid_length(lx, ly, d):
    """Total grid conductor: (ly/D + 1) runs of lx and (lx/D + 1) runs of ly."""
    return (round(ly / d) + 1) * lx + (round(lx / d) + 1) * ly


def grid_factors(lx, ly, lc, d, h, dia, rods):
    """(n, Km, Ki, Ks) for a rectangular grid, nc = nd = 1, h0 = 1 m."""
    lp = 2 * (lx + ly)
    area = lx * ly
    n = (2 * lc / lp) * math.sqrt(lp / (4 * math.sqrt(area)))
    kh = math.sqrt(1 + h)
    kii = 1.0 if rods else 1 / (2 * n) ** (2 / n)
    km = (math.log(d**2 / (16 * h * dia) + (d + 2 * h) ** 2 / (8 * d * dia) - h / (4 * dia))
          + kii / kh * math.log(8 / (math.pi * (2 * n - 1)))) / (2 * math.pi)
    ki = 0.644 + 0.148 * n
    ks = (1 / (2 * h) + 1 / (d + h) + (1 - 0.5 ** (n - 2)) / d) / math.pi
    return n, km, ki, ks


def mesh_step(rho, ig, lx, ly, d, h, dia, n_rods=0, rod=0.0):
    """(Rg, Em, Es) for a rectangular grid with n_rods rods of length rod on the perimeter."""
    lc = grid_length(lx, ly, d)
    lr = n_rods * rod
    n, km, ki, ks = grid_factors(lx, ly, lc, d, h, dia, n_rods > 0)
    lm = lc + (1.55 + 1.22 * rod / math.hypot(lx, ly)) * lr if n_rods else lc
    ls = 0.75 * lc + 0.85 * lr
    rg = sverak(rho, lc + lr, lx * ly, h)
    return rg, rho * km * ki * ig / lm, rho * ks * ki * ig / ls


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


@task("ground_packet", "electrical", GROUND_SOURCE, DIFFICULTIES)
def ground_packet(rng, diff):
    return _targeted(_ground, rng, diff, ["G1", "G2", "G3", "G4"])


def _ground(rng, diff, target):
    us = diff == "expert" and rng.random() < 0.5
    rho = pick(rng, 50, 500, 10)
    rho_s = rng.choice([2000, 2500, 3000, 5000])
    hs = rng.choice([0.08, 0.1, 0.102, 0.12, 0.15])
    ts = rng.choice([0.25, 0.3, 0.4, 0.5, 0.75, 1.0])
    kg = rng.choice([50, 70])
    cs, touch, step = tolerable(rho, rho_s, hs, ts, kg)
    work = {"cs": cs, "touch": touch, "step": step}

    rows = [["tolerable voltages", f"{kg} kg body: Etouch = (1000 + 1.5 Cs rho_s) x {fmt(0.116 if kg == 50 else 0.157)} "
                                   f"/ sqrt(ts), Estep = (1000 + 6 Cs rho_s) x {fmt(0.116 if kg == 50 else 0.157)} / "
                                   "sqrt(ts); Cs = 1 - 0.09 (1 - rho / rho_s) / (2 hs + 0.09), hs in m"]]
    site = (f"Uniform soil resistivity rho = {fmt(rho)} ohm·m. Crushed rock surface layer {fmt(hs * 1000)} mm thick, "
            f"rho_s = {fmt(rho_s)} ohm·m. Shock duration ts = {fmt(ts)} s.")
    if diff == "easy":
        memo = "Safety criteria for a new substation yard. " + site
        deliverables = ["the tolerable touch voltage, in V", "the tolerable step voltage, in V"]
        parts = [num_part("Etouch", touch, "V"), num_part("Estep", step, "V")]
        tables = [basis(rows)]
        return {"question": packet("ground grid safety criteria", memo, tables, deliverables), "parts": parts,
                "work": work}

    outline = rng.choice(OUTLINES_FT if us else OUTLINES_M)
    lx, ly, spacings = outline
    unit = FT if us else 1.0
    if diff == "expert":
        layouts = _layouts(rng, spacings, us)
        if not layouts:
            return None
        d0 = layouts[0][1]
    else:
        d0 = rng.choice(spacings)
    h_text = rng.choice([1.5, 2.0, 2.5]) if us else rng.choice([0.5, 0.6, 0.75])
    h = h_text * unit
    cond, dia_mm = rng.choice(CONDUCTORS[:3] if us else CONDUCTORS)
    dia = dia_mm / 1000
    i0 = pick(rng, 2000, 15000, 100)
    sf = pick(rng, 0.3, 0.8, 0.05)
    tf = ts
    if diff == "medium":
        df = pick(rng, 1.0, 1.15, 0.01)
        df_text = f"decrement factor Df = {fmt(df)}"
    else:
        xr = rng.choice([5, 8, 10, 12, 15, 20, 25, 30])
        df = decrement(xr, tf)
        df_text = f"X/R = {fmt(xr)} at 60 Hz, fault duration tf = {fmt(tf)} s"
    ig = df * sf * i0
    lxm, lym = lx * unit, ly * unit
    rows.append(["grid current", "IG = Df x Sf x 3I0" + ("" if diff == "medium" else
                                                       "; Df = sqrt(1 + (Ta / tf)(1 - e^(-2 tf / Ta))), Ta = X / "
                                                       "(R x 2 pi f)")])
    rows.append(["grid resistance", "Sverak: Rg = rho [1/LT + 1/sqrt(20 A) (1 + 1/(1 + h sqrt(20/A)))], LT = grid "
                                    "conductor plus rod length, A grid area, all in m; GPR = IG x Rg"])
    if diff in ("hard", "expert"):
        rows.append(["mesh voltage", "Em = rho Km Ki IG / LM; Km = (1/2pi)[ln(D^2/(16 h d) + (D + 2h)^2/(8 D d) - "
                                     "h/(4d)) + (Kii/Kh) ln(8/(pi(2n - 1)))]; Kh = sqrt(1 + h/1 m); Kii = 1 with rods "
                                     "on the perimeter, else 1/(2n)^(2/n); Ki = 0.644 + 0.148 n; n = na nb, na = 2 LC "
                                     "/ Lp, nb = sqrt(Lp / (4 sqrt A)) (nc = nd = 1, rectangle); LM = LC without rods, "
                                     "else LC + [1.55 + 1.22 Lr / sqrt(Lx^2 + Ly^2)] LR with Lr one rod length and LR all rods; D spacing, d conductor "
                                     "diameter, h depth, all in m"])
    if diff == "expert":
        rows.append(["step voltage", "Es = rho Ks Ki IG / LS, Ks = (1/pi)[1/(2h) + 1/(D + h) + (1 - 0.5^(n-2))/D], "
                                     "LS = 0.75 LC + 0.85 LR (LR = 0 without rods)"])
        rows.append(["layout", "Table 1 lists the layouts in order of cost; pick the first whose Em is at most the "
                               "tolerable touch voltage and Es at most the tolerable step voltage"])
    rows.append(["grid geometry", "conductors at spacing D both ways, edge to edge: (Ly/D + 1) runs of length Lx and "
                                  "(Lx/D + 1) runs of length Ly; LC their total length; Lp = 2(Lx + Ly)"])
    tables = [basis(rows)]

    lu = "ft" if us else "m"
    grid = (f"Rectangular grid {fmt(lx)} {lu} x {fmt(ly)} {lu}, buried h = {fmt(h_text)} {lu}, conductor {cond}"
            + (f" (diameter {fmt(CONDUCTOR_IN[cond])} in)" if us else f" (diameter {fmt(dia_mm)} mm)"))
    if us:
        dia = CONDUCTOR_IN[cond] * IN_MM / 1000
    if diff != "expert":
        grid += f", spacing D = {fmt(d0)} {lu}, no ground rods."
    else:
        grid += "; spacing and rods per Table 1."
    fault = (f"Maximum single line-to-ground fault 3I0 = {fmt(i0)} A, split factor Sf = {fmt(sf)}, {df_text}.")
    memo = "Ground grid for a new 115/13.8 kV substation. " + site + " " + grid + " " + fault
    if us:
        memo += " The IEEE 80 equations are in metres: 1 ft = 0.3048 m."

    if diff != "expert":
        rg, em, es = mesh_step(rho, ig, lxm, lym, d0 * unit, h, dia)
        gpr = ig * rg
        work.update({"ig": ig, "rg": rg, "gpr": gpr, "em": em})
        if diff == "medium":
            deliverables = ["the tolerable touch voltage, in V", "the grid resistance Rg, in ohm",
                            "the ground potential rise, in V"]
            parts = [num_part("Etouch", touch, "V"), num_part("Rg", rg, "ohm"), num_part("GPR", gpr, "V")]
        else:
            if not 0.4 < em / touch < 2.5:
                return None
            deliverables = ["the tolerable touch voltage, in V", "the grid resistance Rg, in ohm",
                            "the ground potential rise, in V", "the mesh voltage Em, in V"]
            parts = [num_part("Etouch", touch, "V"), num_part("Rg", rg, "ohm"), num_part("GPR", gpr, "V"),
                     num_part("Em", em, "V")]
        return {"question": packet("substation ground grid", memo, tables, deliverables), "parts": parts,
                "work": work}

    res = [mesh_step(rho, ig, lxm, lym, d * unit, h, dia, nr, rl * unit) for _, d, nr, rl in layouts]
    for _, em, es in res:
        if not clear_of(em, [touch], 0.03) or not clear_of(es, [step], 0.03):
            return None
    ok = [em <= touch and es <= step for _, em, es in res]
    if not any(ok):
        return None
    best = layouts[ok.index(True)][0]
    if best != target:
        return None
    rg, em, es = res[0]
    work.update({"ig": ig, "rg": rg, "em": em, "es": es, "res": res, "best": best})
    rod_unit = "ft" if us else "m"
    tables.append(table("Table 1: candidate layouts, in order of cost", ["layout", f"spacing D {lu}",
                                                                         "perimeter rods", f"rod length {rod_unit}"],
                        [[n, fmt(d), nr or "none", fmt(rl) if nr else "-"] for n, d, nr, rl in layouts]))
    deliverables = ["the tolerable touch voltage, in V", "the grid current IG, in A",
                    "the grid resistance Rg of layout G1, in ohm", "the mesh voltage Em of layout G1, in V",
                    "the step voltage Es of layout G1, in V", "the layout to build (give its designation)"]
    parts = [num_part("Etouch", touch, "V"), num_part("IG", ig, "A"), num_part("Rg", rg, "ohm"),
             num_part("Em", em, "V"), num_part("Es", es, "V"), pick_part("layout", best)]
    return {"question": packet("substation ground grid", memo, tables, deliverables), "parts": parts, "work": work}


def _layouts(rng, spacings, us):
    """Four layouts, coarse to fine: (name, D, rods, rod length)."""
    ds = sorted(spacings, reverse=True)
    if len(ds) < 3:
        return None
    rod = rng.choice([10, 15, 20]) if us else rng.choice([3, 4, 6])
    plan = [(ds[0], 0), (ds[0], rng.choice([8, 12, 16])), (ds[1], rng.choice([12, 16, 20])),
            (ds[2], rng.choice([16, 20, 24]))]
    return [(f"G{k + 1}", d, nr, rod if nr else 0) for k, (d, nr) in enumerate(plan)]


# --- motor starting voltage dip

MOTOR_SOURCE = (
    "Locked-rotor kVA from the NEMA code letter (kVA per hp, NEC 430.7(B) ranges, packet table of mid-range values): "
    "https://engineeringtoolbox.com/locked-rotor-code-d_917.html; voltage dip by impedance division, dip = S_start / "
    "(S_start + S_sc) for a fixed impedance and S_drawn / S_sc for a current-limited soft starter, autotransformer "
    "line kVA tap^2 and torque by voltage squared: "
    "https://siliconwit.com/learn/electrical-power-machines/motor-starting-protection"
)
# code letter, kVA/hp range, design value used here (approximate mid-range). packet table
CODE_LETTERS = [("E", "4.5-4.99", 4.7), ("F", "5.0-5.59", 5.3), ("G", "5.6-6.29", 5.9), ("H", "6.3-7.09", 6.7),
                ("J", "7.1-7.99", 7.5), ("K", "8.0-8.99", 8.5), ("L", "9.0-9.99", 9.5), ("M", "10.0-11.19", 10.6)]
CODE = {c[0]: c[2] for c in CODE_LETTERS}
# 460 V three-phase full-load amps by hp, NEC 430.250 style
FLA_460 = {50: 65, 60: 77, 75: 96, 100: 124, 125: 156, 150: 180, 200: 240, 250: 302, 300: 361, 350: 414, 400: 477,
           500: 590}
XFMR = [500, 750, 1000, 1500, 2000, 2500]


def series_ssc(*sscs):
    """Short-circuit kVA of elements in series, impedance magnitudes added."""
    return 1 / sum(1 / s for s in sscs)


def dip_impedance(s_start, ssc):
    return s_start / (s_start + ssc)


def dip_current(s_drawn, ssc):
    return s_drawn / ssc


def starter_results(s_lr, fla, v, ssc, methods):
    """(dip, torque fraction) per method; torque as a fraction of full-voltage locked-rotor torque."""
    i_lr = s_lr * 1000 / (SQRT3 * v)
    out = []
    for m in methods:
        if m["kind"] == "soft":
            i = m["limit"] * fla
            dip = dip_current(SQRT3 * v * i / 1000, ssc)
            tq = (i / i_lr) ** 2
        else:
            tap = m["tap"]
            dip = dip_impedance(tap**2 * s_lr, ssc)
            tq = (tap * (1 - dip)) ** 2
        out.append((dip, tq))
    return out


@task("motor_start_packet", "electrical", MOTOR_SOURCE, DIFFICULTIES)
def motor_start_packet(rng, diff):
    codes = {"hard": ["ATL", "AT80", "SS", "AT65", "AT50"], "expert": ["ATL", "AT80", "SS", "AT65"]}
    return _targeted(_motor, rng, diff, codes.get(diff, [None]))


def _motor(rng, diff, target):
    v = 480
    hp = rng.choice(list(FLA_460))
    fla = FLA_460[hp]
    letter = rng.choice([c[0] for c in CODE_LETTERS[1:-1]])
    kw = round(hp * HP_KW, 1) if diff == "expert" else None
    s_lr = (kw / HP_KW if kw else hp) * CODE[letter]
    kva = rng.choice(XFMR)
    z = pick(rng, 4.5, 6.5, 0.25) if diff != "easy" else rng.choice([5.0, 5.5, 5.75, 6.0])
    s_t = kva * 100 / z
    if diff == "easy":
        ssc, s_u = s_t, None
    else:
        s_u = pick(rng, 50, 500, 10) * 1000
        ssc = series_ssc(s_u, s_t)
    cable = None
    if diff == "expert":
        length = pick(rng, 50, 400, 10)
        zc = rng.choice([0.025, 0.031, 0.038, 0.045, 0.052])
        sets = 1 if fla < 200 else 2
        zc_total = zc * length / 1000 / sets
        s_c = v**2 / (1000 * zc_total)
        ssc = series_ssc(s_u, s_t, s_c)
        cable = (length, zc, sets)
    atl = dip_impedance(s_lr, ssc)
    if not 0.05 <= atl <= 0.4:
        return None
    work = {"s_lr": s_lr, "ssc": ssc, "atl": atl}

    rows = [["locked-rotor kVA", "S_LR = hp x design kVA/hp of the code letter (Table 1)"
                                 + ("; hp = kW / 0.746" if kw else "")],
            ["source", "every element as a short-circuit kVA: utility as given"
                       + ("" if diff == "easy" else " (MVA x 1000)") + ", transformer kVA x 100 / %Z"
                       + (", cable V^2 / (1000 Zc) with V = 480 V and Zc the ohms per phase of the run (sets in "
                          "parallel divide it)" if cable else "")
                       + "; in series 1/S_sc = sum of 1/S (impedance magnitudes added)"
                       + ("; the utility source is infinite here" if diff == "easy" else "")],
            ["dip", "across the line and autotransformer: fixed impedance, dip = S' / (S' + S_sc), S' = tap^2 x S_LR "
                    "(tap 1 across the line); soft starter: fixed current, dip = S_drawn / S_sc, S_drawn = 1.732 x "
                    "480 V x limit x FLA / 1000; dip in % of nominal voltage"]]
    if diff == "expert":
        rows.append(["torque", "fraction of full-voltage locked-rotor torque: autotransformer and across the line "
                               "(tap x (1 - dip))^2; soft starter (limit x FLA / I_LR)^2, I_LR = S_LR x 1000 / "
                               "(1.732 x 480 V)"])
    where = "motor terminals" if cable else "480 V bus"
    lim = rng.choice([10, 12, 15])
    tq_min = rng.choice([0.25, 0.3, 0.35, 0.4]) if diff == "expert" else None

    methods = None
    if diff in ("hard", "expert"):
        soft = rng.choice([3.0, 3.5, 4.0])
        methods = [{"code": "ATL", "name": "across the line", "kind": "imp", "tap": 1.0},
                   {"code": "AT80", "name": "autotransformer, 80% tap", "kind": "imp", "tap": 0.8},
                   {"code": "SS", "name": f"soft starter, current limit {fmt(soft)} x FLA", "kind": "soft",
                    "limit": soft},
                   {"code": "AT65", "name": "autotransformer, 65% tap", "kind": "imp", "tap": 0.65},
                   {"code": "AT50", "name": "autotransformer, 50% tap", "kind": "imp", "tap": 0.5}]
        res = starter_results(s_lr, fla, v, ssc, methods)
        for dip, tq in res:
            if not clear_of(dip * 100, [lim], 0.03) or (tq_min and not clear_of(tq, [tq_min], 0.03)):
                return None
        ok = [dip * 100 <= lim and (tq_min is None or tq >= tq_min) for dip, tq in res]
        if not any(ok):
            return None
        j = ok.index(True)
        if methods[j]["code"] != target:
            return None
        work.update({"res": res, "pick": methods[j]["code"]})
        rule = f"first method in Table 3 order with dip at most {fmt(lim)}%"
        if tq_min:
            rule += f" and torque fraction at least {fmt(tq_min)}"
        rows.append(["starter", rule])

    tables = [basis(rows), table("Table 1: locked-rotor code letters (packet table)",
                                 ["code letter", "kVA/hp range", "design kVA/hp"],
                                 [[c[0], c[1], fmt(c[2])] for c in CODE_LETTERS])]
    rating = f"{fmt(kw)} kW" if kw else f"{hp} hp"
    motor_rows = [["P-101", rating, letter, fmt(fla), "to be started"]]
    other = rng.choice([h for h in FLA_460 if h != hp])
    motor_rows.append(["P-102", f"{other} hp", rng.choice("FGHJK"), fmt(FLA_460[other]), "running, not started"])
    tables.append(table("Table 2: motors on the 480 V bus", ["motor", "rating", "code letter", "FLA A", "status"],
                        motor_rows))
    if methods:
        tables.append(table("Table 3: starting methods, in order of preference", ["code", "method"],
                            [[m["code"], m["name"]] for m in methods]))

    src = "infinite utility source" if diff == "easy" else f"utility short-circuit capacity {fmt(s_u / 1000)} MVA"
    memo = (f"Starting study for pump motor P-101 on a 480 V bus fed by a {kva} kVA, {fmt(z)}% impedance transformer "
            f"({src}). Ignore the running load on the bus.")
    if cable:
        memo += (f" The motor is {fmt(cable[0])} ft from the bus, {cable[2]} parallel set{'s' if cable[2] > 1 else ''} "
                 f"with impedance {fmt(cable[1])} ohm per 1000 ft per set.")
    deliverables = ["the locked-rotor kVA of P-101, in kVA"]
    parts = [num_part("S_LR", s_lr, "kVA")]
    if diff != "easy":
        deliverables.append(f"the short-circuit kVA at the {where}, in kVA")
        parts.append(num_part("S_sc", ssc, "kVA"))
    deliverables.append(f"the voltage dip at the {where} for an across-the-line start, in %")
    parts.append(num_part("ATL dip", atl * 100, "%"))
    if diff in ("hard", "expert"):
        deliverables.append("the starting method (give its code from Table 3)")
        parts.append(pick_part("method", methods[j]["code"]))
    if diff == "expert":
        dip, tq = res[j]
        deliverables += ["the voltage dip with that method, in %",
                         "the starting torque with that method, as a fraction of full-voltage locked-rotor torque"]
        parts += [num_part("dip", dip * 100, "%"), num_part("torque", tq, "-")]
    return {"question": packet("motor starting, P-101", memo, tables, deliverables), "parts": parts, "work": work}
