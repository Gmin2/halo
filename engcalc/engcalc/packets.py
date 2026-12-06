"""Project packets: a short memo plus tables, a few rows that do not apply, and 2-3 linked deliverables.

Every deliverable is a number or a label picked from a packet table, graded part by part.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task

SQRT3 = math.sqrt(3)
G = 9.81
BTU_PER_KW = 3412.14
FT = 0.3048


def table(title, header, rows):
    lines = [title, "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def packet(title, memo, tables, deliverables):
    body = [f"PROJECT PACKET: {title}", "", "Memo: " + memo]
    for t in tables:
        body += ["", t]
    body += ["", "Deliverables:"] + [f"{i}. {d}" for i, d in enumerate(deliverables, 1)]
    return "\n".join(body)


def num_part(label, answer, unit, rtol=0.01):
    return {"label": label, "kind": "num", "answer": answer, "unit": unit, "rtol": rtol}


def pick_part(label, answer, unit=""):
    return {"label": label, "kind": "pick", "answer": answer, "unit": unit, "rtol": 0.0}


def clear_of(x, edges, margin):
    """True when x is not within margin (relative) of any edge, so a 1% slip cannot flip a table pick."""
    return all(abs(x - e) > margin * e for e in edges)


# --- electrical: feeder for a distribution board

FEEDER_SOURCE = (
    "125% of continuous plus 100% of non-continuous load (NEC 215.2(A)(1)); three-phase I = S / (sqrt3 V); "
    "voltage drop VD = sqrt3 I R L (resistance only): https://en.wikipedia.org/wiki/Voltage_drop, "
    "IEC 60364-5-52 style ampacity and correction factors"
)
# mm^2: (ampacity A, resistance ohm/km at 90 C), 3-core copper XLPE in free air, packet supplier table
CABLES = [
    (16, 100, 1.47), (25, 127, 0.927), (35, 158, 0.668), (50, 192, 0.494), (70, 246, 0.342), (95, 298, 0.247),
    (120, 346, 0.196), (150, 399, 0.159), (185, 456, 0.127), (240, 538, 0.0976), (300, 621, 0.0778),
]
LOADS = [
    ("LED lighting", "light", 0.95, True), ("General receptacles", "kva", 0.9, False),
    ("Server racks", "kva", 0.95, True), ("Chilled water pump", "motor", 0.85, True),
    ("AHU supply fan", "motor", 0.86, True), ("Kitchen equipment", "kw", 0.95, False),
    ("Lift motor", "motor", 0.8, False), ("Battery charger", "kva", 0.92, True),
    ("Exhaust fans", "motor", 0.82, True), ("Workshop machines", "kw", 0.85, False),
    ("Heat trace", "kw", 1.0, True), ("EV chargers", "kva", 0.98, True),
]
AMBIENT = [(30, 1.0), (35, 0.96), (40, 0.91), (45, 0.87), (50, 0.82)]
GROUPING = [(1, 1.0), (2, 0.88), (3, 0.82), (4, 0.77), (6, 0.73)]


def load_pq(kind, rating, pf, eff):
    p = rating * pf if kind == "kva" else rating / eff if kind == "motor" else rating
    return p, p * math.tan(math.acos(pf))


@task("feeder_packet", "electrical", FEEDER_SOURCE, DIFFICULTIES)
def feeder_packet(rng, diff):
    gen = _feeder_expert if diff == "expert" else _feeder
    while True:
        out = gen(rng, diff)
        if out:
            return out


def _feeder(rng, diff):
    v = rng.choice([400, 415])
    n_loads = {"easy": 3, "medium": 5, "hard": 6}[diff]
    chosen = rng.sample(LOADS, n_loads)
    rows, p_tot, q_tot = [], 0.0, 0.0
    for name, kind, pf, cont in chosen:
        if diff == "easy" and kind != "light":
            kind = "kw"
        rating = pick(rng, 5, 60, 0.5)
        eff = pick(rng, 0.88, 0.95, 0.01) if kind == "motor" else 1.0
        rating_text = {
            "light": f"{fmt(rating)} kW", "kw": f"{fmt(rating)} kW", "kva": f"{fmt(rating)} kVA",
            "motor": f"{fmt(rating)} kW shaft output, efficiency {fmt(eff)}",
        }[kind]
        p, q = load_pq(kind, rating, pf, eff)
        k = 1.25 if cont else 1.0
        p_tot += k * p
        q_tot += k * q
        rows.append([name, rating_text, fmt(pf), "yes" if cont else "no", "on this feeder"])
    extra = {"easy": 0, "medium": 1, "hard": 2}[diff]
    for name, status in rng.sample(
        [("Spare way", "spare, not connected"), ("Old compressor", "removed, disconnect only"),
         ("Car park lighting", "on board DB-2, not on this feeder"), ("Future tenant fit-out", "spare, not connected")], extra
    ):
        rows.append([name, f"{fmt(pick(rng, 10, 40, 0.5))} kW", "0.9", "yes", status])
    rng.shuffle(rows)
    current = math.hypot(p_tot, q_tot) * 1000 / (SQRT3 * v)
    if not 40 <= current <= 520:
        return None

    tables = [table("Table 1: load schedule for board DB-1", ["load", "rating", "power factor", "continuous", "status"], rows)]
    need = current
    memo = (
        f"Size the new feeder to distribution board DB-1, {v} V three phase. Design current is 125% of the "
        "continuous load plus 100% of the non-continuous load, adding loads as complex power (P and Q). Count only "
        "loads on this feeder."
    )
    if diff == "hard":
        amb, ka = rng.choice(AMBIENT[1:])
        ng, kg = rng.choice(GROUPING[1:])
        need = current / (ka * kg)
        memo += (
            f" The cable runs on a tray with {ng} circuits in total at {amb} °C ambient; divide the design current "
            "by the product of the correction factors before reading the cable table."
        )
        tables.append(table("Table 3: correction factors", ["ambient °C", "factor"], [[a, fmt(f)] for a, f in AMBIENT]))
        tables.append(table("Table 4: grouping factors", ["circuits on tray", "factor"], [[n, fmt(f)] for n, f in GROUPING]))
    if need > CABLES[-1][1] or not clear_of(need, [c[1] for c in CABLES], 0.02):
        return None
    size, amp, r = next(c for c in CABLES if c[1] >= need)
    tables.insert(1, table("Table 2: cable data", ["size mm^2", "ampacity A", "resistance ohm/km"],
                           [[s, a, fmt(rr)] for s, a, rr in CABLES]))

    carries = "whose corrected ampacity carries it" if diff == "hard" else "that carries it"
    deliverables = ["the design current of the feeder, in A", f"the smallest cable size from Table 2 {carries}, in mm^2"]
    parts = [num_part("design current", current, "A"), num_part("cable size", float(size), "mm^2", 0.001)]
    if diff != "easy":
        if diff == "hard":
            segs = [pick(rng, 20, 120, 1), pick(rng, 5, 30, 1), pick(rng, 30, 200, 5)]
            length = segs[0] + segs[1] + segs[2] * FT
            memo += (
                f" Route: {fmt(segs[0])} m of tray, a {fmt(segs[1])} m riser, then {fmt(segs[2])} ft of conduit "
                "inside the existing building."
            )
        else:
            length = pick(rng, 30, 200, 5)
            memo += f" Route length {fmt(length)} m."
        vd = SQRT3 * current * r * length / 1000 / v * 100
        # nobody installs a feeder with more than 5% drop, so keep the cases a designer would actually see
        if vd > 5:
            return None
        deliverables.append("the voltage drop at the design current on that cable, as a percentage of line voltage "
                            "(use VD = sqrt3 I R L, resistance only)")
        parts.append(num_part("voltage drop", vd, "%"))
    return {"question": packet("feeder to DB-1", memo, tables, deliverables), "parts": parts, "work": {"need": need}}


# --- civil: storm drain by the rational method

STORM_SOURCE = (
    "Rational method Q = C i A / 360 (SI, i mm/h, A ha), composite C by area weighting, time of concentration as "
    "overland plus travel time, full-flow Manning capacity of a circular pipe: FHWA HEC-22 Urban Drainage Design "
    "Manual, https://en.wikipedia.org/wiki/Rational_method"
)
SURFACES = [
    ("Roofs", 0.95), ("Asphalt parking", 0.9), ("Concrete walks", 0.85), ("Gravel yard", 0.6),
    ("Lawn, flat", 0.2), ("Landscaped beds", 0.25), ("Playing field", 0.3), ("Wooded strip", 0.15),
]
DURATIONS = [5, 10, 15, 20, 30, 45, 60]
PERIODS = [2, 10, 25, 100]
PIPES = [225, 300, 375, 450, 525, 600, 675, 750, 900, 1050, 1200]


def idf_table(rng):
    b = pick(rng, 5, 15, 0.5)
    c = pick(rng, 0.7, 0.9, 0.01)
    base = pick(rng, 400, 1000, 10)
    return {d: [round(base * (1 + 0.45 * math.log(rp / 2)) / (d + b) ** c, 1) for rp in PERIODS] for d in DURATIONS}


def interp(table_rows, t, col):
    keys = sorted(table_rows)
    for lo, hi in zip(keys, keys[1:]):
        if lo <= t <= hi:
            a, b = table_rows[lo][col], table_rows[hi][col]
            return a + (b - a) * (t - lo) / (hi - lo)
    raise ValueError(t)


def pipe_capacity(d_mm, n, s):
    d = d_mm / 1000
    return 1 / n * (math.pi * d * d / 4) * (d / 4) ** (2 / 3) * math.sqrt(s)


@task("storm_packet", "civil", STORM_SOURCE, DIFFICULTIES)
def storm_packet(rng, diff):
    gen = _storm_expert if diff == "expert" else _storm
    while True:
        out = gen(rng, diff)
        if out:
            return out


def _storm(rng, diff):
    idf = idf_table(rng)
    rp = rng.choice(PERIODS[1:3])
    col = PERIODS.index(rp)
    n_surf = {"easy": 3, "medium": 4, "hard": 5}[diff]
    rows, ca, area = [], 0.0, 0.0
    hi = rng.choice([0.5, 1, 2, 3])
    for name, c in rng.sample(SURFACES, n_surf):
        a = pick(rng, 0.05, hi, 0.05)
        area += a
        ca += c * a
        if diff == "hard" and rng.random() < 0.4:
            rows.append([name, f"{fmt(round(a * 10000))} m^2", fmt(c), "to inlet A"])
        else:
            rows.append([name, f"{fmt(a)} ha", fmt(c), "to inlet A"])
    if diff == "hard":
        name, c = rng.choice([s for s in SURFACES if s[0] not in {r[0] for r in rows}])
        rows.append([name, f"{fmt(pick(rng, 0.5, 4, 0.05))} ha", fmt(c), "drains to the neighbouring basin"])
    rng.shuffle(rows)
    cbar = ca / area

    if diff == "easy":
        tc = float(rng.choice(DURATIONS[1:]))
        tc_text = f"The time of concentration is {fmt(tc)} minutes."
    else:
        t0 = pick(rng, 5, 15, 0.5)
        length = pick(rng, 100, 900, 10)
        vel = pick(rng, 0.6, 2.0, 0.1)
        tc = t0 + length / vel / 60
        if tc > 58:
            return None
        tc_text = (
            f"Time of concentration is {fmt(t0)} minutes of overland flow plus travel along {fmt(length)} m of "
            f"gutter and pipe at {fmt(vel)} m/s. Interpolate the IDF table linearly between durations."
        )
    i = interp(idf, tc, col)
    q = cbar * i * area / 360

    tables = [
        table("Table 1: catchment surfaces", ["surface", "area", "runoff coefficient C", "drains"], rows),
        table("Table 2: rainfall intensity (mm/h)", ["duration min"] + [f"{p}-year" for p in PERIODS],
              [[d] + [fmt(x) for x in idf[d]] for d in DURATIONS]),
    ]
    memo = (
        f"Check the outlet pipe for inlet A by the rational method, Q = C i A / 360 with Q in m^3/s, i in mm/h and A "
        f"in ha. Design storm: {rp}-year. Use the area-weighted runoff coefficient. {tc_text}"
    )
    deliverables = ["the composite runoff coefficient", "the peak flow at inlet A, in m^3/s"]
    parts = [num_part("composite C", cbar, "-"), num_part("peak flow", q, "m^3/s")]
    if diff != "easy":
        n = rng.choice([0.012, 0.013, 0.015])
        inv = rng.choice([100, 150, 200, 250, 300, 400, 500])
        s = round(100 / inv, 3) / 100 if diff == "hard" else 1 / inv
        caps = [pipe_capacity(d, n, s) for d in PIPES]
        if q > caps[-1] or not clear_of(q, caps, 0.02):
            return None
        d = next(dd for dd, c in zip(PIPES, caps) if c >= q)
        if pipe_capacity(d, n, s) / (math.pi * (d / 1000) ** 2 / 4) < 0.9:
            return None
        slope = f"{fmt(round(100 / inv, 3))} %" if diff == "hard" else f"1 in {inv}"
        memo += (
            f" The pipe is laid at {slope} with Manning n = {fmt(n)} and must carry the peak flow flowing full. "
            f"Standard diameters (mm): {', '.join(map(str, PIPES))}."
        )
        deliverables.append("the smallest standard pipe diameter whose full-flow capacity is at least the peak flow, in mm")
        parts.append(num_part("pipe diameter", float(d), "mm", 0.001))
    return {"question": packet("outlet pipe for inlet A", memo, tables, deliverables), "parts": parts,
            "work": {"tc": tc, "i": i}}


# --- structural: steel floor beam

BEAM_SOURCE = (
    "LRFD combinations 1.4D and 1.2D + 1.6L (ASCE 7 2.3), Mu = wu L^2 / 8, phi Mn = 0.9 Fy Zx for a compact, "
    "fully braced section (AISC 360 F2), live-load deflection 5 w L^4 / (384 E I) against L/360: "
    "https://en.wikipedia.org/wiki/Load_and_resistance_factor_design"
)
# designation: (mass kg/m, Zx 10^3 mm^3, Ix 10^6 mm^4)
SECTIONS = [
    ("W310x39", 39, 610, 85.1), ("W360x45", 45, 778, 121), ("W410x46", 46, 885, 156), ("W360x51", 51, 899, 142),
    ("W460x52", 52, 1100, 212), ("W410x54", 54, 1060, 186), ("W460x60", 60, 1290, 255), ("W530x66", 66, 1560, 351),
    ("W530x74", 74, 1810, 410), ("W610x82", 82, 2210, 562), ("W610x101", 101, 2900, 764),
]
USES = [("Office", 2.4), ("Corridor above ground floor", 3.8), ("Light storage", 6.0), ("Assembly, fixed seats", 2.9),
        ("Plant room", 7.5), ("Classroom", 1.9)]


@task("floor_beam_packet", "structural", BEAM_SOURCE, DIFFICULTIES)
def floor_beam_packet(rng, diff):
    gen = _beam_expert if diff == "expert" else _beam
    while True:
        out = gen(rng, diff)
        if out:
            return out


def _beam(rng, diff):
    span = pick(rng, 5, 12, 0.1)
    trib = pick(rng, 2, 4.5, 0.25)
    use, live = rng.choice(USES)
    fy = rng.choice([345, 350])
    self_wt = pick(rng, 0.4, 1.0, 0.05)
    if diff == "easy":
        dead_kpa = pick(rng, 3, 6, 0.1)
        dead_text = f"superimposed and slab dead load {fmt(dead_kpa)} kPa in total"
        dead_rows = []
    else:
        slab = pick(rng, 100, 200, 10)
        comps = [("Concrete slab on metal deck", f"{fmt(slab)} mm at 24 kN/m^3", slab / 1000 * 24),
                 ("Floor finishes", None, pick(rng, 0.5, 1.5, 0.1)),
                 ("Services and ceiling", None, pick(rng, 0.3, 1.0, 0.1))]
        dead_kpa = sum(c[2] for c in comps)
        dead_rows = [[c[0], c[1] or f"{fmt(c[2])} kPa"] for c in comps]
        dead_text = "dead loads as listed in Table 1"
    # ASCE 7-22 4.3.2 treats the partition allowance as live load
    partition = pick(rng, 0.75, 1.25, 0.05) if diff == "hard" else 0.0
    wd = dead_kpa * trib + self_wt
    wl = (live + partition) * trib
    wu = max(1.4 * wd, 1.2 * wd + 1.6 * wl)
    mu = wu * span**2 / 8

    memo = (
        f"Simply supported steel floor beam spanning {fmt(span)} m, beams at {fmt(trib)} m centres, floor use: {use}. "
        f"Dead load: {dead_text}, plus beam self-weight {fmt(self_wt)} kN/m. Live load from the basis-of-design "
        "table for that use. Factored load is the larger of 1.4D and 1.2D + 1.6L."
    )
    if partition:
        memo += f" Add a partition allowance of {fmt(partition)} kPa, which counts as live load (ASCE 7-22 4.3.2)."
    tables = []
    if dead_rows:
        tables.append(table("Table 1: dead loads", ["item", "value"], dead_rows))
    tables.append(table("Table 2: basis of design live loads", ["floor use", "live load kPa"], [[u, fmt(x)] for u, x in USES]))
    deliverables = ["the factored line load on the beam, in kN/m", "the factored maximum moment, in kN·m"]
    parts = [num_part("factored load", wu, "kN/m"), num_part("factored moment", mu, "kN·m")]
    if diff != "easy":
        shown = sorted(rng.sample(SECTIONS, 7), key=lambda s: s[2])
        cap = [0.9 * fy * z / 1000 for _, _, z, _ in shown]  # kN m
        ok = [c >= mu for c in cap]
        edges = list(cap)
        check = "strength"
        if diff == "hard":
            # 5 w L^4 / (384 E I) <= L / 360, w in N/mm, L in mm, E in MPa, I back in 10^6 mm^4
            ireq = max(5 * wl * (span * 1e3) ** 3 * 360 / (384 * 200e3) / 1e6,
                       5 * (wd + wl) * (span * 1e3) ** 3 * 240 / (384 * 200e3) / 1e6)
            ok = [o and s[3] >= ireq for o, s in zip(ok, shown)]
            if not clear_of(ireq, [s[3] for s in shown], 0.02):
                return None
            check = ("strength, live-load deflection no more than span/360 and dead plus live deflection no more "
                     "than span/240 (E = 200 GPa, unfactored loads)")
        if not any(ok) or not clear_of(mu, edges, 0.02):
            return None
        best = min((s for s, o in zip(shown, ok) if o), key=lambda s: s[1])
        memo += (
            f" Steel Fy = {fy} MPa. Treat the beam as compact and fully braced, so phi Mn = 0.9 Fy Zx. "
            f"Pick the lightest section in Table 3 that satisfies {check}."
        )
        tables.append(table("Table 3: available sections", ["section", "mass kg/m", "Zx 10^3 mm^3", "Ix 10^6 mm^4"],
                            [[s[0], s[1], s[2], fmt(s[3])] for s in shown]))
        deliverables.append("the lightest adequate section from Table 3 (give its designation)")
        parts.append(pick_part("section", best[0]))
    return {"question": packet("floor beam check", memo, tables, deliverables), "parts": parts,
            "work": {"wd": wd, "wl": wl}}


# --- mechanical: chilled water pump for an index circuit

PUMP_SOURCE = (
    "Water flow from Q = m cp dT, Darcy-Weisbach head loss with the Swamee-Jain friction factor plus minor losses "
    "K v^2 / 2g, pump shaft power rho g Q H / eta: https://en.wikipedia.org/wiki/Darcy%E2%80%93Weisbach_equation, "
    "https://en.wikipedia.org/wiki/Darcy_friction_factor_formulae"
)
COOLED = ["CRAH unit 1", "CRAH unit 2", "AHU-1 cooling coil", "AHU-2 cooling coil", "Fan coil bank, level 2",
          "Process cooler", "UPS room cooler", "Lab chiller load"]
PIPE_ID = [52.5, 62.7, 77.9, 102.3, 128.2, 154.1, 202.7]
RHO, CP, NU, EPS = 998.0, 4.19, 1.3e-6, 0.045


def swamee_jain(re, d):
    return 0.25 / math.log10(EPS / 1000 / (3.7 * d) + 5.74 / re**0.9) ** 2


@task("pump_packet", "mechanical", PUMP_SOURCE, DIFFICULTIES)
def pump_packet(rng, diff):
    gen = _pump_expert if diff == "expert" else _pump
    while True:
        out = gen(rng, diff)
        if out:
            return out


def _pump(rng, diff):
    n_loads = {"easy": 2, "medium": 4, "hard": 5}[diff]
    rows, kw = [], 0.0
    for name in rng.sample(COOLED, n_loads):
        x = pick(rng, 20, 250, 5)
        kw += x
        if diff == "hard" and rng.random() < 0.4:
            rows.append([name, f"{fmt(round(x * BTU_PER_KW))} BTU/h", "duty"])
        else:
            rows.append([name, f"{fmt(x)} kW", "duty"])
    if diff == "hard":
        name = rng.choice([c for c in COOLED if c not in {r[0] for r in rows}])
        rows.append([name, f"{fmt(pick(rng, 50, 200, 5))} kW", "standby, not counted"])
    rng.shuffle(rows)
    dt = pick(rng, 5, 8, 0.5)
    flow = kw / (RHO * CP * dt)  # m^3/s

    n_seg = {"easy": 1, "medium": 3, "hard": 4}[diff]
    segs, friction, minor = [], 0.0, 0.0
    for k in range(n_seg):
        d_mm = rng.choice(PIPE_ID)
        d = d_mm / 1000
        v = flow / (math.pi * d * d / 4)
        if not 0.6 <= v <= 3.0:
            return None
        length = pick(rng, 10, 150, 1)
        kk = 0.0 if diff == "easy" else pick(rng, 1, 12, 0.5)
        f = swamee_jain(v * d / NU, d)
        friction += f * length / d * v * v / (2 * G)
        minor += kk * v * v / (2 * G)
        segs.append([f"S{k + 1}", fmt(length), fmt(d_mm), fmt(kk)])
    head = friction + minor
    equip = []
    if True:
        for name in ("Chiller evaporator", "Index coil and control valve")[: 1 + (diff == "hard")]:
            kpa = pick(rng, 20, 80, 1)
            equip.append([name, f"{fmt(kpa)} kPa"])
            head += kpa * 1000 / (RHO * G)
    if diff == "hard":
        head += 0.1 * friction

    memo = (
        f"Size the secondary chilled water pump. Supply and return differ by {fmt(dt)} K; water density {fmt(RHO)} "
        f"kg/m^3, cp {fmt(CP)} kJ/(kg·K), kinematic viscosity {NU * 1e6:g} × 10^-6 m^2/s, pipe roughness "
        f"{fmt(EPS)} mm. The whole flow passes through every segment of the index circuit in Table 2. Use "
        "Darcy-Weisbach with the Swamee-Jain friction factor, plus minor losses K v^2/2g, g = 9.81 m/s^2."
    )
    if diff == "hard":
        memo += " Add 10% to the pipe friction loss (not to minor or equipment losses) for ageing."
    tables = [
        table("Table 1: cooling loads", ["equipment", "load", "status"], rows),
        table("Table 2: index circuit", ["segment", "length m", "inside diameter mm", "sum of fitting K"], segs),
    ]
    if equip:
        tables.append(table("Table 3: equipment pressure drops", ["item", "pressure drop"], equip))
    deliverables = ["the design water flow, in L/s", "the pump head, in m of water"]
    parts = [num_part("flow", flow * 1000, "L/s"), num_part("pump head", head, "m")]
    if diff != "easy":
        eta = pick(rng, 0.6, 0.8, 0.01)
        memo += f" Pump efficiency {fmt(eta)}."
        deliverables.append("the pump shaft power, in kW")
        parts.append(num_part("shaft power", RHO * G * flow * head / eta / 1000, "kW"))
    return {"question": packet("chilled water pump", memo, tables, deliverables), "parts": parts,
            "work": {"kw": kw, "friction": friction}}


# --- expert tier: the rules come as clauses in a design basis, values in mixed units, 4 linked deliverables, and
# at least one check that can fail and push the pick to a bigger size

HP_KW = 0.745700
PSF_KPA = 0.0478803
ACRE_HA = 0.404686
PSI_KPA = 6.894757
TON_KW = 3.516853


def basis(rows):
    return table("Table 0: design basis", ["item", "rule"], rows)


def interp_rows(rows, x):
    """Linear interpolation on (x, y...) rows sorted by x."""
    for lo, hi in zip(rows, rows[1:]):
        if lo[0] <= x <= hi[0]:
            t = (x - lo[0]) / (hi[0] - lo[0])
            return [a + (b - a) * t for a, b in zip(lo[1:], hi[1:])]
    raise ValueError(x)


def _feeder_expert(rng, diff):
    v = rng.choice([400, 415])
    rows, p_tot, q_tot, p_act, q_act = [], 0.0, 0.0, 0.0, 0.0
    for name, kind, pf, cont in rng.sample(LOADS, 6):
        eff = pick(rng, 0.88, 0.95, 0.01) if kind == "motor" else 1.0
        if kind == "motor":
            hp = rng.choice([5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60])
            p = hp * HP_KW / eff
            rating_text = f"{fmt(hp)} hp motor, efficiency {fmt(eff)}"
        else:
            rating = pick(rng, 5, 60, 0.5)
            p, _ = load_pq(kind, rating, pf, 1.0)
            rating_text = f"{fmt(rating)} {'kVA' if kind == 'kva' else 'kW'}"
        k = 1.25 if cont else 1.0
        p_tot += k * p
        q_tot += k * p * math.tan(math.acos(pf))
        p_act += p
        q_act += p * math.tan(math.acos(pf))
        rows.append([name, rating_text, fmt(pf), "yes" if cont else "no", "new, on DB-1"])
    for name, status in rng.sample([("Spare way", "spare, not connected"), ("Old compressor", "removed"),
                                    ("Car park lighting", "on DB-2, not on this feeder"),
                                    ("Roof plant", "on DB-3, not on this feeder")], 2):
        rows.append([name, f"{fmt(pick(rng, 10, 40, 0.5))} kW", "0.9", "yes", status])
    rng.shuffle(rows)
    current = math.hypot(p_tot, q_tot) * 1000 / (SQRT3 * v)
    load = math.hypot(p_act, q_act) * 1000 / (SQRT3 * v)
    if not 40 <= current <= 380:
        return None

    amb = rng.choice([a for a in range(31, 50) if a % 5])
    ka = interp_rows([(a, f) for a, f in AMBIENT], amb)[0]
    ng, kg = rng.choice(GROUPING[1:])
    # NEC 215.2(A)(1): (a) table ampacity >= 125% continuous + noncontinuous, before correction factors;
    # (b) ampacity after correction >= the actual load. the cable must pass both
    need = max(current, load / (ka * kg))
    if need > CABLES[-1][1] or not clear_of(need, [c[1] for c in CABLES], 0.02):
        return None
    first = next(i for i, c in enumerate(CABLES) if c[1] >= need)
    size, _, r = CABLES[first]

    segs = [pick(rng, 15, 120, 1), pick(rng, 3, 30, 1), pick(rng, 40, 300, 5)]
    length = segs[0] + segs[1] + segs[2] * FT
    limit = rng.choice([2.0, 2.5, 3.0])
    vds = [SQRT3 * load * c[2] * length / 1000 / v * 100 for c in CABLES]
    if not clear_of(limit, vds[first:], 0.02):
        return None
    final = next((CABLES[i][0] for i in range(first, len(CABLES)) if vds[i] <= limit), None)
    if final is None:
        return None

    tables = [
        basis([
            ["design current", "NEC 215.2(A)(1)(a): 125% of the continuous loads plus 100% of the non-continuous "
                               "loads on DB-1, loads combined as complex power"],
            ["motors", "input power from shaft output and efficiency"],
            ["cable ampacity", "NEC 215.2(A)(1): the Table 2 ampacity must be at least the design current with no "
                               "correction factors, and the Table 2 ampacity times the ambient factor (Table 3, linear "
                               "between rows) times the grouping factor (Table 4) must be at least the actual load "
                               "current (100% of all loads on DB-1)"],
            ["voltage drop", f"three phase at the actual load current, conductor resistance only, at most "
                             f"{fmt(limit)}% of nominal; if the ampacity size fails, go up in size until it passes"],
        ]),
        table("Table 1: load schedule", ["load", "rating", "power factor", "continuous", "status"], rows),
        table("Table 2: cable data", ["size mm^2", "ampacity A", "resistance ohm/km"],
              [[c[0], c[1], fmt(c[2])] for c in CABLES]),
        table("Table 3: ambient correction", ["ambient °C", "factor"], [[a, fmt(f)] for a, f in AMBIENT]),
        table("Table 4: grouping correction", ["circuits on tray", "factor"], [[n, fmt(f)] for n, f in GROUPING]),
    ]
    memo = (
        f"New feeder from the main switchboard to DB-1, {v} V three phase. Tray shared by {ng} circuits, design "
        f"ambient {amb} °C. Route: {fmt(segs[0])} m of tray, a {fmt(segs[1])} m riser, then {fmt(segs[2])} ft of "
        "conduit in the existing building."
    )
    deliverables = [
        "the design current, in A",
        "the smallest cable size meeting ampacity, in mm^2",
        "the voltage drop on that size, in % of nominal",
        "the cable size to install after the voltage drop check, in mm^2",
    ]
    parts = [num_part("design current", current, "A"), num_part("ampacity size", float(size), "mm^2", 0.001),
             num_part("voltage drop", vds[first], "%"), num_part("installed size", float(final), "mm^2", 0.001)]
    return {"question": packet("feeder to DB-1", memo, tables, deliverables), "parts": parts,
            "work": {"need": need, "load": load, "length": length, "ka": ka}}


def area_text(rng, ha):
    """An area in ha, m^2 or acres, rounded in that unit; returns (text, ha as written)."""
    unit = rng.choice(["ha", "m2", "ac"])
    if unit == "m2":
        x = round(ha * 10000, -1)
        return f"{fmt(x)} m^2", x / 10000
    if unit == "ac":
        x = round(ha / ACRE_HA, 2)
        return f"{fmt(x)} acres", x * ACRE_HA
    return f"{fmt(ha)} ha", ha


def _storm_expert(rng, diff):
    idf = idf_table(rng)
    rp = rng.choice(PERIODS[1:3])
    col = PERIODS.index(rp)
    n = rng.choice([0.012, 0.013])
    hi = rng.choice([0.5, 1, 2])
    rows = []
    sums = {}
    for basin in ("A", "B"):
        ca = a_tot = 0.0
        for name, c in rng.sample(SURFACES, 3):
            text, a = area_text(rng, pick(rng, 0.05, hi, 0.05))
            ca += c * a
            a_tot += a
            rows.append([name, text, fmt(c), f"inlet {basin}"])
        sums[basin] = (ca, a_tot)
    name, c = rng.choice(SURFACES)
    rows.append([name, f"{fmt(pick(rng, 0.2, 2, 0.05))} ha", fmt(c), "neighbouring basin, not to this system"])
    rng.shuffle(rows)

    t0 = pick(rng, 5, 12, 0.5)
    gutter_ft = pick(rng, 200, 1500, 10)
    gutter_fps = pick(rng, 1.5, 5, 0.5)
    tc_a = t0 + gutter_ft / gutter_fps / 60
    tc_b_local = pick(rng, 5, 15, 0.5)
    ca_a, a_a = sums["A"]
    q_a = ca_a * interp(idf, tc_a, col) / 360
    s_a = 1 / rng.choice([150, 200, 250, 300, 400])
    s_b = 1 / rng.choice([150, 200, 250, 300, 400])
    caps_a = [pipe_capacity(d, n, s_a) for d in PIPES]
    if q_a > caps_a[-1] or not clear_of(q_a, caps_a, 0.02):
        return None
    da = next(d for d, cap in zip(PIPES, caps_a) if cap >= q_a)
    pipe_len = pick(rng, 60, 300, 5)
    v_full = pipe_capacity(da, n, s_a) / (math.pi * (da / 1000) ** 2 / 4)
    tc_b = max(tc_a + pipe_len / v_full / 60, tc_b_local)
    if tc_b > 58:
        return None
    ca_b, _ = sums["B"]
    q_b = (ca_a + ca_b) * interp(idf, tc_b, col) / 360
    caps_b = [pipe_capacity(d, n, s_b) for d in PIPES]
    if q_b > caps_b[-1] or not clear_of(q_b, caps_b, 0.02):
        return None
    db = next(d for d, cap in zip(PIPES, caps_b) if cap >= q_b and d >= da)
    # HEC-22 self-cleansing: about 0.9 m/s or more flowing full
    if v_full < 0.9 or pipe_capacity(db, n, s_b) / (math.pi * (db / 1000) ** 2 / 4) < 0.9:
        return None

    tables = [
        basis([
            ["peak flow", f"rational method (HEC-22) in SI, {rp}-year storm, area-weighted C over everything "
                          "draining to the point"],
            ["intensity", "Table 2 at the time of concentration, linear between durations"],
            ["time of concentration", "inlet A: overland time plus gutter travel. inlet B: the longer of its own "
                                      "inlet time and inlet A's time plus travel in pipe A at its full-flow velocity"],
            ["pipes", f"circular concrete, Manning n = {fmt(n)}, flowing full must carry the peak flow, smallest "
                      f"standard diameter (mm: {', '.join(map(str, PIPES))}), never smaller than the pipe upstream"],
        ]),
        table("Table 1: catchment surfaces", ["surface", "area", "runoff coefficient C", "drains to"], rows),
        table("Table 2: rainfall intensity (mm/h)", ["duration min"] + [f"{p}-year" for p in PERIODS],
              [[d] + [fmt(x) for x in idf[d]] for d in DURATIONS]),
    ]
    memo = (
        f"Two inlets in series: inlet A drains to inlet B through pipe A ({fmt(pipe_len)} m at 1 in "
        f"{fmt(round(1 / s_a))}), and pipe B leaves inlet B at 1 in {fmt(round(1 / s_b))}. At inlet A the overland "
        f"time is {fmt(t0)} min, then {fmt(gutter_ft)} ft of gutter at {fmt(gutter_fps)} ft/s. Inlet B's own inlet "
        f"time is {fmt(tc_b_local)} min."
    )
    deliverables = ["the peak flow at inlet A, in m^3/s", "the diameter of pipe A, in mm",
                    "the peak flow at inlet B, in m^3/s", "the diameter of pipe B, in mm"]
    parts = [num_part("peak flow A", q_a, "m^3/s"), num_part("pipe A", float(da), "mm", 0.001),
             num_part("peak flow B", q_b, "m^3/s"), num_part("pipe B", float(db), "mm", 0.001)]
    return {"question": packet("storm drain, inlets A and B", memo, tables, deliverables), "parts": parts,
            "work": {"tc_a": tc_a, "tc_b": tc_b, "v_full": v_full}}


def reduced_live(l0, kll, at, use):
    """ASCE 7-22 4.7.2, SI: L = L0 (0.25 + 4.57 / sqrt(KLL AT)), not below 0.5 L0 for a member on one floor; loads
    above 4.79 kPa and assembly uses are not reduced."""
    if l0 > 4.79 or use.startswith("Assembly") or kll * at < 37.16:
        return l0
    return max(l0 * (0.25 + 4.57 / math.sqrt(kll * at)), 0.5 * l0)


def _beam_expert(rng, diff):
    span = pick(rng, 7, 14, 0.1)
    trib = pick(rng, 2.5, 5, 0.25)
    use, l0 = rng.choice(USES)
    fy = rng.choice([345, 350])
    live = reduced_live(l0, 2, span * trib, use)
    slab = pick(rng, 100, 200, 10)
    finishes_psf = pick(rng, 10, 30, 1)
    services_psf = pick(rng, 5, 15, 1)
    ceiling = pick(rng, 0.2, 0.6, 0.05)
    dead = slab / 1000 * 24 + (finishes_psf + services_psf) * PSF_KPA + ceiling
    wl = live * trib
    shown = sorted(rng.sample(SECTIONS, 8), key=lambda x: x[1])
    L = span * 1000

    def ratios(sec):
        wd = dead * trib + sec[1] * G / 1000
        wu = max(1.4 * wd, 1.2 * wd + 1.6 * wl)
        mu = wu * span**2 / 8
        defl_l = 5 * wl * L**4 / (384 * 200e3 * sec[3] * 1e6)
        defl_t = 5 * (wd + wl) * L**4 / (384 * 200e3 * sec[3] * 1e6)
        return mu / (0.9 * fy * sec[2] / 1000), max(defl_l / (L / 360), defl_t / (L / 240)), mu, wd

    best = None
    for sec in shown:
        rs, rd, mu, wd = ratios(sec)
        if not (abs(rs - 1) > 0.02 and abs(rd - 1) > 0.02):
            return None
        if rs < 1 and rd < 1:
            best = (sec, mu, wd)
            break
    if best is None:
        return None
    sec, mu, wd = best
    service = 5 * (wd + wl) * L**4 / (384 * 200e3 * sec[3] * 1e6)

    tables = [
        basis([
            ["load combinations", "ASCE 7-22 2.3.1: the larger of 1.4D and 1.2D + 1.6L"],
            ["live load reduction", "ASCE 7-22 4.7.2 for an interior beam (KLL = 2) supporting one floor. It "
                                    "applies to every use in Table 2 except live loads above 4.79 kPa and assembly "
                                    "uses, which stay unreduced"],
            ["self-weight", "from the mass of the section chosen"],
            ["strength", f"AISC 360 F2, compact and fully braced, Fy = {fy} MPa, phi = 0.9"],
            ["deflection", "unfactored, with the reduced live load: live load no more than span/360 and dead plus "
                           "live load no more than span/240, E = 200 GPa"],
        ]),
        table("Table 1: dead loads", ["item", "value"], [
            ["Concrete slab on metal deck", f"{fmt(slab)} mm at 24 kN/m^3"],
            ["Floor finishes", f"{fmt(finishes_psf)} psf"],
            ["Services", f"{fmt(services_psf)} psf"],
            ["Ceiling", f"{fmt(ceiling)} kPa"],
        ]),
        table("Table 2: basis of design live loads", ["floor use", "unreduced live load kPa"],
              [[u, fmt(x)] for u, x in USES]),
        table("Table 3: available sections", ["section", "mass kg/m", "Zx 10^3 mm^3", "Ix 10^6 mm^4"],
              [[x[0], x[1], x[2], fmt(x[3])] for x in shown]),
    ]
    memo = (
        f"Simply supported steel floor beam spanning {fmt(span)} m, beams at {fmt(trib)} m centres, floor use: "
        f"{use}. Pick the lightest section from Table 3 that works."
    )
    deliverables = [
        "the design live load on the beam after any reduction, in kPa",
        "the factored maximum moment with the chosen section's self-weight, in kN·m",
        "the section to use (give its designation)",
        "the midspan deflection of that section under unfactored dead plus reduced live load, in mm",
    ]
    parts = [num_part("live load", live, "kPa"), num_part("factored moment", mu, "kN·m"),
             pick_part("section", sec[0]), num_part("service deflection", service, "mm")]
    return {"question": packet("floor beam design", memo, tables, deliverables), "parts": parts,
            "work": {"dead": dead, "at": span * trib}}


# 30% propylene glycol: (°C, density kg/m^3, cp kJ/(kg K), kinematic viscosity 10^-6 m^2/s), packet supplier sheet
GLYCOL = [(-5, 1035, 3.82, 5.9), (0, 1033, 3.84, 4.7), (5, 1031, 3.86, 3.9), (10, 1029, 3.88, 3.2),
          (15, 1027, 3.90, 2.7), (20, 1024, 3.92, 2.3)]
DN = [(50, 52.5), (65, 62.7), (80, 77.9), (100, 102.3), (125, 128.2), (150, 154.1), (200, 202.7)]
MOTORS = [0.75, 1.1, 1.5, 2.2, 3, 4, 5.5, 7.5, 11, 15, 18.5, 22, 30, 37, 45, 55]


def _pump_expert(rng, diff):
    rows, kw = [], 0.0
    for name in rng.sample(COOLED, rng.randint(2, 6)):
        x = pick(rng, 15, 250, 5)
        kw += x
        unit = rng.choice(["kW", "BTU/h", "TR"])
        if unit == "BTU/h":
            rows.append([name, f"{fmt(round(x * BTU_PER_KW, -2))} BTU/h", "duty"])
            kw += round(x * BTU_PER_KW, -2) / BTU_PER_KW - x
        elif unit == "TR":
            rows.append([name, f"{fmt(round(x / TON_KW, 1))} TR", "duty"])
            kw += round(x / TON_KW, 1) * TON_KW - x
        else:
            rows.append([name, f"{fmt(x)} kW", "duty"])
    name = rng.choice([c for c in COOLED if c not in {r[0] for r in rows}])
    rows.append([name, f"{fmt(pick(rng, 50, 200, 5))} kW", "standby, not counted"])
    rng.shuffle(rows)

    t_supply = pick(rng, 4, 8, 0.5)
    dt = pick(rng, 4, 7, 0.5)
    t_mean = t_supply + dt / 2
    rho, cp, nu = interp_rows(GLYCOL, t_mean)
    nu *= 1e-6
    flow = kw / (rho * cp * dt)

    segs, friction, minor = [], 0.0, 0.0
    for k in range(4):
        dn, d_mm = rng.choice(DN)
        d = d_mm / 1000
        v = flow / (math.pi * d * d / 4)
        if not 0.6 <= v <= 3.0:
            return None
        re_ = v * d / nu
        if re_ < 5000:
            return None
        if rng.random() < 0.5:
            length_ft = pick(rng, 30, 400, 5)
            length, length_text = length_ft * FT, f"{fmt(length_ft)} ft"
        else:
            length = pick(rng, 10, 120, 1)
            length_text = f"{fmt(length)} m"
        kk = pick(rng, 1, 12, 0.5)
        f = 0.25 / math.log10(EPS / 1000 / (3.7 * d) + 5.74 / re_**0.9) ** 2
        friction += f * length / d * v * v / (2 * G)
        minor += kk * v * v / (2 * G)
        segs.append([f"S{k + 1}", length_text, f"DN{dn}", fmt(kk)])
    head = 1.1 * friction + minor
    evap = pick(rng, 25, 80, 1)
    coil_psi = pick(rng, 3, 10, 0.5)
    head += (evap + coil_psi * PSI_KPA) * 1000 / (rho * G)
    eta = pick(rng, 0.6, 0.8, 0.01)
    shaft = rho * G * flow * head / eta / 1000
    need = 1.15 * shaft
    if need > MOTORS[-1] or not clear_of(need, MOTORS, 0.02):
        return None
    motor = next(m for m in MOTORS if m >= need)

    tables = [
        basis([
            ["fluid", "30% propylene glycol, properties from Table 3 at the mean of supply and return temperature, "
                      "linear between rows"],
            ["pipe friction", f"Darcy-Weisbach with the Swamee-Jain friction factor, roughness {fmt(EPS)} mm "
                              "(new pipe); for ageing, add 10% to the pipe friction head loss itself, not to the "
                              "roughness; fittings as K v^2/2g, not aged"],
            ["pipe sizes", "inside diameters from Table 4"],
            ["motor", "smallest standard IEC motor rating at least 1.15 times the pump shaft power "
                      f"(kW: {', '.join(fmt(m) for m in MOTORS)})"],
        ]),
        table("Table 1: cooling loads", ["equipment", "load", "status"], rows),
        table("Table 2: index circuit (the full flow passes every segment)",
              ["segment", "length", "size", "sum of fitting K"], segs),
        table("Table 3: 30% propylene glycol", ["°C", "density kg/m^3", "cp kJ/(kg·K)", "kinematic viscosity 10^-6 m^2/s"],
              [[t, r, fmt(c), fmt(n)] for t, r, c, n in GLYCOL]),
        table("Table 4: steel pipe inside diameters", ["size", "inside diameter mm"], [[f"DN{a}", fmt(b)] for a, b in DN]),
    ]
    memo = (
        f"Secondary glycol loop pump. Supply at {fmt(t_supply)} °C, return {fmt(dt)} K warmer. Pressure drops: "
        f"chiller evaporator {fmt(evap)} kPa, index coil and valve {fmt(coil_psi)} psi. Pump efficiency {fmt(eta)}. "
        "g = 9.81 m/s^2."
    )
    deliverables = ["the design flow, in L/s", "the pump head, in m of fluid", "the pump shaft power, in kW",
                    "the motor rating to specify, in kW"]
    parts = [num_part("flow", flow * 1000, "L/s"), num_part("pump head", head, "m"),
             num_part("shaft power", shaft, "kW"), num_part("motor", float(motor), "kW", 0.001)]
    return {"question": packet("glycol loop pump", memo, tables, deliverables), "parts": parts,
            "work": {"kw": kw, "t_mean": t_mean, "friction": friction}}
