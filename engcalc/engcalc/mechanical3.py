"""HVAC, thermal-fluid and machine design packets: a cooling coil from the psychrometric equations, a vapour
compression cycle from a property table, a shell and tube heat exchanger, and a shaft with its rolling bearings.

Same shape as the other packets: a memo, Table 0 with every equation, constant, interpolation and pick rule, data
tables with rows that do not apply, and numbered deliverables. Property, coil, exchanger and bearing tables are packet
tables with plausible values (refrigerant rows computed from a public equation of state), not copies of a handbook or
catalog. Items alternate between SI and US customary.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, num_part, packet, pick_part, table

TON_BTUH = 12000.0
KW_BTUH = 3412.14
LB_GAL = 8.34
IN_MM = 25.4
LBF_N = 4.448222


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


# --- cooling coil psychrometrics

COIL_SOURCE = (
    "ASHRAE Fundamentals ch. 1 psychrometric equations: W = 0.622 pw / (p - pw), h = 1.006 t + W (2501 + 1.86 t) SI, "
    "h = 0.240 t + W (1061 + 0.444 t) US, wet bulb relation, Hyland-Wexler saturation pressure, adiabatic mixing and "
    "coil load Q = m (h1 - h2): "
    "http://built-envi.com/wp-content/uploads/cae331_513_lecture12_psychrometric-equations.pdf, "
    "https://ventiflux.com/courses/psychrometrics-moist-air, https://iac.university/technicalDocs/industr/appendixb.pdf"
)


def pws_hw(t_c):
    """Saturation pressure of water over liquid in kPa, ASHRAE (Hyland-Wexler) equation, t in C."""
    T = t_c + 273.15
    ln = (-5.8002206e3 / T + 1.3914993 - 4.8640239e-2 * T + 4.1764768e-5 * T * T - 1.4452093e-8 * T**3
          + 6.5459673 * math.log(T))
    return math.exp(ln) / 1000


def pws_table_value(t, si):
    """Saturation pressure as printed in the packet table: kPa to 4 decimals at t C, or psia to 5 decimals at t F."""
    if si:
        return round(pws_hw(t), 4)
    return round(pws_hw((t - 32) / 1.8) / 6.894757, 5)


def humidity_ratio(pw, p):
    return 0.622 * pw / (p - pw)


def enthalpy(t, w, si):
    return 1.006 * t + w * (2501 + 1.86 * t) if si else 0.240 * t + w * (1061 + 0.444 * t)


def w_from_wet_bulb(t, twb, pws_wb, p, si):
    ws = humidity_ratio(pws_wb, p)
    if si:
        return ((2501 - 2.326 * twb) * ws - 1.006 * (t - twb)) / (2501 + 1.86 * t - 4.186 * twb)
    return ((1093 - 0.556 * twb) * ws - 0.240 * (t - twb)) / (1093 + 0.444 * t - twb)


@task("coil_packet", "mechanical", COIL_SOURCE, DIFFICULTIES)
def coil_packet(rng, diff):
    return _retry(_coil, rng, diff)


COIL_NAMES = ["CC-A", "CC-B", "CC-C", "CC-D", "CC-E", "CC-F", "CC-G", "CC-H"]


def _coil(rng, diff):
    si = rng.random() < 0.5
    tu = "C" if si else "F"
    if diff == "expert":
        p = rng.choice([95.0, 89.9, 84.6]) if si else rng.choice([13.8, 13.2, 12.2])
    else:
        p = 101.325 if si else 14.696
    rho = (round(1.2 * p / 101.325, 3) if si else round(0.075 * p / 14.696, 4))
    pu = "kPa" if si else "psia"
    used = set()

    def pws(t):
        used.add(t)
        return pws_table_value(t, si)

    if si:
        t_oa, t_ra, t_lv = pick(rng, 28, 40, 1), pick(rng, 22, 26, 1), pick(rng, 10, 14, 1)
    else:
        t_oa, t_ra, t_lv = pick(rng, 84, 104, 1), pick(rng, 72, 78, 1), pick(rng, 50, 57, 1)
    rh_oa, rh_ra, rh_lv = pick(rng, 0.3, 0.7, 0.05), pick(rng, 0.4, 0.6, 0.05), pick(rng, 0.88, 0.96, 0.01)
    use_wb = diff in ("hard", "expert")
    if use_wb:
        dep = pick(rng, 5, 13, 1) if si else pick(rng, 9, 24, 1)
        t_wb = t_oa - dep
        w_oa = w_from_wet_bulb(t_oa, t_wb, pws(t_wb), p, si)
        if w_oa <= 0.004:
            return None
        oa_text = f"{fmt(t_oa)} {tu} dry bulb, {fmt(t_wb)} {tu} wet bulb"
    else:
        w_oa = humidity_ratio(rh_oa * pws(t_oa), p)
        oa_text = f"{fmt(t_oa)} {tu} dry bulb, {fmt(rh_oa * 100)}% RH"
    w_ra = humidity_ratio(rh_ra * pws(t_ra), p)
    w_lv = humidity_ratio(rh_lv * pws(t_lv), p)
    h_oa, h_ra, h_lv = enthalpy(t_oa, w_oa, si), enthalpy(t_ra, w_ra, si), enthalpy(t_lv, w_lv, si)

    if si:
        flow = pick(rng, 1.5, 12, 0.1)
        frac = pick(rng, 0.15, 0.4, 0.01)
        oa_flow = round(flow * frac, 2)
        m = rho * flow  # kg/s
        fu = "m^3/s"
    else:
        flow = pick(rng, 3000, 25000, 100)
        frac = pick(rng, 0.15, 0.4, 0.01)
        oa_flow = round(flow * frac / 50) * 50
        m = 60 * rho * flow  # lb/h
        fu = "cfm"
    x = oa_flow / flow
    if diff == "easy":
        t_in, w_in, h_in = t_oa, w_oa, h_oa
    else:
        w_in = x * w_oa + (1 - x) * w_ra
        h_in = x * h_oa + (1 - x) * h_ra
        t_in = x * t_oa + (1 - x) * t_ra
    if w_in - w_lv < (0.0012 if si else 0.0012) or t_in - t_lv < 6:
        return None
    hfg = 2501 if si else 1061
    q_tot = m * (h_in - h_lv)
    q_lat = m * (w_in - w_lv) * hfg
    q_sen = q_tot - q_lat
    cond = m * (w_in - w_lv)  # kg/s or lb/h
    if q_sen <= 0 or q_lat <= 0:
        return None

    wu = "kg/kg dry air" if si else "lb/lb dry air"
    hu = "kJ/kg dry air" if si else "Btu/lb dry air"
    rules = [
        ["moist air", f"W = 0.622 pw / (p - pw); pw = RH x pws(t); barometric pressure p = {fmt(p)} {pu}"],
        ["enthalpy", "h = 1.006 t + W (2501 + 1.86 t), t in C, h in kJ/kg dry air" if si else
                     "h = 0.240 t + W (1061 + 0.444 t), t in F, h in Btu/lb dry air"],
        ["saturation", "pws(t) from Table 2 at the listed temperature (no interpolation needed)"],
    ]
    if use_wb:
        rules.append(["wet bulb", "W = ((2501 - 2.326 twb) Ws* - 1.006 (t - twb)) / (2501 + 1.86 t - 4.186 twb), "
                                  "Ws* = 0.622 pws(twb) / (p - pws(twb))" if si else
                                  "W = ((1093 - 0.556 twb) Ws* - 0.240 (t - twb)) / (1093 + 0.444 t - twb), "
                                  "Ws* = 0.622 pws(twb) / (p - pws(twb))"])
    if diff != "easy":
        rules.append(["mixing", "outdoor and return air mix adiabatically; mixed W, h and dry bulb are the "
                                "dry-air mass weighted averages (all flows are at the same density, so weight by "
                                "volume flow)"])
    rules.append(["air mass", (f"dry-air mass flow m = {fmt(rho)} kg/m^3 x supply flow (m^3/s)" if si else
                               f"dry-air mass flow m (lb/h) = 60 x {fmt(rho)} lb/ft^3 x supply cfm")])
    load_rule = "total coil load = m (h_entering - h_leaving); condensate enthalpy neglected"
    if diff in ("hard", "expert"):
        load_rule += (f"; latent = m (W_entering - W_leaving) x {hfg} {'kJ/kg' if si else 'Btu/lb'}; sensible = total "
                      "- latent; condensate = m (W_entering - W_leaving)")
    rules.append(["coil", load_rule])
    if not si:
        rules.append(["units", "1 ton = 12,000 Btu/h; 1 MBH = 1,000 Btu/h; water 8.34 lb/gal"])
    elif diff == "expert":
        rules.append(["units", "condensate water 1 kg = 1 L"])

    states = []
    if diff == "easy":
        states.append(["air entering the coil (100% outdoor air unit)", oa_text, "this coil"])
    else:
        states.append(["outdoor air", oa_text, "this coil"])
        states.append(["return air", f"{fmt(t_ra)} {tu} dry bulb, {fmt(rh_ra * 100)}% RH", "this coil"])
    states.append(["coil leaving air", f"{fmt(t_lv)} {tu} dry bulb, {fmt(rh_lv * 100)}% RH", "this coil"])
    if diff in ("hard", "expert"):
        tw = pick(rng, -12, 2, 1) if si else pick(rng, 5, 35, 1)
        states.append(["winter outdoor design", f"{fmt(tw)} {tu} dry bulb, {fmt(pick(rng, 0.4, 0.8, 0.05) * 100)}% RH",
                       "heating case, not this duty"])
    if diff == "expert":
        tr = t_ra + rng.choice([-2, 2])
        states.append(["return air, office wing", f"{fmt(tr)} {tu} dry bulb, 50% RH", "served by AHU-2, not this unit"])
        used.add(tr)
    rng.shuffle(states)
    lo, hi = (8, 42) if si else (45, 108)
    spare = [t for t in range(lo, hi + 1) if t not in used]
    temps = sorted(used | set(rng.sample(spare, 3)))
    pws_rows = [[fmt(t), f"{pws_table_value(t, si):.4f}" if si else f"{pws_table_value(t, si):.5f}"] for t in temps]
    tables = [basis(rules), table("Table 1: air states", ["stream", "condition", "use"], states),
              table(f"Table 2: saturation pressure of water (packet table)", [f"t {tu}", f"pws {pu}"], pws_rows)]

    if si:
        memo = f"Chilled water cooling coil in AHU-1, supply air {fmt(flow)} m^3/s"
        if diff != "easy":
            oa_txt = f"{fmt(round(oa_flow * 1000))} L/s" if diff == "expert" else f"{fmt(oa_flow)} m^3/s"
            memo += f" of which {oa_txt} is outdoor air, the rest return air"
    else:
        memo = f"Chilled water cooling coil in AHU-1, supply air {fmt(flow)} cfm"
        if diff != "easy":
            memo += f" of which {fmt(oa_flow)} cfm is outdoor air, the rest return air"
    memo += ". All air states are at the coil's barometric pressure."
    if diff == "expert":
        memo += f" The site is at altitude: use p = {fmt(p)} {pu} and the stated air density, not sea level values."

    work = {"w_in": w_in, "h_in": h_in, "t_in": t_in, "w_lv": w_lv, "h_lv": h_lv, "q_tot": q_tot, "x": x}
    if si:
        tot = (q_tot, "kW")
        lat = (q_lat, "kW")
        sen = (q_sen, "kW")
        cnd = (cond * 3600, "L/h" if diff == "expert" else "kg/h")
    else:
        tot = (q_tot / TON_BTUH, "tons") if diff == "expert" else (q_tot / 1000, "MBH")
        lat = (q_lat / 1000, "MBH")
        sen = (q_sen / 1000, "MBH")
        cnd = (cond / LB_GAL / 60, "gpm") if diff == "expert" else (cond, "lb/h")

    if diff == "easy":
        deliv = [f"the humidity ratio of the air entering the coil, in {wu}", f"the total coil load, in {tot[1]}"]
        parts = [num_part("W entering", w_in, wu), num_part("total load", tot[0], tot[1])]
    elif diff == "medium":
        deliv = [f"the mixed air humidity ratio, in {wu}", f"the mixed air enthalpy, in {hu}",
                 f"the total coil load, in {tot[1]}"]
        parts = [num_part("W mixed", w_in, wu), num_part("h mixed", h_in, hu), num_part("total load", tot[0], tot[1])]
    elif diff == "hard":
        deliv = [f"the mixed air humidity ratio, in {wu}", f"the total coil load, in {tot[1]}",
                 f"the latent coil load, in {lat[1]}", f"the condensate flow, in {cnd[1]}"]
        parts = [num_part("W mixed", w_in, wu), num_part("total load", tot[0], tot[1]),
                 num_part("latent load", lat[0], lat[1]), num_part("condensate", cnd[0], cnd[1])]
    else:
        face_lim = 2.5 if si else 500
        vel = lambda a: flow / a  # m/s or fpm
        load = tot[0]
        # coils in ascending capacity; a deep coil packs more capacity on a smaller face, so the face velocity
        # limit can push the pick past the first coil with enough capacity
        n = 7
        caps, faces = [], []
        cap = load * rng.uniform(0.45, 0.9)
        face_need = flow / face_lim
        for _ in range(n):
            caps.append(round(cap, 1))
            cap *= rng.uniform(1.12, 1.3)
        for c in caps:
            f = face_need * (c / load) * rng.uniform(0.8, 1.25)
            faces.append(round(f, 2) if si else round(f))
        if not clear_of(load, caps, 0.02) or not clear_of(face_lim, [vel(f) for f in faces], 0.02):
            return None
        ok = [i for i in range(n) if caps[i] >= load and vel(faces[i]) <= face_lim]
        if not ok:
            return None
        k = ok[0]
        names = COIL_NAMES[:n]
        rows = [[names[i], fmt(faces[i]), fmt(caps[i])] for i in range(n)]
        tables.append(table("Table 3: chilled water coils, ascending capacity (packet table, rated at this duty's "
                            "entering and leaving conditions)",
                            ["coil", f"face area {'m^2' if si else 'ft^2'}", f"total capacity {tot[1]}"], rows))
        rules.append(["coil pick", f"first coil in Table 3 with total capacity >= the total load and face velocity "
                                   f"(supply flow / face area) <= {fmt(face_lim)} {'m/s' if si else 'fpm'}"])
        tables[0] = basis(rules)
        first_cap = next(i for i in range(n) if caps[i] >= load)
        work.update({"pick": names[k], "pushed": k != first_cap})
        deliv = [f"the mixed air dry bulb temperature, in {tu}", f"the mixed air enthalpy, in {hu}",
                 f"the total coil load, in {tot[1]}", f"the sensible coil load, in {sen[1]}",
                 f"the condensate flow, in {cnd[1]}", "the coil to select from Table 3"]
        parts = [num_part("t mixed", t_in, tu), num_part("h mixed", h_in, hu), num_part("total load", tot[0], tot[1]),
                 num_part("sensible load", sen[0], sen[1]), num_part("condensate", cnd[0], cnd[1]),
                 pick_part("coil", names[k])]
    return {"question": packet("cooling coil for AHU-1", memo, tables, deliv), "parts": parts, "work": work}


# --- vapour compression refrigeration cycle

REFRIG_SOURCE = (
    "Vapour compression cycle: m = Q_evap / (h1 - h4), h4 = h3 (throttling), h2 = h1 + (h2s - h1) / eta_s, "
    "W = m (h2 - h1), Q_cond = m (h2 - h3), COP = (h1 - h4) / (h2 - h1); Cengel and Boles ch. 11 worked examples: "
    "https://www.mhtlab.uwaterloo.ca/courses/me354/assignments/pdffiles/cengel/all11.pdf, "
    "https://www.varsitytutors.com/learner/subjects/thermodynamics/lessons/vapor-compression-refrigeration; "
    "property rows computed from the CoolProp equation of state (IIR reference SI, ASHRAE reference US)"
)
TR_KW = 3.517
HP_BTUH = 2544.43
R134A_SI_SAT = {
    -25: (106.4, 167.19, 383.45, 1.7461, 0.18162),
    -20: (132.7, 173.64, 386.55, 1.7413, 0.14739),
    -15: (163.9, 180.14, 389.63, 1.7371, 0.12067),
    -10: (200.6, 186.7, 392.66, 1.7334, 0.09959),
    -5: (243.3, 193.32, 395.66, 1.73, 0.0828),
    0: (292.8, 200.0, 398.6, 1.7271, 0.06931),
    5: (349.7, 206.75, 401.49, 1.7245, 0.05837),
    10: (414.6, 213.58, 404.32, 1.7221, 0.04944),
    15: (488.4, 220.48, 407.07, 1.72, 0.04209),
    20: (571.7, 227.47, 409.75, 1.718, 0.036),
    25: (665.4, 234.55, 412.33, 1.7162, 0.03091),
    30: (770.2, 241.72, 414.82, 1.7145, 0.02664),
    35: (887.0, 249.01, 417.19, 1.7128, 0.02303),
    40: (1016.6, 256.41, 419.43, 1.7111, 0.01997),
    45: (1159.9, 263.94, 421.52, 1.7092, 0.01734),
    50: (1317.9, 271.62, 423.44, 1.7072, 0.01509),
    55: (1491.5, 279.47, 425.15, 1.705, 0.01314),
    60: (1681.8, 287.5, 426.63, 1.7024, 0.01144),
}
R134A_SI_SUP = {
    -20: [(-20, 386.55, 1.7413, 0.14739), (-10, 394.71, 1.7729, 0.15446), (0, 402.92, 1.8036, 0.16135),
        (10, 411.24, 1.8334, 0.16811), (20, 419.67, 1.8627, 0.17479), (30, 428.25, 1.8915, 0.18138),
        (40, 436.96, 1.9198, 0.18793), (50, 445.82, 1.9476, 0.19442)],
    -15: [(-15, 389.63, 1.7371, 0.12067), (-10, 393.8, 1.7531, 0.12362), (0, 402.14, 1.7842, 0.12937),
        (10, 410.54, 1.8144, 0.13498), (20, 419.06, 1.844, 0.1405), (30, 427.69, 1.8729, 0.14594),
        (40, 436.46, 1.9014, 0.15131), (50, 445.36, 1.9294, 0.15664), (60, 454.42, 1.957, 0.16193)],
    -10: [(-10, 392.66, 1.7334, 0.09959), (0, 401.18, 1.7651, 0.10448), (10, 409.71, 1.7958, 0.1092),
        (20, 418.32, 1.8257, 0.11383), (30, 427.03, 1.8549, 0.11837), (40, 435.86, 1.8835, 0.12284),
        (50, 444.82, 1.9117, 0.12727), (60, 453.91, 1.9394, 0.13165)],
    -5: [(-5, 395.66, 1.73, 0.0828), (0, 400.02, 1.7461, 0.08489), (10, 408.71, 1.7774, 0.08894),
        (20, 417.44, 1.8077, 0.09286), (30, 426.24, 1.8372, 0.0967), (40, 435.15, 1.8661, 0.10047),
        (50, 444.17, 1.8945, 0.10419), (60, 453.33, 1.9224, 0.10786), (70, 462.61, 1.9498, 0.1115)],
    0: [(0, 398.6, 1.7271, 0.06931), (10, 407.51, 1.7591, 0.07283), (20, 416.39, 1.7899, 0.07622),
        (30, 425.31, 1.8199, 0.07951), (40, 434.31, 1.8491, 0.08273), (50, 443.42, 1.8777, 0.08588),
        (60, 452.64, 1.9058, 0.089), (70, 461.98, 1.9334, 0.09207)],
    5: [(5, 401.49, 1.7245, 0.05837), (10, 406.07, 1.7408, 0.05992), (20, 415.15, 1.7723, 0.06288),
        (30, 424.22, 1.8027, 0.06574), (40, 433.33, 1.8323, 0.06851), (50, 442.53, 1.8612, 0.07123),
        (60, 451.83, 1.8895, 0.0739), (70, 461.24, 1.9174, 0.07652), (80, 470.78, 1.9448, 0.07912)],
    10: [(10, 404.32, 1.7221, 0.04944), (20, 413.67, 1.7546, 0.05209), (30, 422.93, 1.7856, 0.05461),
        (40, 432.19, 1.8157, 0.05703), (50, 441.5, 1.845, 0.0594), (60, 450.9, 1.8736, 0.06171),
        (70, 460.39, 1.9017, 0.06398), (80, 469.99, 1.9293, 0.06621)],
    25: [(25, 412.33, 1.7162, 0.03091), (30, 417.44, 1.7332, 0.03185), (40, 427.43, 1.7656, 0.03363),
        (50, 437.29, 1.7966, 0.0353), (60, 447.12, 1.8266, 0.03691), (70, 456.97, 1.8557, 0.03847),
        (80, 466.87, 1.8842, 0.03998), (90, 476.85, 1.912, 0.04146), (100, 486.92, 1.9394, 0.04291)],
    30: [(30, 414.82, 1.7145, 0.02664), (40, 425.24, 1.7483, 0.0283), (50, 435.4, 1.7802, 0.02984),
        (60, 445.44, 1.8109, 0.0313), (70, 455.46, 1.8405, 0.0327), (80, 465.51, 1.8694, 0.03406),
        (90, 475.61, 1.8976, 0.03538), (100, 485.78, 1.9252, 0.03667)],
    35: [(35, 417.19, 1.7128, 0.02303), (40, 422.62, 1.7303, 0.02381), (50, 433.17, 1.7634, 0.02525),
        (60, 443.5, 1.7949, 0.0266), (70, 453.74, 1.8252, 0.02788), (80, 463.95, 1.8545, 0.0291),
        (90, 474.19, 1.8831, 0.03029), (100, 484.48, 1.9111, 0.03145), (110, 494.85, 1.9385, 0.03258)],
    40: [(40, 419.43, 1.7111, 0.01997), (50, 430.54, 1.746, 0.02135), (60, 441.23, 1.7786, 0.02261),
        (70, 451.74, 1.8097, 0.0238), (80, 462.17, 1.8396, 0.02492), (90, 472.58, 1.8687, 0.02601),
        (100, 483.02, 1.897, 0.02705), (110, 493.5, 1.9248, 0.02807)],
    45: [(45, 421.52, 1.7092, 0.01734), (50, 427.36, 1.7275, 0.018), (60, 438.57, 1.7616, 0.01922),
        (70, 449.43, 1.7937, 0.02033), (80, 460.12, 1.8244, 0.02137), (90, 470.74, 1.8541, 0.02237),
        (100, 481.35, 1.8829, 0.02333), (110, 491.98, 1.911, 0.02425), (120, 502.65, 1.9385, 0.02516)],
    50: [(50, 423.44, 1.7072, 0.01509), (60, 435.39, 1.7437, 0.01629), (70, 446.73, 1.7772, 0.01735),
        (80, 457.76, 1.8089, 0.01834), (90, 468.64, 1.8393, 0.01926), (100, 479.46, 1.8687, 0.02015),
        (110, 490.25, 1.8972, 0.021), (120, 501.07, 1.9251, 0.02182)],
    55: [(55, 425.15, 1.705, 0.01314), (60, 431.52, 1.7243, 0.01373), (70, 443.54, 1.7598, 0.01478),
        (80, 455.02, 1.7928, 0.01572), (90, 466.23, 1.8241, 0.0166), (100, 477.3, 1.8542, 0.01742),
        (110, 488.31, 1.8833, 0.01821), (120, 499.3, 1.9116, 0.01897), (130, 510.31, 1.9393, 0.01971)],
}
R134A_US_SAT = {
    -20: (12.9, 6.05, 100.12, 0.228, 3.4449),
    -10: (16.63, 9.11, 101.61, 0.2266, 2.7109),
    0: (21.17, 12.2, 103.09, 0.2254, 2.1579),
    10: (26.63, 15.32, 104.55, 0.2244, 1.7357),
    20: (33.12, 18.47, 105.99, 0.2234, 1.4094),
    30: (40.78, 21.65, 107.4, 0.2226, 1.1543),
    40: (49.74, 24.87, 108.78, 0.2219, 0.9528),
    50: (60.13, 28.13, 110.14, 0.2213, 0.792),
    60: (72.11, 31.43, 111.45, 0.2207, 0.6625),
    70: (85.8, 34.78, 112.72, 0.2202, 0.5572),
    80: (101.39, 38.17, 113.94, 0.2197, 0.471),
    90: (119.01, 41.62, 115.11, 0.2193, 0.3999),
    100: (138.85, 45.12, 116.21, 0.2188, 0.3407),
    110: (161.07, 48.7, 117.24, 0.2184, 0.2911),
    120: (185.86, 52.35, 118.18, 0.2179, 0.2493),
    130: (213.41, 56.08, 119.02, 0.2173, 0.2137),
    140: (243.92, 59.91, 119.73, 0.2166, 0.1833),
}
R134A_US_SUP = {
    -10: [(-10, 101.61, 0.2266, 2.7109), (0, 103.53, 0.2308, 2.7832), (20, 107.39, 0.2391, 2.9247),
        (40, 111.3, 0.2471, 3.0634), (60, 115.28, 0.2549, 3.2), (80, 119.33, 0.2625, 3.3351),
        (100, 123.46, 0.27, 3.4689), (120, 127.67, 0.2774, 3.6018)],
    0: [(0, 103.09, 0.2254, 2.1579), (20, 107.02, 0.2338, 2.2731), (40, 110.98, 0.2419, 2.3851),
        (60, 115.0, 0.2498, 2.4948), (80, 119.08, 0.2575, 2.6029), (100, 123.24, 0.265, 2.7097),
        (120, 127.47, 0.2725, 2.8155), (140, 131.78, 0.2798, 2.9205)],
    10: [(10, 104.55, 0.2244, 1.7357), (20, 106.56, 0.2286, 1.7831), (40, 110.59, 0.2368, 1.8753),
        (60, 114.66, 0.2448, 1.965), (80, 118.78, 0.2526, 2.0529), (100, 122.97, 0.2602, 2.1395),
        (120, 127.23, 0.2677, 2.225), (140, 131.56, 0.275, 2.3097)],
    20: [(20, 105.99, 0.2234, 1.4094), (40, 110.11, 0.2319, 1.4869), (60, 114.25, 0.24, 1.5615),
        (80, 118.42, 0.2479, 1.6342), (100, 122.64, 0.2555, 1.7055), (120, 126.93, 0.2631, 1.7757),
        (140, 131.29, 0.2705, 1.845), (160, 135.73, 0.2777, 1.9135)],
    30: [(30, 107.4, 0.2226, 1.1543), (40, 109.52, 0.2269, 1.1872), (60, 113.74, 0.2352, 1.2504),
        (80, 117.98, 0.2432, 1.3115), (100, 122.25, 0.251, 1.3711), (120, 126.58, 0.2586, 1.4295),
        (140, 130.98, 0.266, 1.487), (160, 135.44, 0.2733, 1.5437)],
    40: [(40, 108.78, 0.2219, 0.9528), (60, 113.13, 0.2304, 1.0076), (80, 117.45, 0.2386, 1.0599),
        (100, 121.79, 0.2465, 1.1105), (120, 126.17, 0.2542, 1.1598), (140, 130.6, 0.2617, 1.2081),
        (160, 135.1, 0.2691, 1.2556), (180, 139.66, 0.2763, 1.3025)],
    80: [(80, 113.94, 0.2197, 0.471), (100, 118.82, 0.2286, 0.5025), (120, 123.58, 0.237, 0.5318),
        (140, 128.31, 0.245, 0.5595), (160, 133.04, 0.2528, 0.5862), (180, 137.79, 0.2603, 0.612),
        (200, 142.59, 0.2677, 0.6371), (220, 147.43, 0.2749, 0.6618)],
    90: [(90, 115.11, 0.2193, 0.3999), (100, 117.65, 0.2239, 0.4143), (120, 122.6, 0.2326, 0.4412),
        (140, 127.46, 0.2408, 0.4663), (160, 132.29, 0.2487, 0.4902), (180, 137.12, 0.2564, 0.5131),
        (200, 141.98, 0.2639, 0.5354), (220, 146.88, 0.2712, 0.557)],
    100: [(100, 116.21, 0.2188, 0.3407), (120, 121.43, 0.228, 0.3662), (140, 126.46, 0.2365, 0.3893),
        (160, 131.41, 0.2447, 0.411), (180, 136.35, 0.2525, 0.4317), (200, 141.29, 0.2601, 0.4516),
        (220, 146.25, 0.2675, 0.4708), (240, 151.25, 0.2748, 0.4896)],
    110: [(110, 117.24, 0.2184, 0.2911), (120, 119.99, 0.2231, 0.3031), (140, 125.26, 0.2321, 0.325),
        (160, 130.39, 0.2405, 0.3451), (180, 135.44, 0.2485, 0.364), (200, 140.48, 0.2563, 0.382),
        (220, 145.52, 0.2638, 0.3993), (240, 150.58, 0.2712, 0.4161)],
    120: [(120, 118.18, 0.2179, 0.2493), (140, 123.82, 0.2274, 0.2707), (160, 129.17, 0.2362, 0.2898),
        (180, 134.39, 0.2445, 0.3073), (200, 139.54, 0.2524, 0.3239), (220, 144.68, 0.2601, 0.3396),
        (240, 149.83, 0.2676, 0.3548), (260, 154.99, 0.2748, 0.3695)],
    130: [(130, 119.02, 0.2173, 0.2137), (140, 122.03, 0.2223, 0.2242), (160, 127.71, 0.2317, 0.2428),
        (180, 133.15, 0.2403, 0.2594), (200, 138.46, 0.2485, 0.2748), (220, 143.72, 0.2563, 0.2894),
        (240, 148.96, 0.2639, 0.3032), (260, 154.21, 0.2713, 0.3166)],
}
R410A_SI_SAT = {
    -25: (330.6, 163.32, 412.02, 1.863, 0.07813),
    -20: (400.7, 170.48, 414.14, 1.8517, 0.06487),
    -15: (481.7, 177.72, 416.15, 1.8408, 0.05421),
    -10: (574.6, 185.04, 418.04, 1.8304, 0.04557),
    -5: (680.6, 192.47, 419.79, 1.8204, 0.03852),
    0: (800.7, 200.0, 421.39, 1.8106, 0.03271),
    5: (936.2, 207.66, 422.81, 1.801, 0.02789),
    10: (1088.3, 215.45, 424.05, 1.7914, 0.02386),
    15: (1258.3, 223.4, 425.07, 1.7819, 0.02047),
    20: (1447.5, 231.52, 425.83, 1.7722, 0.01761),
    25: (1657.2, 239.84, 426.31, 1.7623, 0.01516),
    30: (1889.1, 248.38, 426.46, 1.7519, 0.01307),
    35: (2144.7, 257.19, 426.2, 1.741, 0.01126),
    40: (2425.6, 266.32, 425.45, 1.7291, 0.00969),
    45: (2733.8, 275.85, 424.08, 1.7161, 0.00831),
    50: (3071.1, 285.88, 421.92, 1.7013, 0.00708),
    55: (3439.8, 296.63, 418.65, 1.6839, 0.00599),
    60: (3842.6, 308.48, 413.7, 1.6622, 0.00498),
}
R410A_SI_SUP = {
    -20: [(-20, 414.14, 1.8517, 0.06487), (-10, 423.62, 1.8884, 0.06875), (0, 432.68, 1.9222, 0.07241),
        (10, 441.56, 1.9541, 0.07591), (20, 450.36, 1.9847, 0.07931), (30, 459.15, 2.0141, 0.08262),
        (40, 467.98, 2.0428, 0.08587), (50, 476.86, 2.0707, 0.08907)],
    -15: [(-15, 416.15, 1.8408, 0.05421), (-10, 421.12, 1.8599, 0.05592), (0, 430.61, 1.8953, 0.05914),
        (10, 439.79, 1.9283, 0.06219), (20, 448.81, 1.9596, 0.06512), (30, 457.78, 1.9897, 0.06796),
        (40, 466.75, 2.0188, 0.07074), (50, 475.75, 2.0471, 0.07346), (60, 484.82, 2.0747, 0.07614)],
    -10: [(-10, 418.04, 1.8304, 0.04557), (0, 428.12, 1.868, 0.04848), (10, 437.68, 1.9024, 0.05118),
        (20, 446.99, 1.9347, 0.05375), (30, 456.17, 1.9655, 0.05622), (40, 465.31, 1.9952, 0.05862),
        (50, 474.46, 2.0239, 0.06097), (60, 483.64, 2.0519, 0.06327)],
    -5: [(-5, 419.79, 1.8204, 0.03852), (0, 425.1, 1.84, 0.03982), (10, 435.18, 1.8762, 0.04226),
        (20, 444.84, 1.9098, 0.04455), (30, 454.29, 1.9415, 0.04673), (40, 463.64, 1.9718, 0.04883),
        (50, 472.96, 2.0011, 0.05087), (60, 482.28, 2.0295, 0.05287), (70, 491.64, 2.0572, 0.05483)],
    0: [(0, 421.39, 1.8106, 0.03271), (10, 432.18, 1.8494, 0.03496), (20, 442.3, 1.8845, 0.03703),
        (30, 452.09, 1.9174, 0.03898), (40, 461.7, 1.9485, 0.04085), (50, 471.22, 1.9785, 0.04265),
        (60, 480.71, 2.0074, 0.0444), (70, 490.21, 2.0355, 0.04611)],
    5: [(5, 422.81, 1.801, 0.02789), (10, 428.54, 1.8214, 0.02892), (20, 439.29, 1.8587, 0.03084),
        (30, 449.51, 1.893, 0.03261), (40, 459.44, 1.9252, 0.03429), (50, 469.21, 1.9559, 0.0359),
        (60, 478.9, 1.9854, 0.03745), (70, 488.57, 2.0141, 0.03896), (80, 498.26, 2.0419, 0.04044)],
    10: [(10, 424.05, 1.7914, 0.02386), (20, 435.69, 1.8318, 0.02568), (30, 446.47, 1.868, 0.02733),
        (40, 456.8, 1.9016, 0.02886), (50, 466.88, 1.9332, 0.03031), (60, 476.82, 1.9635, 0.0317),
        (70, 486.7, 1.9927, 0.03305), (80, 496.55, 2.021, 0.03436)],
    25: [(25, 426.31, 1.7623, 0.01516), (30, 433.23, 1.7853, 0.01591), (40, 445.8, 1.8261, 0.01722),
        (50, 457.41, 1.8626, 0.0184), (60, 468.5, 1.8964, 0.01948), (70, 479.27, 1.9282, 0.02051),
        (80, 489.85, 1.9586, 0.02148), (90, 500.32, 1.9879, 0.02242), (100, 510.73, 2.0162, 0.02333)],
    30: [(30, 426.46, 1.7519, 0.01307), (40, 440.59, 1.7978, 0.01441), (50, 453.11, 1.8372, 0.01555),
        (60, 464.81, 1.8728, 0.01658), (70, 476.03, 1.906, 0.01754), (80, 486.96, 1.9374, 0.01844),
        (90, 497.71, 1.9675, 0.0193), (100, 508.37, 1.9964, 0.02013)],
    35: [(35, 426.2, 1.741, 0.01126), (40, 434.08, 1.7664, 0.01193), (50, 447.96, 1.81, 0.01308),
        (60, 460.49, 1.8482, 0.01408), (70, 472.29, 1.8831, 0.01499), (80, 483.66, 1.9158, 0.01584),
        (90, 494.76, 1.9468, 0.01664), (100, 505.69, 1.9765, 0.01741), (110, 516.53, 2.0051, 0.01815)],
    40: [(40, 425.45, 1.7291, 0.00969), (50, 441.63, 1.78, 0.01091), (60, 455.36, 1.8219, 0.01191),
        (70, 467.94, 1.8591, 0.01279), (80, 479.87, 1.8934, 0.0136), (90, 491.4, 1.9256, 0.01435),
        (100, 502.67, 1.9562, 0.01507), (110, 513.78, 1.9856, 0.01575)],
    45: [(45, 424.08, 1.7161, 0.00831), (50, 433.5, 1.7455, 0.00896), (60, 449.16, 1.7932, 0.01),
        (70, 462.83, 1.8336, 0.01088), (80, 475.49, 1.87, 0.01166), (90, 487.55, 1.9037, 0.01237),
        (100, 499.24, 1.9354, 0.01305), (110, 510.68, 1.9657, 0.01368), (120, 521.98, 1.9948, 0.0143)],
    50: [(50, 421.92, 1.7013, 0.00708), (60, 441.39, 1.7607, 0.00828), (70, 456.72, 1.806, 0.00918),
        (80, 470.38, 1.8453, 0.00996), (90, 483.14, 1.8809, 0.01065), (100, 495.34, 1.914, 0.01129),
        (110, 507.19, 1.9454, 0.01189), (120, 518.81, 1.9753, 0.01246)],
    55: [(55, 418.65, 1.6839, 0.00599), (60, 430.93, 1.721, 0.00667), (70, 449.2, 1.7751, 0.00766),
        (80, 464.33, 1.8185, 0.00845), (90, 478.01, 1.8568, 0.00913), (100, 490.88, 1.8917, 0.00975),
        (110, 503.23, 1.9244, 0.01033), (120, 515.25, 1.9553, 0.01087), (130, 527.04, 1.985, 0.01138)],
}
R410A_US_SAT = {
    -20: (41.03, 6.69, 115.24, 0.2624, 1.4537),
    -10: (51.17, 10.08, 116.29, 0.2593, 1.1754),
    0: (63.13, 13.52, 117.29, 0.2563, 0.9587),
    10: (77.13, 17.0, 118.22, 0.2535, 0.788),
    20: (93.36, 20.52, 119.08, 0.2508, 0.6522),
    30: (112.07, 24.11, 119.86, 0.2482, 0.5431),
    40: (133.49, 27.75, 120.56, 0.2456, 0.4546),
    50: (157.84, 31.47, 121.15, 0.2431, 0.3822),
    60: (185.4, 35.27, 121.63, 0.2406, 0.3225),
    70: (216.43, 39.17, 121.98, 0.238, 0.2728),
    80: (251.21, 43.17, 122.17, 0.2353, 0.2311),
    90: (290.03, 47.3, 122.16, 0.2325, 0.1959),
    100: (333.23, 51.58, 121.93, 0.2295, 0.1659),
    110: (381.15, 56.05, 121.4, 0.2262, 0.1401),
    120: (434.17, 60.77, 120.48, 0.2224, 0.1176),
    130: (492.73, 65.84, 119.02, 0.2179, 0.0978),
    140: (557.33, 71.47, 116.7, 0.2122, 0.0797),
}
R410A_US_SUP = {
    -10: [(-10, 116.29, 0.2593, 1.1754), (0, 118.54, 0.2642, 1.2145), (20, 122.85, 0.2734, 1.2885),
        (40, 127.04, 0.282, 1.359), (60, 131.19, 0.2901, 1.427), (80, 135.34, 0.2979, 1.4933),
        (100, 139.51, 0.3055, 1.5583), (120, 143.72, 0.3129, 1.6222)],
    0: [(0, 117.29, 0.2563, 0.9587), (20, 121.86, 0.2661, 1.023), (40, 126.22, 0.275, 1.0832),
        (60, 130.49, 0.2833, 1.1406), (80, 134.72, 0.2913, 1.1961), (100, 138.96, 0.2991, 1.2503),
        (120, 143.23, 0.3065, 1.3034), (140, 147.53, 0.3138, 1.3556)],
    10: [(10, 118.22, 0.2535, 0.788), (20, 120.63, 0.2586, 0.816), (40, 125.21, 0.268, 0.8685),
        (60, 129.64, 0.2766, 0.9179), (80, 133.99, 0.2848, 0.9652), (100, 138.32, 0.2927, 1.0111),
        (120, 142.65, 0.3003, 1.0558), (140, 147.01, 0.3077, 1.0996)],
    20: [(20, 119.08, 0.2508, 0.6522), (40, 123.98, 0.2608, 0.6993), (60, 128.61, 0.2699, 0.7427),
        (80, 133.11, 0.2784, 0.7837), (100, 137.54, 0.2865, 0.8231), (120, 141.96, 0.2942, 0.8613),
        (140, 146.39, 0.3017, 0.8986), (160, 150.85, 0.309, 0.9351)],
    30: [(30, 119.86, 0.2482, 0.5431), (40, 122.47, 0.2535, 0.5642), (60, 127.37, 0.2631, 0.6032),
        (80, 132.05, 0.2719, 0.6395), (100, 136.63, 0.2802, 0.6739), (120, 141.16, 0.2882, 0.707),
        (140, 145.67, 0.2959, 0.7391), (160, 150.2, 0.3033, 0.7704)],
    40: [(40, 120.56, 0.2456, 0.4546), (60, 125.86, 0.256, 0.4907), (80, 130.79, 0.2654, 0.5235),
        (100, 135.55, 0.274, 0.5541), (120, 140.21, 0.2822, 0.5832), (140, 144.83, 0.29, 0.6113),
        (160, 149.44, 0.2976, 0.6385), (180, 154.06, 0.3049, 0.665)],
    80: [(80, 122.17, 0.2353, 0.2311), (100, 128.62, 0.2471, 0.2557), (120, 134.36, 0.2572, 0.2767),
        (140, 139.76, 0.2663, 0.2958), (160, 144.97, 0.2749, 0.3135), (180, 150.06, 0.2829, 0.3303),
        (200, 155.09, 0.2907, 0.3463), (220, 160.1, 0.2982, 0.3618)],
    90: [(90, 122.16, 0.2325, 0.1959), (100, 125.76, 0.239, 0.2081), (120, 132.12, 0.2502, 0.2289),
        (140, 137.89, 0.26, 0.2471), (160, 143.35, 0.2689, 0.2636), (180, 148.64, 0.2773, 0.2791),
        (200, 153.83, 0.2853, 0.2938), (220, 158.96, 0.293, 0.3078)],
    100: [(100, 121.93, 0.2295, 0.1659), (120, 129.33, 0.2425, 0.1878), (140, 135.64, 0.2532, 0.2057),
        (160, 141.46, 0.2628, 0.2215), (180, 147.0, 0.2716, 0.236), (200, 152.38, 0.2798, 0.2495),
        (220, 157.66, 0.2877, 0.2624), (240, 162.88, 0.2953, 0.2748)],
    110: [(110, 121.4, 0.2262, 0.1401), (120, 125.71, 0.2337, 0.1516), (140, 132.9, 0.2459, 0.17),
        (160, 139.21, 0.2562, 0.1855), (180, 145.08, 0.2656, 0.1993), (200, 150.7, 0.2742, 0.212),
        (220, 156.17, 0.2824, 0.224), (240, 161.54, 0.2902, 0.2353)],
    120: [(120, 120.48, 0.2224, 0.1176), (140, 129.43, 0.2376, 0.1386), (160, 136.49, 0.2492, 0.1543),
        (180, 142.82, 0.2592, 0.1678), (200, 148.75, 0.2684, 0.1799), (220, 154.46, 0.2769, 0.1912),
        (240, 160.01, 0.2849, 0.2017), (260, 165.48, 0.2927, 0.2118)],
    130: [(130, 119.02, 0.2179, 0.0978), (140, 124.7, 0.2275, 0.1097), (160, 133.12, 0.2413, 0.1269),
        (180, 140.12, 0.2524, 0.1405), (200, 146.48, 0.2622, 0.1523), (220, 152.48, 0.2712, 0.163),
        (240, 158.27, 0.2796, 0.1729), (260, 163.92, 0.2875, 0.1823)],
}

REFRIGERANTS = {
    ("R-134a", True): (R134A_SI_SAT, R134A_SI_SUP), ("R-134a", False): (R134A_US_SAT, R134A_US_SUP),
    ("R-410A", True): (R410A_SI_SAT, R410A_SI_SUP), ("R-410A", False): (R410A_US_SAT, R410A_US_SUP),
}


def lin(x, x0, x1, y0, y1):
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def sup_at(rows, key, value, want):
    """Linear interpolation in a superheat block: rows are (T, h, s, v); key and want index into a row."""
    for a, b in zip(rows, rows[1:]):
        if a[key] <= value <= b[key]:
            return lin(value, a[key], b[key], a[want], b[want])
    raise ValueError(value)


def cycle(h1, h2s, h3, eta=1.0):
    """Specific quantities of a vapour compression cycle: (refrigeration effect, h2, work, condenser heat, COP)."""
    h2 = h1 + (h2s - h1) / eta
    qe = h1 - h3
    w = h2 - h1
    return qe, h2, w, h2 - h3, qe / w


COMPRESSORS = ["CP-1", "CP-2", "CP-3", "CP-4", "CP-5", "CP-6", "CP-7"]


@task("refrigeration_packet", "mechanical", REFRIG_SOURCE, DIFFICULTIES)
def refrigeration_packet(rng, diff):
    return _retry(_refrig, rng, diff)


def _refrig(rng, diff):
    si = rng.random() < 0.5
    ref = rng.choice(["R-134a", "R-410A"])
    sat, sup = REFRIGERANTS[(ref, si)]
    tu = "C" if si else "F"
    if si:
        te, tc = rng.choice(range(-20, 11, 5)), rng.choice(range(30, 56, 5))
        sh, sc = pick(rng, 4, 12, 1), rng.choice([5, 10])
        hu, su, vu, pu = "kJ/kg", "kJ/kg K", "m^3/kg", "kPa"
    else:
        te, tc = rng.choice(range(-10, 41, 10)), rng.choice(range(90, 131, 10))
        sh, sc = pick(rng, 8, 18, 1), 10
        hu, su, vu, pu = "Btu/lb", "Btu/lb R", "ft^3/lb", "psia"
    if tc - te < (30 if si else 55):
        return None
    superheat = diff == "expert"
    subcool = diff in ("hard", "expert")
    eta = 1.0 if diff == "easy" else pick(rng, 0.65, 0.85, 0.01)
    if superheat:
        t1 = te + sh
        rows_e = sup[te]
        h1, s1, v1 = (sup_at(rows_e, 0, t1, k) for k in (1, 2, 3))
    else:
        _, _, h1, s1, v1 = sat[te]
        v1 = None
    t3 = tc - sc if subcool else tc
    h3 = sat[t3][1]
    rows_c = sup[tc]
    try:
        h2s = sup_at(rows_c, 2, s1, 1)
    except ValueError:
        return None
    qe, h2, w, qc, cop = cycle(h1, h2s, h3, eta)
    try:
        t2 = sup_at(rows_c, 1, h2, 0)
    except ValueError:
        return None
    # discharge above about 120 C (250 F) is outside what a designer would accept
    if t2 > (120 if si else 250):
        return None

    if si:
        cap = pick(rng, 10, 400, 1)
        cap_kw = cap
        cap_text = f"{fmt(cap)} kW"
        if diff == "expert" and rng.random() < 0.5:
            tr = pick(rng, 5, 110, 0.5)
            cap_kw, cap_text = tr * TR_KW, f"{fmt(tr)} TR"
        m = cap_kw / qe  # kg/s
        mu = "kg/s"
        pw, pwu = m * w, "kW"
        qcond, qcu = m * qc, "kW"
    else:
        tons = pick(rng, 3, 120, 0.5)
        cap_btuh = tons * TON_BTUH
        cap_text = f"{fmt(tons)} tons"
        if diff == "expert" and rng.random() < 0.5:
            kw = pick(rng, 10, 400, 1)
            cap_btuh, cap_text = kw * KW_BTUH, f"{fmt(kw)} kW"
        m = cap_btuh / qe / 60  # lb/min
        mu = "lb/min"
        pw, pwu = m * 60 * w / HP_BTUH, "hp"
        qcond, qcu = m * 60 * qc / 1000, "MBH"

    rules = [
        ["state 1", (f"compressor suction: superheated {fmt(sh)} {'K' if si else 'F'} above the evaporating "
                     "temperature; h, s and v by linear interpolation in temperature in Table 3") if superheat else
                    "compressor suction: saturated vapour at the evaporating temperature (Table 1)"],
        ["state 2", "h2s from Table 2 (superheated vapour at the condensing pressure) by linear interpolation in s at "
                    "s2 = s1" + ("" if diff == "easy" else
                                 f"; actual h2 = h1 + (h2s - h1) / eta_s, eta_s = {fmt(eta)}")],
        ["state 3", (f"liquid subcooled {fmt(sc)} {'K' if si else 'F'}: h3 = hf of saturated liquid at the liquid "
                     "temperature (Table 1)") if subcool else "saturated liquid at the condensing temperature"],
        ["state 4", "throttling: h4 = h3"],
        ["cycle", "m = Q_evap / (h1 - h4); compressor power = m (h2 - h1); condenser heat = m (h2 - h3); "
                  "COP = (h1 - h4) / (h2 - h1)"],
    ]
    if si:
        rules.append(["units", "1 TR = 3.517 kW"] if diff == "expert" else ["units", "kW = kg/s x kJ/kg"])
    else:
        rules.append(["units", "1 ton = 12,000 Btu/h; 1 hp = 2,544.43 Btu/h; 1 kW = 3,412.14 Btu/h; "
                               "1 MBH = 1,000 Btu/h"])

    step = 5 if si else 10
    shown = {te - step, te, te + step} | set(range(t3 - step, tc + step + 1, step))
    sat_rows = [[fmt(t), fmt(sat[t][0]), fmt(sat[t][1]), fmt(sat[t][2]), f"{sat[t][3]:.4f}"]
                for t in sorted(shown) if t in sat]
    tables = [basis(rules),
              table(f"Table 1: {ref} saturated (packet table)",
                    [f"t {tu}", f"p {pu}", f"hf {hu}", f"hg {hu}", f"sg {su}"], sat_rows)]
    pc = sat[tc][0]
    tables.append(table(f"Table 2: {ref} superheated vapour at {fmt(pc)} {pu} (saturation {fmt(tc)} {tu})",
                        [f"t {tu}", f"h {hu}", f"s {su}"], [[fmt(r[0]), fmt(r[1]), f"{r[2]:.4f}"] for r in rows_c]))
    if superheat:
        pe = sat[te][0]
        tables.append(table(f"Table 3: {ref} superheated vapour at {fmt(pe)} {pu} (saturation {fmt(te)} {tu})",
                            [f"t {tu}", f"h {hu}", f"s {su}", f"v {vu}"],
                            [[fmt(r[0]), fmt(r[1]), f"{r[2]:.4f}", fmt(r[3])] for r in sup[te][:4]]))
        if not sup[te][0][0] <= t1 <= sup[te][3][0]:
            return None

    memo = (f"Direct expansion {ref} system, refrigeration capacity {cap_text}, evaporating at {fmt(te)} {tu} and "
            f"condensing at {fmt(tc)} {tu}.")
    if diff == "easy":
        memo += " Ideal cycle: isentropic compression."
    work = {"h1": h1, "s1": s1, "h2s": h2s, "h2": h2, "h3": h3, "t2": t2, "m": m}

    if diff == "easy":
        deliv = [f"the refrigerant mass flow, in {mu}", "the COP of the cycle"]
        parts = [num_part("mass flow", m, mu), num_part("COP", cop, "-")]
    elif diff == "medium":
        deliv = [f"the refrigerant mass flow, in {mu}", f"the compressor power, in {pwu}", "the COP of the cycle"]
        parts = [num_part("mass flow", m, mu), num_part("power", pw, pwu), num_part("COP", cop, "-")]
    elif diff == "hard":
        deliv = [f"the refrigerant mass flow, in {mu}", f"the compressor power, in {pwu}",
                 f"the condenser heat rejection, in {qcu}", "the COP of the cycle"]
        parts = [num_part("mass flow", m, mu), num_part("power", pw, pwu), num_part("condenser", qcond, qcu),
                 num_part("COP", cop, "-")]
    else:
        vol = m * v1 * (3600 if si else 1)  # m^3/h or cfm at suction
        vu2 = "m^3/h" if si else "cfm"
        disp, effs, pmax = [], [], []
        d = vol / rng.uniform(0.75, 0.85) * rng.uniform(0.45, 0.85)
        for _ in range(len(COMPRESSORS)):
            disp.append(round(d, 1))
            effs.append(pick(rng, 0.72, 0.88, 0.01))
            d *= rng.uniform(1.15, 1.35)
        p = pw * rng.uniform(0.5, 0.9)
        for _ in range(len(COMPRESSORS)):
            pmax.append(round(p, 1))
            p *= rng.uniform(1.1, 1.4)
        caps = [a * b for a, b in zip(disp, effs)]
        if not clear_of(vol, caps, 0.02) or not clear_of(pw, pmax, 0.02):
            return None
        ok = [i for i in range(len(disp)) if caps[i] >= vol and pmax[i] >= pw]
        if not ok:
            return None
        k = ok[0]
        tables.append(table("Table 4: compressors, ascending displacement (packet table)",
                            ["model", f"displacement {vu2}", "volumetric efficiency", f"max shaft power {pwu}"],
                            [[COMPRESSORS[i], fmt(disp[i]), fmt(effs[i]), fmt(pmax[i])] for i in range(len(disp))]))
        rules.append(["compressor pick", "first model in Table 4 whose displacement x volumetric efficiency >= the "
                                         f"suction volume flow m v1 (in {vu2}) and whose max shaft power >= the "
                                         "compressor power"])
        tables[0] = basis(rules)
        first = next(i for i in range(len(disp)) if caps[i] >= vol)
        work.update({"vol": vol, "pick": COMPRESSORS[k], "pushed": k != first})
        deliv = [f"the refrigerant mass flow, in {mu}", f"the compressor discharge temperature, in {tu} (linear "
                 "interpolation in h in Table 2)", f"the compressor power, in {pwu}",
                 f"the condenser heat rejection, in {qcu}", "the COP of the cycle", "the compressor from Table 4"]
        parts = [num_part("mass flow", m, mu), num_part("discharge t", t2, tu), num_part("power", pw, pwu),
                 num_part("condenser", qcond, qcu), num_part("COP", cop, "-"), pick_part("compressor", COMPRESSORS[k])]
    return {"question": packet("refrigeration cycle", memo, tables, deliv), "parts": parts, "work": work}


# --- shell and tube heat exchanger

HX_SOURCE = (
    "LMTD on counterflow terminal differences, Q = U A F LMTD, Bowman-Mueller-Nagle F for one shell pass and two "
    "or more tube passes, effectiveness-NTU for the same exchanger, fouled U from 1/U = 1/U_clean + R_f: "
    "https://mechcodex.com/learn/heat-transfer/heat-exchanger-lmtd, https://engicalchub.com/guides/lmtd-guide, "
    "Incropera Table 11.3 (1-2 shell and tube effectiveness)"
)


def lmtd(dt1, dt2):
    if abs(dt1 - dt2) < 1e-9:
        return dt1
    return (dt1 - dt2) / math.log(dt1 / dt2)


def f_one_shell(R, P):
    """LMTD correction for one shell pass and an even number of tube passes (Bowman, Mueller and Nagle)."""
    s = math.sqrt(R * R + 1)
    if abs(R - 1) < 1e-9:
        return s * P / ((1 - P) * math.log((2 - P * (2 - s)) / (2 - P * (2 + s))))
    return s * math.log((1 - P) / (1 - P * R)) / ((R - 1) * math.log((2 - P * (R + 1 - s)) / (2 - P * (R + 1 + s))))


def eff_counter(ntu, cr):
    if abs(cr - 1) < 1e-9:
        return ntu / (1 + ntu)
    e = math.exp(-ntu * (1 - cr))
    return (1 - e) / (1 - cr * e)


def eff_one_shell(ntu, cr):
    s = math.sqrt(1 + cr * cr)
    e = math.exp(-ntu * s)
    return 2 / (1 + cr + s * (1 + e) / (1 - e))


HX_HOT_SI = [("engine oil", 2.13, (250, 450)), ("hydraulic oil", 1.9, (230, 400)), ("hot water", 4.19, (1200, 2200)),
             ("30% propylene glycol", 3.85, (900, 1500))]
HX_HOT_US = [("engine oil", 0.51, (45, 80)), ("hydraulic oil", 0.45, (40, 70)), ("hot water", 1.0, (200, 390)),
             ("30% propylene glycol", 0.92, (160, 260))]
HX_MODELS = ["ST-1", "ST-2", "ST-3", "ST-4", "ST-5", "ST-6", "ST-7", "ST-8"]


@task("hx_packet", "mechanical", HX_SOURCE, DIFFICULTIES)
def hx_packet(rng, diff):
    return _retry(_hx, rng, diff)


def _hx(rng, diff):
    si = rng.random() < 0.5
    tu = "C" if si else "F"
    hot, cph, ur = rng.choice(HX_HOT_SI if si else HX_HOT_US)
    cpc = 4.18 if si else 1.0
    if si:
        th1 = pick(rng, 60, 140, 1)
        th2 = th1 - pick(rng, 15, 60, 1)
        tc1 = pick(rng, 15, 32, 1)
        mh = pick(rng, 1, 30, 0.1)
        q = mh * cph * (th1 - th2)  # kW
        rise = pick(rng, 5, 20, 0.5)
        mc = round(q / (cpc * rise), 2)
        if mc <= 0:
            return None
        tc2 = tc1 + q / (mc * cpc)
        u = pick(rng, ur[0], ur[1], 5)
        rf = pick(rng, 0.0001, 0.0005, 0.00005)
    else:
        th1 = pick(rng, 140, 280, 1)
        th2 = th1 - pick(rng, 25, 100, 1)
        tc1 = pick(rng, 60, 90, 1)
        mh = pick(rng, 8000, 200000, 500)  # lb/h
        q = mh * cph * (th1 - th2)  # Btu/h
        rise = pick(rng, 8, 35, 1)
        gpm = round(q / (500 * rise))
        if gpm <= 0:
            return None
        mc = 500 * gpm
        tc2 = tc1 + q / (mc * cpc)
        u = pick(rng, ur[0], ur[1], 1)
        rf = pick(rng, 0.0005, 0.003, 0.0005)
    if th2 - tc1 < (5 if si else 9) or th1 - tc2 < (5 if si else 9):
        return None
    dt1, dt2 = th1 - tc2, th2 - tc1
    if abs(dt1 - dt2) < 0.5:
        return None
    lm = lmtd(dt1, dt2)
    shell = diff in ("hard", "expert")
    parallel = diff == "medium" and rng.random() < 0.4
    if parallel:
        if th2 - tc2 < (4 if si else 7):
            return None
        lm = lmtd(th1 - tc1, th2 - tc2)
    R = (th1 - th2) / (tc2 - tc1)
    P = (tc2 - tc1) / (th1 - tc1)
    F = 1.0
    if shell:
        try:
            F = f_one_shell(R, P)
        except (ValueError, ZeroDivisionError):
            return None
        if not 0.8 <= F <= 0.975:
            return None
    ud = 1 / (1 / u + rf) if shell else u
    area = q * (1000 if si else 1) / (ud * F * lm)
    # below a few square metres nobody builds a shell and tube unit, above a few hundred it is several shells
    if not (3 <= area <= 400 if si else 30 <= area <= 4000):
        return None

    qu = "kW" if si else "MBH"
    q_out = q if si else q / 1000
    au = "m^2" if si else "ft^2"
    uu = "W/m^2 K" if si else "Btu/h ft^2 F"
    rfu = "m^2 K/W" if si else "h ft^2 F/Btu"
    cpu = "kJ/kg K" if si else "Btu/lb F"
    rules = [
        ["duty", "Q = m cp (t_in - t_out) on the hot side; the cold outlet from the same Q on the cold side; "
                 "no losses"],
        ["LMTD", ("parallel flow: dT1 = Th,in - Tc,in, dT2 = Th,out - Tc,out" if parallel else
                  "counterflow terminal differences dT1 = Th,in - Tc,out, dT2 = Th,out - Tc,in") +
                 "; LMTD = (dT1 - dT2) / ln(dT1 / dT2)"],
    ]
    if shell:
        rules.append(["F", "one shell pass, two tube passes: R = (Th,in - Th,out) / (Tc,out - Tc,in), P = (Tc,out - "
                           "Tc,in) / (Th,in - Tc,in), F = sqrt(R^2 + 1) ln((1 - P) / (1 - P R)) / ((R - 1) ln((2 - P "
                           "(R + 1 - sqrt(R^2 + 1))) / (2 - P (R + 1 + sqrt(R^2 + 1)))))"])
        rules.append(["fouled U", "1/U_d = 1/U_clean + R_f (R_f is the total fouling resistance)"])
    rules.append(["area", "A = Q / (U F LMTD)" + (" with U = U_d" if shell else ", F = 1") +
                  ("; Q in W" if si else "; Q in Btu/h")])
    if not si:
        rules.append(["units", "cooling water: m (lb/h) = 500 x gpm; 1 MBH = 1,000 Btu/h"])

    if si:
        hot_flow = f"{fmt(mh)} kg/s"
        cold_flow = f"{fmt(mc)} kg/s" + (" (water 1000 kg/m^3)" if diff == "expert" else "")
        if diff == "expert" and rng.random() < 0.5:
            cold_flow = f"{fmt(round(mc * 3.6, 3))} m^3/h (water 1000 kg/m^3)"
            mc_exact = round(mc * 3.6, 3) / 3.6
            if abs(mc_exact - mc) > 1e-9:
                return None
    else:
        hot_flow = f"{fmt(mh)} lb/h"
        cold_flow = f"{fmt(gpm)} gpm"
    streams = [["hot", hot, hot_flow, fmt(cph), f"{fmt(th1)} in, {fmt(th2)} out"],
               ["cold", "cooling water", cold_flow, fmt(cpc), f"{fmt(tc1)} in"]]
    tables = [basis(rules), table(f"Table 1: streams (temperatures in {tu})",
                                  ["side", "fluid", "flow", f"cp {cpu}", "temperatures"], streams)]
    kind = ("one shell pass, two tube passes, cooling water in the tubes" if shell else
            "double pipe, parallel flow" if parallel else "double pipe, counterflow")
    memo = (f"Cool the {hot} with cooling water in a new exchanger ({kind}). Clean overall coefficient "
            f"U = {fmt(u)} {uu}.")
    if shell:
        memo += f" Design fouling resistance R_f = {fmt(rf)} {rfu}."
    work = {"q": q, "tc2": tc2, "lmtd": lm, "F": F, "area": area, "ud": ud}

    if diff == "easy":
        deliv = [f"the heat duty, in {qu}", f"the LMTD, in {tu}"]
        parts = [num_part("duty", q_out, qu), num_part("LMTD", lm, tu)]
    elif diff == "medium":
        deliv = [f"the heat duty, in {qu}", f"the cooling water outlet temperature, in {tu}",
                 f"the required heat transfer area, in {au}"]
        parts = [num_part("duty", q_out, qu), num_part("cold outlet", tc2, tu), num_part("area", area, au)]
    else:
        n = len(HX_MODELS)
        a = area * rng.uniform(0.45, 0.85)
        areas = []
        for _ in range(n):
            areas.append(round(a, 1) if si else round(a))
            a *= rng.uniform(1.15, 1.35)
        if not clear_of(area, areas, 0.02):
            return None
        ok = [i for i in range(n) if areas[i] >= area]
        if not ok:
            return None
        names = HX_MODELS[:n]
        if diff == "hard":
            rows = [[names[i], fmt(areas[i])] for i in range(n)]
            tables.append(table("Table 2: shell and tube exchangers, one shell pass, two tube passes (packet table)",
                                ["model", f"area {au}"], rows))
            rules.append(["pick", "smallest exchanger in Table 2 with area >= the required area"])
            tables[0] = basis(rules)
            k = ok[0]
            deliv = [f"the cooling water outlet temperature, in {tu}", "the LMTD correction factor F",
                     f"the required heat transfer area with fouling, in {au}", "the exchanger to select from Table 2"]
            parts = [num_part("cold outlet", tc2, tu), num_part("F", F, "-"), num_part("area", area, au),
                     pick_part("exchanger", names[k])]
            work["pick"] = names[k]
        else:
            vmax = 2.4 if si else 8.0
            vol = mc / 1000 if si else gpm * 0.13368 / 60  # m^3/s or ft^3/s
            d_in = rng.choice([15.75, 19.86]) if si else rng.choice([0.62, 0.782])
            tube_a = math.pi * (d_in / 1000 if si else d_in / 12) ** 2 / 4
            need_tubes = vol / (vmax * tube_a)
            tubes = []
            for i in range(n):
                t = need_tubes * (areas[i] / area) * rng.uniform(0.8, 1.25)
                tubes.append(max(4, round(t)))
            vel = [vol / (t * tube_a) for t in tubes]
            if not clear_of(vmax, vel, 0.02):
                return None
            ok = [i for i in range(n) if areas[i] >= area and vel[i] <= vmax]
            if not ok:
                return None
            k = ok[0]
            rows = [[names[i], fmt(areas[i]), str(tubes[i])] for i in range(n)]
            tables.append(table(f"Table 2: shell and tube exchangers, one shell pass, two tube passes, tube inside "
                                f"diameter {fmt(d_in)} {'mm' if si else 'in'} (packet table)",
                                ["model", f"area {au}", "tubes per pass"], rows))
            ch = mh * cph * (1000 if si else 1)
            cc = mc * cpc * (1000 if si else 1)
            cmin, cmax = min(ch, cc), max(ch, cc)
            ntu = u * areas[k] / cmin
            eps = eff_one_shell(ntu, cmin / cmax)
            q_clean = eps * cmin * (th1 - tc1)
            th2_clean = th1 - q_clean / ch
            rules.append(["pick", f"smallest exchanger in Table 2 with area >= the required area and tube velocity "
                                  f"(cooling water volume flow / (tubes per pass x tube bore area)) <= {fmt(vmax)} "
                                  f"{'m/s' if si else 'ft/s'}" + ("" if si else "; 1 gpm = 0.13368 ft^3/min")])
            rules.append(["rating", "effectiveness-NTU for one shell pass, two tube passes: NTU = U A / C_min, "
                                    "Cr = C_min / C_max, eps = 2 / (1 + Cr + sqrt(1 + Cr^2) (1 + exp(-NTU sqrt(1 + "
                                    "Cr^2))) / (1 - exp(-NTU sqrt(1 + Cr^2)))), Q = eps C_min (Th,in - Tc,in)"])
            tables[0] = basis(rules)
            first = next(i for i in range(n) if areas[i] >= area)
            work.update({"pick": names[k], "pushed": k != first, "th2_clean": th2_clean, "eps": eps})
            if th2_clean <= tc1 or th2_clean >= th2:
                return None
            memo += (" Once selected, rate the new exchanger clean (U = U_clean, the selected model's area) at the "
                     "same inlet temperatures and flows.")
            deliv = [f"the heat duty, in {qu}", f"the cooling water outlet temperature, in {tu}",
                     "the LMTD correction factor F", f"the required heat transfer area with fouling, in {au}",
                     "the exchanger to select from Table 2", f"the hot outlet temperature of the selected exchanger "
                     f"when clean, in {tu}"]
            parts = [num_part("duty", q_out, qu), num_part("cold outlet", tc2, tu), num_part("F", F, "-"),
                     num_part("area", area, au), pick_part("exchanger", names[k]),
                     num_part("clean hot outlet", th2_clean, tu)]
    return {"question": packet("process cooler E-101", memo, tables, deliv), "parts": parts, "work": work}


# --- shaft and rolling bearings

BEARING_SOURCE = (
    "ISO 281 basic rating life L10 = (C/P)^p million revolutions, p = 3 ball, 10/3 roller, L10h = 10^6 L10 / (60 n), "
    "P = X Fr + Y Fa with e, X, Y from Fa/C0, life modification a1 for reliability: "
    "https://www.tpibearings.co/wp-content/uploads/Deep_Groove_Ball_Bearings.pdf, "
    "https://mechsimulator.com/tools/bearing-life; shaft diameter by DE-Goodman and DE-ASME elliptic (Shigley "
    "eq. 7-8 and 7-12), Marin surface factor ka = a Sut^b: https://www.me.iitb.ac.in/~ramesh/courses/ME423/shafts.pdf, "
    "https://mechcodex.com/learn/machine-design/shaft-design"
)
# designation, bore mm, C kN, C0 kN: packet tables with plausible values, not a maker's catalog
BALL = [
    ("6205", 25, 14.0, 7.9), ("6206", 30, 19.5, 11.3), ("6305", 25, 22.5, 11.6), ("6207", 35, 25.5, 15.2),
    ("6306", 30, 28.0, 16.0), ("6208", 40, 30.5, 18.0), ("6209", 45, 33.0, 20.5), ("6307", 35, 34.0, 19.0),
    ("6210", 50, 36.0, 23.0), ("6308", 40, 41.0, 24.0), ("6211", 55, 44.0, 29.0), ("6212", 60, 52.0, 36.0),
    ("6309", 45, 54.0, 31.5), ("6213", 65, 57.5, 40.0), ("6310", 50, 62.0, 38.0), ("6214", 70, 63.5, 45.0),
    ("6215", 75, 66.5, 49.0), ("6311", 55, 72.0, 45.0), ("6312", 60, 81.0, 52.0), ("6313", 65, 92.0, 60.0),
    ("6314", 70, 104.0, 68.0),
]
ROLLER = [
    ("NU205", 25, 28.0, 27.0), ("NU206", 30, 38.0, 36.0), ("NU305", 25, 41.0, 35.0), ("NU207", 35, 50.0, 48.0),
    ("NU306", 30, 52.0, 48.0), ("NU208", 40, 60.0, 55.0), ("NU209", 45, 63.0, 64.0), ("NU307", 35, 65.0, 63.0),
    ("NU210", 50, 67.0, 69.0), ("NU308", 40, 82.0, 78.0), ("NU211", 55, 85.0, 95.0), ("NU212", 60, 96.0, 102.0),
    ("NU309", 45, 100.0, 100.0), ("NU310", 50, 112.0, 116.0), ("NU213", 65, 120.0, 125.0),
    ("NU311", 55, 140.0, 150.0), ("NU312", 60, 152.0, 168.0),
]
# Fa/C0, e, Y (X = 0.56 when Fa/Fr > e), single row deep groove, packet table after ISO 281 style values
XY = [(0.014, 0.19, 2.30), (0.028, 0.22, 1.99), (0.056, 0.26, 1.71), (0.084, 0.28, 1.55), (0.11, 0.30, 1.45),
      (0.17, 0.34, 1.31), (0.28, 0.38, 1.15), (0.42, 0.42, 1.04), (0.56, 0.44, 1.00)]
A1 = [(90, 1.0), (95, 0.64), (96, 0.55), (97, 0.47), (98, 0.37), (99, 0.25)]


def e_y(fa_c0):
    for a, b in zip(XY, XY[1:]):
        if a[0] <= fa_c0 <= b[0]:
            return lin(fa_c0, a[0], b[0], a[1], b[1]), lin(fa_c0, a[0], b[0], a[2], b[2])
    raise ValueError(fa_c0)


def equivalent_load(fr, fa, c0):
    """Deep groove ball bearing: (P, e, X, Y). fr, fa and c0 in one unit."""
    if fa == 0:
        return fr, None, 1.0, 0.0
    e, y = e_y(fa / c0)
    if fa / fr <= e:
        return fr, e, 1.0, 0.0
    return 0.56 * fr + y * fa, e, 0.56, y


def life_hours(c, p, n, exp=3.0):
    return (c / p) ** exp * 1e6 / (60 * n)


def required_c(p, n, hours, exp=3.0):
    return p * (60 * n * hours / 1e6) ** (1 / exp)


def _ab(ma, mm, ta, tm, kf, kfs):
    a = math.sqrt(4 * (kf * ma) ** 2 + 3 * (kfs * ta) ** 2)
    b = math.sqrt(4 * (kf * mm) ** 2 + 3 * (kfs * tm) ** 2)
    return a, b


def de_goodman(ma, tm, se, sut, kf=1.0, kfs=1.0, n=1.0, mm=0.0, ta=0.0):
    """Solid shaft diameter by DE-Goodman (Shigley 7-8), in the length unit of the inputs. For a rotating shaft with
    steady torque Mm = Ta = 0."""
    a, b = _ab(ma, mm, ta, tm, kf, kfs)
    return (16 * n / math.pi * (a / se + b / sut)) ** (1 / 3)


def de_elliptic(ma, tm, se, sy, kf=1.0, kfs=1.0, n=1.0, mm=0.0, ta=0.0):
    """DE-ASME elliptic (Shigley 7-12)."""
    a, b = _ab(ma, mm, ta, tm, kf, kfs)
    return (16 * n / math.pi * math.sqrt((a / se) ** 2 + (b / sy) ** 2)) ** (1 / 3)


@task("bearing_packet", "mechanical", BEARING_SOURCE, DIFFICULTIES)
def bearing_packet(rng, diff):
    return _retry(_bearing, rng, diff)


def _bearing_table(rng, rows, k=10):
    shown = sorted(rng.sample(rows, k), key=lambda r: r[2])
    return shown


def _bearing(rng, diff):
    si = rng.random() < 0.5
    roller = diff in ("easy", "hard") and rng.random() < 0.4
    cat = ROLLER if roller else BALL
    exp = 10 / 3 if roller else 3.0
    kind = "cylindrical roller" if roller else "single row deep groove ball"
    n = pick(rng, 300, 3000, 10)
    hours = rng.choice([8000, 10000, 12000, 15000, 20000, 25000, 30000, 40000, 50000])
    fu = "kN" if si else "lbf"
    to_kn = (lambda f: f) if si else (lambda f: f * LBF_N / 1000)
    rules = []
    tables = []
    work = {}

    if diff in ("easy", "medium"):
        fr = pick(rng, 1.5, 12, 0.1) if si else pick(rng, 300, 2700, 10)
        fa = 0.0
        if diff == "medium":
            fa = round(fr * rng.uniform(0.2, 0.9), 1 if si else -1)
        shown = _bearing_table(rng, cat, 9)
        rules.append(["life", f"L10 = (C/P)^{'(10/3)' if roller else '3'} million revolutions; "
                              "L10h = 10^6 L10 / (60 n), n in rev/min; "
                              f"C_req = P (60 n L10h / 10^6)^(1/{'(10/3)' if roller else '3'})"])
        if not si:
            rules.append(["units", "Table 2 ratings are in kN: 1 lbf = 4.448222 N"])
        if diff == "easy":
            p = to_kn(fr)
            creq = required_c(p, n, hours, exp)
            cs = [r[2] for r in shown]
            if not clear_of(creq, cs, 0.02) or creq > cs[-1] or creq < cs[0]:
                return None
            best = next(r for r in shown if r[2] >= creq)
            rules.append(["pick", "the first bearing in Table 2 (ascending C) with C >= C_req; pure radial load, "
                                  "P = Fr"])
            memo = (f"Size the {kind} bearings for a fan shaft running at {fmt(n)} rev/min with a required basic "
                    f"rating life L10h of {fmt(hours)} h. Radial load on the more heavily loaded bearing Fr = "
                    f"{fmt(fr)} {fu}, no axial load.")
            deliv = ["the required basic dynamic load rating C_req, in kN", "the bearing to select from Table 2"]
            parts = [num_part("C_req", creq, "kN"), pick_part("bearing", best[0])]
            work.update({"creq": creq, "pick": best[0]})
        else:
            row = rng.choice(shown[2:-1])
            frk, fak = to_kn(fr), to_kn(fa)
            try:
                p, e, x, y = equivalent_load(frk, fak, row[3])
            except ValueError:
                return None
            if not clear_of(fak / frk, [e], 0.03):
                return None
            l10h = life_hours(row[2], p, n)
            creq = required_c(p, n, hours)
            rules.append(["equivalent load", "P = X Fr + Y Fa; e and Y from Table 3 at Fa/C0 by linear interpolation; "
                                             "if Fa/Fr <= e then X = 1, Y = 0, else X = 0.56 and Y from Table 3"])
            memo = (f"Check bearing {row[0]} ({kind}) on a pump shaft at {fmt(n)} rev/min: radial load Fr = {fmt(fr)} "
                    f"{fu}, axial load Fa = {fmt(fa)} {fu}. Required L10h is {fmt(hours)} h.")
            deliv = ["the equivalent dynamic load P, in kN", f"the L10h life of {row[0]}, in h",
                     "the basic dynamic load rating needed for the required life at this P, in kN"]
            parts = [num_part("P", p, "kN"), num_part("L10h", l10h, "h"), num_part("C_req", creq, "kN")]
            work.update({"P": p, "e": e, "X": x, "Y": y})
        tables.append(table(f"Table 2: {kind} bearings, ascending C (packet table)", ["bearing", "bore mm", "C kN",
                                                                                     "C0 kN"],
                            [[r[0], r[1], fmt(r[2]), fmt(r[3])] for r in shown]))
        if diff == "medium":
            tables.append(table("Table 3: e and Y for single row deep groove ball bearings (packet table)",
                                ["Fa/C0", "e", "Y"], [[fmt(a), fmt(b), fmt(c)] for a, b, c in XY]))
        return {"question": packet("shaft bearings", memo, [basis(rules)] + tables, deliv), "parts": parts,
                "work": work}

    # hard and expert: shaft on two bearings A and B, one gear between them
    if si:
        span = pick(rng, 200, 700, 10)  # mm
        a = round(span * pick(rng, 0.25, 0.45, 0.01))
        f = pick(rng, 2, 25, 0.1) * 1000  # N
        power = pick(rng, 5, 150, 0.5)  # kW
        torque = 60 * power * 1000 / (2 * math.pi * n) * 1000  # N mm
        sut = pick(rng, 500, 900, 10)
        sy = round(sut * pick(rng, 0.6, 0.85, 0.01))
        lu, mu, su = "mm", "N m", "MPa"
    else:
        span = pick(rng, 8, 28, 0.5)  # in
        a = round(span * pick(rng, 0.25, 0.45, 0.01), 1)
        f = pick(rng, 500, 5500, 10)  # lbf
        power = pick(rng, 5, 200, 0.5)  # hp
        torque = 63025 * power / n  # lbf in
        sut = pick(rng, 75, 130, 1) * 1000  # psi
        sy = round(sut * pick(rng, 0.6, 0.85, 0.01), -2)
        lu, mu, su = "in", "lbf in", "kpsi"
    b = span - a
    ra, rb = f * b / span, f * a / span
    ma = f * a * b / span  # N mm or lbf in
    nd = rng.choice([1.5, 1.8, 2.0, 2.5])
    criterion = rng.choice(["DE-Goodman", "DE-ASME elliptic"])
    if diff == "hard":
        se = round(sut * pick(rng, 0.25, 0.4, 0.01), -1 if si else -2)
        kf, kfs = pick(rng, 1.4, 2.2, 0.1), pick(rng, 1.2, 1.8, 0.1)
    else:
        # Marin: ka = a Sut^b machined, kb assumed, kc kd = 1, ke for reliability
        aa = 4.51 if si else 2.70
        sut_u = sut if si else sut / 1000
        ka = aa * sut_u ** -0.265
        kb = rng.choice([0.8, 0.82, 0.85, 0.87])
        ke = rng.choice([1.0, 0.897, 0.868, 0.814])
        se = ka * kb * ke * 0.5 * sut
        kt, kts = pick(rng, 1.6, 2.7, 0.1), pick(rng, 1.3, 2.2, 0.1)
        q, qs = pick(rng, 0.7, 0.9, 0.01), pick(rng, 0.75, 0.95, 0.01)
        kf, kfs = 1 + q * (kt - 1), 1 + qs * (kts - 1)
    if criterion == "DE-Goodman":
        d = de_goodman(ma, torque, se, sut, kf, kfs, nd)
    else:
        d = de_elliptic(ma, torque, se, sy, kf, kfs, nd)
    d_mm = d if si else d * IN_MM
    if not 22 <= d_mm <= 72:
        return None
    rules.append(["reactions", "simply supported at bearing centres A and B: R_A = F (L - a) / L, R_B = F a / L, "
                               "moment at the gear M = F a (L - a) / L"])
    rules.append(["torque", "T = P / omega" + (", omega = 2 pi n / 60" if si else "; T (lbf in) = 63,025 hp / n")])
    if criterion == "DE-Goodman":
        rules.append(["shaft", "rotating shaft: Ma = M fully reversed, Tm = T steady, Mm = Ta = 0; "
                               "DE-Goodman: d = (16 nd / pi (2 Kf Ma / Se + sqrt(3) Kfs Tm / Sut))^(1/3)"])
    else:
        rules.append(["shaft", "rotating shaft: Ma = M fully reversed, Tm = T steady, Mm = Ta = 0; "
                               "DE-ASME elliptic: d = (16 nd / pi sqrt(4 (Kf Ma / Se)^2 + 3 (Kfs Tm / Sy)^2))^(1/3)"])
    if diff == "expert":
        rules.append(["endurance", f"Se = ka kb kc kd ke 0.5 Sut; ka = {fmt(aa)} Sut^-0.265 (machined, Sut in "
                                   f"{'MPa' if si else 'kpsi'}); kb = {fmt(kb)} (assumed); kc = kd = 1; "
                                   f"ke = {fmt(ke)}"])
        rules.append(["notch", "Kf = 1 + q (Kt - 1), Kfs = 1 + qs (Kts - 1)"])
    rules.append(["seat", "uniform shaft: every bearing bore must be >= the required shaft diameter at the gear" +
                  ("" if si else " (1 in = 25.4 mm)")])
    p_exp = "(10/3)" if roller else "3"
    life_rule = f"L10 = (C/P)^{p_exp} million revolutions; L10h = 10^6 L10 / (60 n), n in rev/min"
    if diff == "hard":
        life_rule += f"; C_req = P (60 n L10h / 10^6)^(1/{p_exp})"
    rules.append(["life", life_rule])
    if not si:
        rules.append(["units", "bearing ratings are in kN: 1 lbf = 4.448222 N"])

    shown = _bearing_table(rng, cat, 10)
    cs = [r[2] for r in shown]
    if not clear_of(d_mm, sorted({r[1] for r in shown}), 0.02):
        return None
    f_text = f"{fmt(f / 1000)} kN" if si else f"{fmt(f)} lbf"
    p_text = f"{fmt(power)} kW" if si else f"{fmt(power)} hp"
    memo = (f"Countershaft at {fmt(n)} rev/min transmitting {p_text}. Bearing centres A and B are L = {fmt(span)} {lu} "
            f"apart; the gear sits a = {fmt(a)} {lu} from A and puts a radial load F = {f_text} on the shaft. Shaft "
            f"steel Sut = {fmt(sut if si else sut / 1000)} {su}, Sy = {fmt(sy if si else sy / 1000)} {su}; design "
            f"factor nd = {fmt(nd)}.")
    m_out = ma / 1000 if si else ma
    d_out = d
    if diff == "hard":
        memo += (f" At the gear Se = {fmt(se if si else se / 1000)} {su} (fully corrected), Kf = {fmt(kf)}, "
                 f"Kfs = {fmt(kfs)}. Both bearings are {kind}, the same size, with L10h >= {fmt(hours)} h.")
        fr = max(ra, rb)
        p = to_kn(fr / 1000 if si else fr)
        creq = required_c(p, n, hours, exp)
        if not clear_of(creq, cs, 0.02):
            return None
        ok = [r for r in shown if r[1] >= d_mm and r[2] >= creq]
        if not ok:
            return None
        best = ok[0]
        first = next((r for r in shown if r[2] >= creq), None)
        rules.append(["pick", "first bearing in Table 2 (ascending C) with C >= C_req and bore >= the shaft diameter; "
                              "size both bearings for the larger reaction, pure radial load P = Fr"])
        tables.append(table(f"Table 2: {kind} bearings, ascending C (packet table)", ["bearing", "bore mm", "C kN"],
                            [[r[0], r[1], fmt(r[2])] for r in shown]))
        deliv = [f"the bending moment at the gear, in {mu}", f"the minimum shaft diameter at the gear by {criterion}, "
                 f"in {lu}", "the required basic dynamic load rating C_req, in kN",
                 "the bearing to select from Table 2"]
        parts = [num_part("M", m_out, mu), num_part("d", d_out, lu), num_part("C_req", creq, "kN"),
                 pick_part("bearing", best[0])]
        work.update({"d_mm": d_mm, "creq": creq, "pick": best[0], "pushed": first is not best})
        return {"question": packet("countershaft bearings", memo, [basis(rules)] + tables, deliv), "parts": parts,
                "work": work}

    # expert: the locating bearing at B also takes the helical gear thrust; reliability above 90%
    fa = round(f * pick(rng, 0.15, 0.5, 0.01), -1 if si else 0)
    rel, a1 = rng.choice(A1[1:])
    memo += (f" At the gear shoulder Kt = {fmt(kt)}, Kts = {fmt(kts)}, notch sensitivity q = {fmt(q)}, "
             f"qs = {fmt(qs)}. Bearing B is the locating bearing: it carries R_B and the full gear thrust Fa = "
             f"{fmt(fa / 1000) + ' kN' if si else fmt(fa) + ' lbf'}. Size bearing B ({kind}) for "
             f"{fmt(hours)} h at {fmt(rel)}% reliability.")
    frk, fak = to_kn(rb / 1000 if si else rb), to_kn(fa / 1000 if si else fa)
    rules.append(["equivalent load", "P = X Fr + Y Fa; e and Y from Table 3 at Fa/C0 of that bearing by linear "
                                     "interpolation; if Fa/Fr <= e then X = 1, Y = 0, else X = 0.56"])
    rules.append(["reliability", f"adjusted life L_na = a1 L10h, a1 = {fmt(a1)} for {fmt(rel)}% reliability"])
    rules.append(["pick", "go down Table 2 in order, skipping bores below the shaft diameter; for each bearing "
                          "work out P with its own C0, then L_na; select the first with L_na >= the required hours"])
    best = None
    pushed = False
    for r in shown:
        if r[1] < d_mm:
            continue
        try:
            p, e, x, y = equivalent_load(frk, fak, r[3])
        except ValueError:
            return None
        if not clear_of(fak / frk, [e], 0.03):
            return None
        lna = a1 * life_hours(r[2], p, n)
        if not clear_of(lna, [hours], 0.03):
            return None
        if lna >= hours:
            best = (r, p, lna)
            break
        pushed = True
    if best is None:
        return None
    r, p, lna = best
    tables.append(table(f"Table 2: {kind} bearings, ascending C (packet table)",
                        ["bearing", "bore mm", "C kN", "C0 kN"],
                        [[x[0], x[1], fmt(x[2]), fmt(x[3])] for x in shown]))
    tables.append(table("Table 3: e and Y (packet table)", ["Fa/C0", "e", "Y"],
                        [[fmt(a_), fmt(b_), fmt(c_)] for a_, b_, c_ in XY]))
    se_out = se if si else se / 1000
    deliv = [f"the bending moment at the gear, in {mu}", f"the fully corrected endurance limit Se, in {su}",
             f"the minimum shaft diameter at the gear by {criterion}, in {lu}",
             "the equivalent dynamic load P on the selected bearing B, in kN", "the bearing B to select from Table 2",
             "the adjusted life L_na of the selected bearing, in h"]
    parts = [num_part("M", m_out, mu), num_part("Se", se_out, su), num_part("d", d_out, lu), num_part("P", p, "kN"),
             pick_part("bearing", r[0]), num_part("L_na", lna, "h")]
    work.update({"d_mm": d_mm, "pick": r[0], "pushed": pushed, "kf": kf, "kfs": kfs})
    return {"question": packet("countershaft bearings", memo, [basis(rules)] + tables, deliv), "parts": parts,
            "work": work}
