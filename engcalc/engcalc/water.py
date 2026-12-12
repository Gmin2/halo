"""Water resources and environmental packets: a water treatment train, an activated sludge plant, NRCS TR-55 runoff
and a Hazen-Williams pump and pipe system.

Each prompt carries its design basis (Table 0) with every equation, constant, interpolation and pick rule, so one
answer follows from the prompt alone. Viscosity, CT, curve number, catalog and size tables are packet tables.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, interp_rows, num_part, packet, pick_part, table

G = 9.81
GAMMA_US = 62.4
GAL_FT3 = 7.48052
GPM_MGD = 694.444
GPM_CFS = 448.831
LB_MG = 8.34  # lb per (MG x mg/L)
M3_GAL = 264.172


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


def clear_of_int(x, margin):
    """True when x is not within margin (relative) of a whole number, so a ceiling cannot flip."""
    lo, hi = math.floor(x), math.ceil(x)
    return all(abs(x - e) > margin * x for e in (lo, hi))


def next_up(x, sizes):
    return next(s for s in sizes if s >= x)


# --- water treatment: rapid mix, flocculation, settling, filters, chlorine CT

TREAT_SOURCE = (
    "velocity gradient G = sqrt(P / (mu V)) (https://uomus.edu.iq/img/lectures21/MUCLecture_2023_92652859.pdf, "
    "https://www.ajdesigner.com/flocculation); overflow rate Q / As, filters with one bed out of service, CT = C T10, "
    "T10 = BF V / Q (https://www.pengtechnicalexam.ca/guides/water-and-wastewater-treatment); EPA SWTR Guidance "
    "Manual log inactivation = 3 CTcalc / CT99.9 (https://wateroperatorcert.com/calculators/chlorine-ct-log-inactivation); "
    "Ten States Standards style limits stated in the packet"
)
VISC_SI = [(5, 1.519), (10, 1.307), (15, 1.138), (20, 1.002), (25, 0.890)]  # deg C, mPa s
VISC_US = [(41, 3.173), (50, 2.730), (59, 2.377), (68, 2.093), (77, 1.859)]  # deg F, 1e-5 lb s/ft^2
CT_TEMPS = [0.5, 5, 10, 15, 20, 25]
CT_PH = [6.0, 6.5, 7.0, 7.5, 8.0]
# packet table for 3-log Giardia by free chlorine, smooth in pH and temperature, near the EPA magnitudes
CT3 = {t: [round(0.8 * ph ** 2.69 * 0.933 ** (t - 5)) for ph in CT_PH] for t in CT_TEMPS}
PLANS = [("Plan A", 0.1, "no baffles"), ("Plan B", 0.3, "inlet baffle only"),
         ("Plan C", 0.5, "inlet and outlet baffles, some intra-basin baffles"), ("Plan D", 0.7, "serpentine baffles")]


def g_power(g, mu, v):
    """Water power from the velocity gradient, P = G^2 mu V (W with SI, ft lb/s with US)."""
    return g * g * mu * v


def velocity_gradient(p, mu, v):
    return math.sqrt(p / (mu * v))


def ct_table_value(temp_c, ph):
    """3-log CT from the packet table: linear in temperature, pH column at or above the pH."""
    col = next(i for i, x in enumerate(CT_PH) if x >= ph - 1e-9)
    return interp_rows([(t, CT3[t][col]) for t in CT_TEMPS], temp_c)[0]


def log_inactivation(c, t10, ct3):
    return 3 * c * t10 / ct3


def filters_needed(area_in_service, max_bed):
    beds = math.ceil(area_in_service / max_bed - 1e-9)
    return beds + 1, area_in_service / beds


@task("treatment_packet", "civil", TREAT_SOURCE, DIFFICULTIES)
def treatment_packet(rng, diff):
    return _retry(_treatment, rng, diff)


def _treatment(rng, diff):
    si = rng.random() < 0.5
    expert = diff == "expert"
    u = ({"q": "m^3/d", "v": "m^3", "p": "kW", "len": "m", "sor": "m/d", "rate": "m/h", "area": "m^2"} if si else
         {"q": "MGD", "v": "ft^3", "p": "hp", "len": "ft", "sor": "gpm/ft^2", "rate": "gpm/ft^2", "area": "ft^2"})
    work = {}
    if si:
        q = pick(rng, 8000, 120000, 500)
        qs = q / 86400
        temp = pick(rng, 5, 25, 5 if diff in ("easy", "medium") else 1)
        mu = interp_rows(VISC_SI, temp)[0] / 1000
        temp_c = temp
    else:
        q = pick(rng, 2, 30, 0.1)
        qs = q * 1e6 / GAL_FT3 / 86400
        temp = pick(rng, 41, 77, 9 if diff in ("easy", "medium") else 1)
        mu = interp_rows(VISC_US, temp)[0] * 1e-5
        temp_c = (temp - 32) / 1.8
    t_rm = pick(rng, 20, 60, 5)
    g_rm = pick(rng, 600, 1000, 50)
    v_rm = qs * t_rm
    p_w = g_power(g_rm, mu, v_rm)
    p_out = p_w / 1000 if si else p_w / 550
    if not (0.3 <= p_out <= 80 if si else 0.4 <= p_out <= 100):
        return None
    eff = pick(rng, 0.7, 0.85, 0.01) if expert else 1.0
    work.update({"mu": mu, "v_rm": v_rm, "p": p_out})

    rules = [["rapid mix", "one basin takes the whole design flow; volume V = Q x detention time; water power P = "
                           "G^2 mu V" + (" (W with mu in Pa s, V in m^3)" if si else
                                         " (ft lb/s with mu in lb s/ft^2, V in ft^3; 1 hp = 550 ft lb/s)")
              + (f"; motor input = P / {fmt(eff)} (mixer and drive efficiency)" if expert else "")],
             ["viscosity", "Table 1, linear between the temperatures either side"]]
    vis = VISC_SI if si else VISC_US
    tables = [table("Table 1: water viscosity (packet table)",
                    ["water temp " + ("°C" if si else "°F"), "mu " + ("mPa s" if si else "1e-5 lb s/ft^2")],
                    [[t, fmt(m)] for t, m in vis])]
    q_text = f"{fmt(q)} {u['q']}"
    if expert:
        q_text = f"{fmt(round(qs * 1000, 1))} L/s" if si else f"{fmt(q)} MGD"
        qs = round(qs * 1000, 1) / 1000 if si else qs
        q = qs * 86400 if si else q
        v_rm = qs * t_rm
        p_w = g_power(g_rm, mu, v_rm)
        p_out = p_w / 1000 if si else p_w / 550
    avg = q * pick(rng, 0.55, 0.75, 0.01)
    memo = (f"Conventional surface water plant, maximum day flow {q_text} (average day {fmt(round(avg, 1))} "
            f"{u['q']}; all units are sized on the maximum day flow unless stated). Water temperature "
            f"{fmt(temp)} {'°C' if si else '°F'}. Rapid mix: detention {fmt(t_rm)} s at G = {fmt(g_rm)} 1/s.")

    deliverables, parts = [], []
    if diff == "easy":
        deliverables = [f"the rapid mix basin volume, in {u['v']}", f"the water power input P, in {u['p']}"]
        parts = [num_part("V", v_rm, u["v"]), num_part("P", p_out, u["p"])]
        return {"question": packet("water treatment plant, rapid mix", memo, [basis(rules)] + tables, deliverables),
                "parts": parts, "work": work}

    if expert:
        deliverables.append(f"the rapid mix motor input power, in {u['p']}")
        parts.append(num_part("P motor", p_out / eff, u["p"]))
    else:
        deliverables.append(f"the rapid mix water power P, in {u['p']}")
        parts.append(num_part("P", p_out, u["p"]))

    if diff in ("medium", "expert"):
        nf = rng.choice([2, 3, 4])
        if si:
            dims = (pick(rng, 12, 40, 0.5), pick(rng, 8, 20, 0.5), pick(rng, 3.5, 5, 0.1))
        else:
            dims = (pick(rng, 40, 130, 1), pick(rng, 25, 65, 1), pick(rng, 12, 16, 0.5))
        vf = nf * dims[0] * dims[1] * dims[2]
        tf = vf / qs  # s
        if not 15 * 60 <= tf <= 45 * 60:
            return None
        gf = pick(rng, 20, 70, 5)
        gt = gf * tf
        memo += (f" Flocculation: {nf} basins in parallel, each {fmt(dims[0])} x {fmt(dims[1])} {u['len']} in plan "
                 f"with {fmt(dims[2])} {u['len']} water depth, mean G = {fmt(gf)} 1/s.")
        rules.append(["flocculation", "detention t = total basin volume / Q (in s); Camp number Gt = G x t"])
        deliverables.append("the flocculation Gt value (dimensionless)")
        parts.append(num_part("Gt", gt, "dimensionless"))
        work["gt"] = gt

    if diff in ("medium", "hard"):
        ns = rng.choice([2, 3, 4, 5, 6])
        if si:
            ls, ws = pick(rng, 30, 100, 1), pick(rng, 8, 25, 0.5)
            sor = q / (ns * ls * ws)
            ok = 20 <= sor <= 60
        else:
            ls, ws = pick(rng, 100, 330, 5), pick(rng, 25, 80, 1)
            sor = q * GPM_MGD / (ns * ls * ws)
            ok = 0.35 <= sor <= 1.0
        if not ok:
            return None
        memo += (f" Sedimentation: {ns} rectangular basins in parallel, each {fmt(ls)} {u['len']} long and {fmt(ws)} "
                 f"{u['len']} wide.")
        rules.append(["sedimentation", "surface overflow rate = Q / total water surface area"
                      + (" (1 MGD = 694.444 gpm)" if not si else "")])
        deliverables.append(f"the sedimentation surface overflow rate, in {u['sor']}")
        parts.append(num_part("SOR", sor, u["sor"]))
        work["sor"] = sor

    if diff == "medium":
        return {"question": packet("water treatment plant, pretreatment", memo, [basis(rules)] + tables, deliverables),
                "parts": parts, "work": work}

    # filters
    if si:
        vmax, amax = pick(rng, 5, 12, 0.5), pick(rng, 30, 100, 5)
        need = q / 24 / vmax
    else:
        vmax, amax = pick(rng, 2, 6, 0.5), pick(rng, 300, 1000, 50)
        need = q * GPM_MGD / vmax
    ratio = need / amax
    if not clear_of_int(ratio, 0.02):
        return None
    n_filt, bed = filters_needed(need, amax)
    if not 3 <= n_filt <= 14:
        return None
    rate_all = vmax * (n_filt - 1) / n_filt
    rules.append(["filters", f"identical beds; with one bed out of service for backwash the rest carry Q at no more "
                             f"than {fmt(vmax)} {u['rate']}, and no bed larger than {fmt(amax)} {u['area']}; use the "
                             "fewest beds that meet both, each bed = (area needed in service) / (beds in service)"])
    deliverables.append("the total number of filters, including the one in backwash")
    parts.append(num_part("filters", float(n_filt), "filters", 0.001))
    work.update({"n_filt": n_filt, "ratio": ratio})
    if expert:
        deliverables.append(f"the filtration rate with all filters in service, in {u['rate']}")
        parts.append(num_part("rate", rate_all, u["rate"], 0.003))

    # chlorine contact
    if si:
        vol = pick(rng, 500, 8000, 10)
        q_ph = q * pick(rng, 1.2, 1.8, 0.05)
        q_ph_min = q_ph / 1440
        vol_text = f"{fmt(vol)} m^3"
        ph_text = f"{fmt(round(q_ph / 24))} m^3/h" if expert else None
        if expert:
            q_ph_min = round(q_ph / 24) / 60
    else:
        vol = pick(rng, 100000, 2000000, 5000)
        q_ph = q * pick(rng, 1.2, 1.8, 0.05)
        q_ph_min = q_ph * GPM_MGD
        vol_text = f"{fmt(vol)} gal"
        ph_text = f"{fmt(round(q_ph_min))} gpm" if expert else None
        if expert:
            q_ph_min = round(q_ph_min)
    hdt = vol / q_ph_min  # min: m^3 over m^3/min, or gal over gpm
    c = pick(rng, 0.6, 2.0, 0.1)
    ph = pick(rng, 6.0, 8.0, 0.1)
    ct3 = ct_table_value(temp_c, ph)
    if not 0.5 <= temp_c <= 25:
        return None
    rules.append(["CT", "T10 = BF x V / Q at the peak hourly flow (min); CTcalc = C x T10 with C the residual at the "
                        "clearwell outlet; log inactivation = 3 x CTcalc / CT99.9 (linear, EPA ratio method)"])
    rules.append(["CT table", "Table 2 (°C" + ("" if si else ", °C = (°F - 32) / 1.8") + "): linear between the "
                              "temperature rows either side; use the pH column at or above the measured pH"])
    tables.append(table("Table 2: CT99.9 for 3-log Giardia, free chlorine, mg min/L (packet table)",
                        ["temp °C"] + [f"pH {fmt(p)}" for p in CT_PH],
                        [[fmt(t)] + CT3[t] for t in CT_TEMPS]))
    if not expert:
        if not si:
            temp_c = round(temp_c, 1)  # the CT temperature is printed to 0.1 °C
            ct3 = ct_table_value(temp_c, ph)
        bf = rng.choice(PLANS)[1]
        t10 = bf * hdt
        logi = log_inactivation(c, t10, ct3)
        if not 0.2 <= logi <= 5:
            return None
        if not si:
            memo += f" Water temperature for the CT table: {fmt(round(temp_c, 1))} °C."
        memo += (f" Clearwell: {vol_text}, baffling factor BF = {fmt(bf)}, peak hourly flow {fmt(round(q_ph / q, 2))} x "
                 f"maximum day, free chlorine residual {fmt(c)} mg/L at pH {fmt(ph)}.")
        deliverables.append("the Giardia log inactivation credit from chlorine in the clearwell (log units)")
        parts.append(num_part("log", logi, "log"))
        work.update({"ct3": ct3, "t10": t10})
        return {"question": packet("water treatment plant, filters and CT", memo, [basis(rules)] + tables,
                                   deliverables), "parts": parts, "work": work}

    credit = rng.choice([2.0, 2.5])
    req = 3.0 - credit
    # size the clearwell so each plan is the answer about as often as the others
    target = rng.randrange(4)
    bfs = [bf for _, bf, _ in PLANS]
    top = 2.5 if target == 0 else 0.96 * bfs[target] / bfs[target - 1]
    f = pick(rng, 1.04, top, 0.01)
    vol = f * req * ct3 / (3 * c * bfs[target]) * q_ph_min
    vol = round(vol, -1) if si else round(vol, -3)
    if not (300 <= vol <= 15000 if si else 80000 <= vol <= 4000000):
        return None
    vol_text = f"{fmt(vol)} m^3" if si else f"{fmt(vol)} gal"
    hdt = vol / q_ph_min
    logs = [log_inactivation(c, bf * hdt, ct3) for bf in bfs]
    if not clear_of(req, logs, 0.03):
        return None
    best = next(k for k, x in enumerate(logs) if x >= req)
    if best != target:
        return None
    costs = [0]
    for _ in PLANS[1:]:
        costs.append(costs[-1] + pick(rng, 40, 120, 5) * 1000)
    memo += (f" Clearwell: {vol_text}; peak hourly flow {ph_text}; free chlorine residual {fmt(c)} mg/L at pH "
             f"{fmt(ph)}. Filtration earns {fmt(credit)}-log Giardia removal; the plant needs 3.0-log in total, so "
             "chlorine must supply the rest.")
    rules.append(["clearwell plan", "the cheapest plan in Table 3 whose log inactivation meets the requirement"])
    tables.append(table("Table 3: clearwell baffling plans", ["plan", "baffling", "BF", "added cost $"],
                        [[n, d, fmt(bf), f"{costs[k]:,}"] for k, (n, bf, d) in enumerate(PLANS)]))
    deliverables.append("the Giardia log inactivation with the chosen plan (log units)")
    parts.append(num_part("log", logs[best], "log"))
    deliverables.append("the clearwell plan to build (give its designation)")
    parts.append(pick_part("plan", PLANS[best][0]))
    work.update({"ct3": ct3, "logs": logs, "req": req, "plan": PLANS[best][0]})
    return {"question": packet("water treatment plant", memo, [basis(rules)] + tables, deliverables),
            "parts": parts, "work": work}


# --- activated sludge: kinetics, volume, wasting, oxygen, secondary clarifier

SLUDGE_SOURCE = (
    "complete-mix activated sludge (Metcalf and Eddy): S = Ks (1 + kd SRT) / (SRT (mu_m - kd) - 1), "
    "X V = Y Q (S0 - S) SRT / (1 + kd SRT), Px = Y Q (S0 - S) / (1 + kd SRT), O2 = Q (S0 - S) / f - 1.42 Px "
    "(https://web.iitd.ac.in/~arunku/files/CVL212_Y17/sampleWWQuestions.pdf, "
    "https://mcba.co.uk/water-treatment-systems/activated-sludge-process-design); wasting from the return line "
    "(https://www.pengtechnicalexam.ca/guides/water-and-wastewater-treatment); clarifier area by overflow and solids "
    "loading (https://spans.co.in/tools/secondary-clarifier-sizing)"
)
DIAM_SI = [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35, 38, 40, 45]
DIAM_US = [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 100, 110, 120, 130, 140]


def effluent_s(ks, mu_m, kd, srt):
    return ks * (1 + kd * srt) / (srt * (mu_m - kd) - 1)


def biomass_production(y, q, s0, s, kd, srt):
    """Px in the units of q x concentration per day (g/d with m^3/d and mg/L)."""
    return y * q * (s0 - s) / (1 + kd * srt)


def waste_from_return(px, q, xe, xr):
    """Qw from Qw Xr + (Q - Qw) Xe = Px."""
    return (px - q * xe) / (xr - xe)


def return_ratio(x, xr):
    return x / (xr - x)


@task("sludge_packet", "civil", SLUDGE_SOURCE, DIFFICULTIES)
def sludge_packet(rng, diff):
    return _retry(_sludge, rng, diff)


def _sludge(rng, diff):
    si = rng.random() < 0.5
    expert = diff == "expert"
    u = ({"q": "m^3/d", "v": "m^3", "m": "kg/d", "qw": "m^3/d", "a": "m^2", "d": "m"} if si else
         {"q": "MGD", "v": "MG", "m": "lb/d", "qw": "gpd", "a": "ft^2", "d": "ft"})
    q = pick(rng, 4000, 60000, 500) if si else pick(rng, 1, 16, 0.1)
    s0 = pick(rng, 120, 300, 5)
    ks = pick(rng, 40, 120, 5)
    mu_m = pick(rng, 2, 6, 0.5)
    kd = pick(rng, 0.04, 0.1, 0.01)
    y = pick(rng, 0.4, 0.65, 0.05)
    srt = pick(rng, 4, 15, 0.5)
    x = pick(rng, 1800, 3500, 50)
    if srt * (mu_m - kd) <= 1.5:
        return None
    s = effluent_s(ks, mu_m, kd, srt)
    if not 0.5 <= s <= 0.12 * s0:
        return None
    conv = 1 / 1000 if si else LB_MG  # kg/d or lb/d per (flow unit x mg/L)
    px = biomass_production(y, q, s0, s, kd, srt) * conv
    v = srt * px / (x * conv)  # m^3 or MG
    hrt = v / q * 24
    fm = q * s0 / (v * x)
    if not 3 <= hrt <= 14 or not 0.1 <= fm <= 0.9:
        return None
    work = {"s": s, "px": px, "v": v, "hrt": hrt, "fm": fm}

    q_text = f"{fmt(q)} {u['q']}"
    if expert:
        if si:
            q_text = f"{fmt(round(q / 86.4, 1))} L/s"
            q = round(q / 86.4, 1) * 86.4
        else:
            q_text = f"{fmt(round(q * GPM_MGD))} gpm"
            q = round(q * GPM_MGD) / GPM_MGD
        s = effluent_s(ks, mu_m, kd, srt)
        px = biomass_production(y, q, s0, s, kd, srt) * conv
        v = srt * px / (x * conv)
    rules = [["kinetics", "complete mix, influent biomass negligible: effluent soluble BOD5 S = Ks (1 + kd SRT) / "
                          "(SRT (mu_m - kd) - 1)"],
             ["volume", "X V = Y Q (S0 - S) SRT / (1 + kd SRT), X = MLVSS" +
              ("" if si else "; with Q in MGD and V in MG the 8.34 factors cancel")]]
    memo = (f"Complete-mix activated sludge for {q_text} of primary effluent, BOD5 S0 = {fmt(s0)} mg/L. Design SRT "
            f"{fmt(srt)} d, MLVSS {fmt(x)} mg/L.")
    tables = [table("Table 1: kinetic coefficients (BOD5 basis, 20 °C)", ["coefficient", "value"],
                    [["Y", f"{fmt(y)} mg VSS/mg BOD5"], ["kd", f"{fmt(kd)} 1/d"], ["mu_m", f"{fmt(mu_m)} 1/d"],
                     ["Ks", f"{fmt(ks)} mg/L BOD5"]])]
    deliverables = [f"the aeration tank volume V, in {u['v']}"]
    parts = [num_part("V", v, u["v"])]
    if diff in ("easy", "medium"):
        deliverables.insert(0, "the effluent soluble BOD5 S, in mg/L")
        parts.insert(0, num_part("S", s, "mg/L"))
    if diff != "easy":
        rules.append(["sludge", "net biomass Px = Y Q (S0 - S) / (1 + kd SRT), VSS" +
                      (", kg/d = m^3/d x mg/L / 1000" if si else ", lb/d = 8.34 x MGD x mg/L")])
    if diff == "medium":
        deliverables.append(f"the net biomass produced Px, in kg VSS/d" if si else "the net biomass produced Px, in "
                                                                                   "lb VSS/d")
        parts.append(num_part("Px", px, u["m"]))

    if diff in ("hard", "expert"):
        xr = pick(rng, 6000, 12000, 500)
        xe = pick(rng, 5, 20, 1)
        qw = waste_from_return(px / conv, q, xe, xr)  # flow units
        qw_out = qw if si else qw * 1e6
        o2 = (q * (s0 - s) * conv) / 0.68 - 1.42 * px
        if qw <= 0 or o2 <= 0:
            return None
        rules.append(["wasting", "sludge is wasted from the return line: Qw Xr + (Q - Qw) Xe = Px (all VSS)"])
        rules.append(["oxygen", "O2 = Q (S0 - S) / 0.68 - 1.42 Px (0.68 = BOD5 / BODu)"])
        memo += (f" Return sludge {fmt(xr)} mg/L VSS; final effluent {fmt(xe)} mg/L VSS.")
        deliverables.append(f"the waste sludge flow Qw, in {u['qw']}")
        parts.append(num_part("Qw", qw_out, u["qw"]))
        deliverables.append(f"the oxygen required, in kg O2/d" if si else "the oxygen required, in lb O2/d")
        parts.append(num_part("O2", o2, u["m"]))
        work.update({"qw": qw_out, "o2": o2, "xr": xr})
        if diff == "hard":
            deliverables.insert(0, "the effluent soluble BOD5 S, in mg/L")
            parts.insert(0, num_part("S", s, "mg/L"))
    if not expert:
        return {"question": packet("activated sludge basin", memo, [basis(rules)] + tables, deliverables),
                "parts": parts, "work": work}

    r = return_ratio(x, xr)
    fv = pick(rng, 0.75, 0.85, 0.01)
    mlss = x / fv
    pf = pick(rng, 2.0, 3.0, 0.1)
    nc = rng.choice([2, 3, 4])
    if si:
        sor_p = pick(rng, 36, 60, 2)  # m/d at peak
        slr = pick(rng, 5, 9, 0.5)  # kg/m^2 h at peak
        a_sor = pf * q / sor_p / nc
        a_slr = (pf * q + r * q) * mlss / 1000 / 24 / slr / nc
    else:
        sor_p = pick(rng, 1000, 1600, 50)  # gpd/ft^2
        slr = pick(rng, 25, 45, 1)  # lb/ft^2 d
        a_sor = pf * q * 1e6 / sor_p / nc
        a_slr = (pf * q + r * q) * mlss * LB_MG / slr / nc
    area = max(a_sor, a_slr)
    d_req = math.sqrt(4 * area / math.pi)
    sizes = DIAM_SI if si else DIAM_US
    if d_req > sizes[-1] or d_req < sizes[0] or not clear_of(d_req, sizes, 0.02):
        return None
    if not clear_of(a_sor, [a_slr], 0.03):
        return None
    dia = next_up(d_req, sizes)
    rules.append(["return", "R = Qr / Q = X / (Xr - X) on VSS, from a solids balance on the clarifier (Qw left out)"])
    rules.append(["clarifiers", f"{nc} equal circular units; MLSS = MLVSS / {fmt(fv)}; at the peak flow {fmt(pf)} x "
                                "Q (return flow stays R x average Q) area per unit is the larger of "
                                "peak flow / overflow limit and (peak flow + R Q) MLSS / solids loading limit"
                  + ("" if si else "; lb = 8.34 x MG x mg/L")])
    rules.append(["diameter", "the smallest diameter in Table 2 whose area is at least the area needed"])
    tables.append(table("Table 2: standard clarifier diameters", [u["d"]], [[", ".join(fmt(d) for d in sizes)]]))
    memo += (f" Secondary clarifiers: peak overflow limit {fmt(sor_p)} {'m/d' if si else 'gpd/ft^2'}, peak solids "
             f"loading limit {fmt(slr)} {'kg/m^2 h' if si else 'lb/ft^2 d'}.")
    deliverables.append("the return ratio R = Qr / Q (dimensionless)")
    parts.append(num_part("R", r, "dimensionless"))
    deliverables.append(f"the surface area needed per clarifier, in {u['a']}")
    parts.append(num_part("A", area, u["a"]))
    deliverables.append(f"the clarifier diameter from Table 2, in {u['d']}")
    parts.append(num_part("D", float(dia), u["d"], 0.001))
    work.update({"r": r, "a_sor": a_sor, "a_slr": a_slr, "d_req": d_req, "dia": dia})
    return {"question": packet("activated sludge plant", memo, [basis(rules)] + tables, deliverables),
            "parts": parts, "work": work}


# --- NRCS TR-55 runoff and peak flow

RUNOFF_SOURCE = (
    "NRCS TR-55 Urban Hydrology for Small Watersheds (1986): Q = (P - 0.2 S)^2 / (P + 0.8 S), S = 1000/CN - 10, "
    "sheet flow Tt = 0.007 (n L)^0.8 / (P2^0.5 s^0.4), shallow concentrated V = 16.1345 s^0.5 unpaved, 20.3282 s^0.5 "
    "paved, channel Manning, graphical peak qp = qu Am Q Fp with Table F-1 coefficients "
    "(https://www.hydrocad.net/pdf/TR-55%20Manual.pdf, https://deltahydro.tech/tools/tr-55-calculator, "
    "https://pondsheet.com/tools/time-of-concentration)"
)
# packet table of curve numbers (A, B, C, D), TR-55 Table 2-2 style
COVERS = [
    ("Open space, good condition", 39, 61, 74, 80), ("Open space, fair condition", 49, 69, 79, 84),
    ("Paved parking, roofs, driveways", 98, 98, 98, 98), ("Commercial, 85% impervious", 89, 92, 94, 95),
    ("Industrial, 72% impervious", 81, 88, 91, 93), ("Residential 1/8 ac, 65% impervious", 77, 85, 90, 92),
    ("Residential 1/4 ac, 38% impervious", 61, 75, 83, 87), ("Residential 1/2 ac, 25% impervious", 54, 70, 80, 85),
    ("Residential 1 ac, 20% impervious", 51, 68, 79, 84), ("Pasture, good condition", 39, 61, 74, 80),
    ("Meadow", 30, 58, 71, 78), ("Woods, good condition", 30, 55, 70, 77),
    ("Row crops, straight row, good", 67, 78, 85, 89), ("Gravel roads", 76, 85, 89, 91),
]
SHEET_N = [("Smooth surfaces (concrete, asphalt)", 0.011), ("Fallow, no residue", 0.05),
           ("Cultivated, residue <= 20%", 0.06), ("Cultivated, residue > 20%", 0.17), ("Short grass prairie", 0.15),
           ("Dense grass", 0.24), ("Bermudagrass", 0.41), ("Woods, light underbrush", 0.4),
           ("Woods, dense underbrush", 0.8)]
F1_II = [(0.10, 2.55323, -0.61512, -0.16403), (0.30, 2.46532, -0.62257, -0.11657),
         (0.35, 2.41896, -0.61594, -0.08820), (0.40, 2.36409, -0.59857, -0.05621),
         (0.45, 2.29238, -0.57005, -0.02281), (0.50, 2.20282, -0.51599, -0.01259)]
F1_III = [(0.10, 2.47317, -0.51848, -0.17083), (0.30, 2.39628, -0.51202, -0.13245),
          (0.50, 2.17772, -0.36803, -0.09525)]
FP = [(0.0, 1.0), (0.2, 0.97), (1.0, 0.87), (3.0, 0.75), (5.0, 0.72)]
RCP = [18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84]


def retention(cn, si=False):
    return 25400 / cn - 254 if si else 1000 / cn - 10


def runoff_depth(p, s):
    ia = 0.2 * s
    return (p - ia) ** 2 / (p - ia + s) if p > ia else 0.0


def sheet_tt(n, length, p2, s):
    return 0.007 * (n * length) ** 0.8 / (p2 ** 0.5 * s ** 0.4)


def shallow_tt(length, s, paved):
    return length / (3600 * (20.3282 if paved else 16.1345) * math.sqrt(s))


def channel_tt(length, a, pw, s, n):
    return length / (3600 * 1.49 / n * (a / pw) ** (2 / 3) * math.sqrt(s))


def qu_row(row, tc):
    _, c0, c1, c2 = row
    lt = math.log10(tc)
    return 10 ** (c0 + c1 * lt + c2 * lt * lt)


def unit_peak(tc, ia_p, rows=F1_II):
    """qu (csm/in): Ia/P held to 0.10-0.50, qu found at the rows either side and interpolated linearly on Ia/P."""
    r = min(max(ia_p, rows[0][0]), rows[-1][0])
    for lo, hi in zip(rows, rows[1:]):
        if lo[0] <= r <= hi[0]:
            a, b = qu_row(lo, tc), qu_row(hi, tc)
            return a + (b - a) * (r - lo[0]) / (hi[0] - lo[0])
    raise ValueError(ia_p)


def rcp_capacity(d_in, n, s):
    d = d_in / 12
    return 1.486 / n * (math.pi * d * d / 4) * (d / 4) ** (2 / 3) * math.sqrt(s)


@task("runoff_packet", "civil", RUNOFF_SOURCE, DIFFICULTIES)
def runoff_packet(rng, diff):
    return _retry(_runoff, rng, diff)


def _runoff(rng, diff):
    si = diff in ("easy", "medium") and rng.random() < 0.5
    expert = diff == "expert"
    work = {}
    rules = [["runoff", "Q = (P - Ia)^2 / (P - Ia + S), Ia = 0.2 S (not 0.05 S), "
                        + ("S = 25400 / CN - 254 (mm)" if si else "S = 1000 / CN - 10 (in)") + ", P 24-hour rainfall"]]
    p = pick(rng, 50, 200, 1) if si else pick(rng, 2.0, 8.0, 0.1)
    tables = []
    if diff == "easy":
        cn = rng.randint(60, 95)
        area = pick(rng, 5, 400, 1) if si else pick(rng, 10, 1000, 5)
        memo = f"Single cover watershed, CN = {cn}, area {fmt(area)} {'ha' if si else 'ac'}."
    else:
        n_sub = 3
        rows, a_tot, cna = [], 0.0, 0.0
        chosen = rng.sample(COVERS, n_sub + 1)
        for k, cov in enumerate(chosen):
            grp = rng.randrange(4)
            a = pick(rng, 2, 120, 1) if si else pick(rng, 5, 300, 1)
            text = f"{fmt(a)} {'ha' if si else 'ac'}"
            if expert and k == 0:
                text = f"{fmt(round(a * 43560))} ft^2"
            if k < n_sub:
                a_tot += a
                cna += a * cov[1 + grp]
                rows.append([cov[0], "ABCD"[grp], text, "to the outlet"])
            else:
                rows.append([cov[0], "ABCD"[grp], text, "next basin, not this outlet"])
        rng.shuffle(rows)
        cn = cna / a_tot
        area = a_tot
        shown = {r[0] for r in rows}
        extra = [c for c in COVERS if c[0] not in shown]
        cover_rows = [c for c in COVERS if c[0] in shown] + rng.sample(extra, 0 if expert else 1)
        tables.append(table("Table 1: subareas", ["cover", "soil group", "area", "drains"], rows))
        tables.append(table("Table 2: curve numbers (packet table)", ["cover", "A", "B", "C", "D"],
                            [list(c) for c in cover_rows]))
        rules.append(["CN", "area-weighted over the subareas that drain to the outlet, not rounded"])
        memo = "Watershed made up of the subareas in Table 1."
    s = retention(cn, si)
    qd = runoff_depth(p, s)
    if qd < (13 if si else 0.5) or not 40 < cn < 98:
        return None
    vol = qd / 1000 * area * 1e4 if si else qd / 12 * area
    memo += f" 24-hour design rainfall P = {fmt(p)} {'mm' if si else 'in'}."
    work.update({"cn": cn, "s": s, "q": qd})
    du = "mm" if si else "in"
    if diff in ("easy", "medium"):
        deliverables = [f"the runoff depth Q, in {du}", f"the runoff volume, in {'m^3' if si else 'ac-ft'}"]
        parts = [num_part("Q", qd, du), num_part("volume", vol, "m^3" if si else "ac-ft")]
        if diff == "medium":
            deliverables.insert(0, "the composite curve number CN (dimensionless)")
            parts.insert(0, num_part("CN", cn, "dimensionless", 0.002))
        return {"question": packet("TR-55 runoff, outfall 2", memo, [basis(rules)] + tables, deliverables),
                "parts": parts, "work": work}

    # time of concentration
    p2 = pick(rng, 2.5, 4.5, 0.1)
    surf, n_sheet = rng.choice(SHEET_N)
    l1 = pick(rng, 50, 300, 10)
    s1 = pick(rng, 0.005, 0.06, 0.001)
    paved = rng.random() < 0.4
    l2 = pick(rng, 300, 3000, 10)
    s2 = pick(rng, 0.005, 0.05, 0.001)
    l3 = pick(rng, 1000, 12000, 50)
    a3 = pick(rng, 5, 60, 0.5)
    pw3 = round(a3 / pick(rng, 0.6, 2.2, 0.01), 1)
    n3 = pick(rng, 0.03, 0.06, 0.005)
    s3 = pick(rng, 0.001, 0.01, 0.0005)
    t1 = sheet_tt(n_sheet, l1, p2, s1)
    t2 = shallow_tt(l2, s2, paved)
    t3 = channel_tt(l3, a3, pw3, s3, n3)
    tc = t1 + t2 + t3
    if not 0.2 <= tc <= 4:
        return None
    ia_p = 0.2 * s / p
    qu = unit_peak(tc, ia_p)
    am = area / 640
    pond_ac = round(pick(rng, 0, 4.8, 0.1) / 100 * area, 1) if expert else 0.0
    fp = interp_rows(FP, 100 * pond_ac / area)[0]
    qp = qu * am * qd * fp
    if not 20 <= qp <= 700:
        return None
    work.update({"tc": tc, "qu": qu, "qp": qp, "ia_p": ia_p})
    l3_text = f"{fmt(l3)} ft"
    if expert:
        l3_text = f"{fmt(round(l3 / 5280, 3))} mi"
        l3 = round(l3 / 5280, 3) * 5280
        t3 = channel_tt(l3, a3, pw3, s3, n3)
        tc = t1 + t2 + t3
        qu = unit_peak(tc, ia_p)
        qp = qu * am * qd * fp
        work.update({"tc": tc, "qu": qu, "qp": qp})
    tables.append(table("Table 3: flow path to the outlet", ["segment", "data"], [
        ["1 sheet flow", f"{surf}, L = {fmt(l1)} ft, s = {fmt(s1)} ft/ft"],
        ["2 shallow concentrated", f"{'paved' if paved else 'unpaved'}, L = {fmt(l2)} ft, s = {fmt(s2)} ft/ft"],
        ["3 channel", f"L = {l3_text}, flow area {fmt(a3)} ft^2, wetted perimeter {fmt(pw3)} ft, n = {fmt(n3)}, "
                      f"s = {fmt(s3)} ft/ft"]]))
    tables.append(table("Table 4: sheet flow Manning n (packet table)", ["surface", "n"],
                        [[a, fmt(b)] for a, b in rng.sample([x for x in SHEET_N if x[0] != surf], 1 if expert else 2) +
                         [(surf, n_sheet)]]))
    f1 = [["II", fmt(r[0]), fmt(r[1]), fmt(r[2]), fmt(r[3])] for r in F1_II]
    f1 += [["III", fmt(r[0]), fmt(r[1]), fmt(r[2]), fmt(r[3])] for r in F1_III[:0 if expert else 2]]
    tables.append(table("Table 5: unit peak discharge coefficients (TR-55 Table F-1)",
                        ["type", "Ia/P", "C0", "C1", "C2"], f1))
    rules += [
        ["Tc", "sum of segment times (h): sheet Tt = 0.007 (n L)^0.8 / (P2^0.5 s^0.4), L ft, P2 in; shallow V = "
               "16.1345 s^0.5 unpaved, 20.3282 s^0.5 paved (ft/s); channel V = 1.49 r^(2/3) s^0.5 / n, r = area / "
               "wetted perimeter; Tt = L / (3600 V)"],
        ["unit peak", "type II: log10 qu = C0 + C1 log10 Tc + C2 (log10 Tc)^2 (qu csm/in, Tc h); Ia/P held to "
                      "0.10-0.50; between Table 5 rows find qu at both rows, interpolate qu linearly on Ia/P"],
        ["peak", "qp = qu Am Q Fp (cfs), Am in mi^2 (640 ac per mi^2), Q in in"
                 + ("" if expert else ", Fp = 1 (no ponds)")],
    ]
    memo += f" 2-year 24-hour rainfall P2 = {fmt(p2)} in. Type II storm."
    deliverables = ["the composite curve number CN (dimensionless)", "the time of concentration Tc, in h",
                    "the runoff depth Q, in in", "the peak discharge qp, in cfs"]
    parts = [num_part("CN", cn, "dimensionless", 0.002), num_part("Tc", tc, "h"), num_part("Q", qd, "in"),
             num_part("qp", qp, "cfs")]
    if not expert:
        return {"question": packet("TR-55 peak flow, outfall 2", memo, [basis(rules)] + tables, deliverables),
                "parts": parts, "work": work}

    n_p = 0.013
    s_p = pick(rng, 0.003, 0.02, 0.001)
    caps = [rcp_capacity(d, n_p, s_p) for d in RCP]
    if qp > caps[-1] or not clear_of(qp, caps, 0.02):
        return None
    pipe = next(d for d, c in zip(RCP, caps) if c >= qp)
    memo += (f" Ponds and swamps: {fmt(pond_ac)} ac, off the Tc path. Outfall pipe: RCP, n = {fmt(n_p)}, slope "
             f"{fmt(s_p)} ft/ft.")
    rules.append(["ponds", "Fp by pond % of the draining area, linear between: " +
                  ", ".join(f"{fmt(a)}% {fmt(b)}" for a, b in FP)])
    rules.append(["pipe", "smallest RCP whose full-flow capacity 1.486 / n A (D/4)^(2/3) s^0.5 >= qp; sizes in: "
                  + ", ".join(str(d) for d in RCP)])
    deliverables = ["the composite curve number CN (dimensionless)", "the time of concentration Tc, in h",
                    "the runoff depth Q, in in", "the unit peak discharge qu, in csm/in", "the peak discharge qp, in cfs",
                    "the outfall pipe size, in in"]
    parts = [num_part("CN", cn, "dimensionless", 0.002), num_part("Tc", tc, "h"), num_part("Q", qd, "in"),
             num_part("qu", qu, "csm/in"), num_part("qp", qp, "cfs"), num_part("pipe", float(pipe), "in", 0.001)]
    work.update({"qp": qp, "fp": fp, "pipe": pipe, "caps": caps})
    return {"question": packet("TR-55 peak flow and outfall", memo, [basis(rules)] + tables, deliverables),
            "parts": parts, "work": work}


# --- Hazen-Williams pipes, pump operating point

HAZEN_SOURCE = (
    "Hazen-Williams hf = 10.67 L Q^1.852 / (C^1.852 D^4.87) SI (https://reuven.tools/tools/hazen-williams), "
    "hf = 4.73 L Q^1.852 / (C^1.852 D^4.87) US cfs and ft "
    "(https://waterresourceshub.com/manning-vs-hazen-williams-vs-darcy-weisbach); parallel pipes share the head, "
    "pump curve H = H0 - a Q^2 against the system curve, P = rho g Q H / eta "
    "(https://www.pengtechnicalexam.ca/guides/pipe-networks-and-pumps)"
)
D_SI = [150, 200, 250, 300, 350, 400, 450, 500, 600]
D_US = [6, 8, 10, 12, 14, 16, 18, 20, 24]
C_VALUES = [100, 110, 120, 130, 140, 150]
MOTOR_KW = [5.5, 7.5, 11, 15, 18.5, 22, 30, 37, 45, 55, 75, 90, 110, 132, 160, 200, 250, 315]
MOTOR_HP = [5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 350, 400]


def hw_k(length, c, d, si):
    """k in hf = k Q^1.852 (SI: m, m^3/s; US: ft, cfs, D in ft)."""
    return (10.67 if si else 4.73) * length / (c ** 1.852 * d ** 4.87)


def hw_loss(q, length, c, d, si):
    return hw_k(length, c, d, si) * q ** 1.852


def parallel_k(ks):
    """Equivalent k of pipes in parallel: Q = sum (h / k_i)^(1/1.852)."""
    return sum(k ** (-1 / 1.852) for k in ks) ** -1.852


def operating_point(h0, a, hs, k, n=1.852):
    """Flow where H0 - a Q^2 = Hs + k Q^n, by bisection."""
    lo, hi = 0.0, math.sqrt(max(h0 - hs, 0) / a) if a > 0 else 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if h0 - a * mid * mid - hs - k * mid ** n > 0:
            lo = mid
        else:
            hi = mid
    q = (lo + hi) / 2
    return q, hs + k * q ** n


def pump_power(q, h, eta, si):
    """Shaft power, kW (Q m^3/s, H m) or hp (Q cfs, H ft)."""
    return 9.81 * q * h / eta if si else GAMMA_US * q * h / (550 * eta)


@task("hazen_packet", "civil", HAZEN_SOURCE, DIFFICULTIES)
def hazen_packet(rng, diff):
    return _retry(_hazen, rng, diff)


def _pipe(rng, si, length_rng):
    d = rng.choice(D_SI if si else D_US)
    c = rng.choice(C_VALUES)
    L = pick(rng, *length_rng)
    return d, c, L


def _hazen(rng, diff):
    si = rng.random() < 0.5
    expert = diff == "expert"
    u = ({"len": "m", "h": "m", "d": "mm", "q": "L/s", "p": "kW"} if si else
         {"len": "ft", "h": "ft", "d": "in", "q": "gpm", "p": "hp"})
    to_q = (lambda x: x / 1000) if si else (lambda x: x / GPM_CFS)  # deliverable unit to formula unit
    from_q = (lambda x: x * 1000) if si else (lambda x: x * GPM_CFS)
    dm = (lambda d: d / 1000) if si else (lambda d: d / 12)
    hs = pick(rng, 5, 60, 0.5) if si else pick(rng, 15, 200, 1)
    lr = (100, 3000, 10) if si else (300, 10000, 10)
    pipes = [_pipe(rng, si, lr)]  # main line
    if diff == "medium":
        pipes.insert(0, _pipe(rng, si, (10, 60, 1) if si else (30, 200, 1)))  # suction
    rows = []
    names = ["suction", "main"] if diff == "medium" else ["main"]
    for nm, (d, c, L) in zip(names, pipes):
        rows.append([nm, fmt(L), fmt(d), fmt(c), "in series"])
    k_series = sum(hw_k(L, c, dm(d), si) for d, c, L in pipes)
    k_tot = k_series
    par = []
    if diff in ("hard", "expert"):
        par = [_pipe(rng, si, lr), _pipe(rng, si, lr)]
        if par[0][0] == par[1][0]:
            return None
        par.sort(key=lambda r: -r[0])
        kp = [hw_k(L, c, dm(d), si) for d, c, L in par]
        k_tot = k_series + parallel_k(kp)
        rows.append(["loop A", fmt(par[0][2]), fmt(par[0][0]), fmt(par[0][1]), "parallel with loop B, after main"])
        rows.append(["loop B", fmt(par[1][2]), fmt(par[1][0]), fmt(par[1][1]), "parallel with loop A, after main"])
        if expert:
            rows.append(["old main", fmt(pick(rng, *lr)), fmt(rng.choice(D_SI if si else D_US)), "80",
                         "abandoned, not in the system"])
    if expert:
        L = pipes[0][2]
        rows[0][1] = f"{fmt(round(L / 1000, 3))} km" if si else f"{fmt(round(L / 5280, 3))} mi"
        pipes[0] = (pipes[0][0], pipes[0][1], round(L / 1000, 3) * 1000 if si else round(L / 5280, 3) * 5280)
        k_series = sum(hw_k(L, c, dm(d), si) for d, c, L in pipes)
        k_tot = k_series + parallel_k([hw_k(L, c, dm(d), si) for d, c, L in par])
    # design flow from a sensible velocity in the main
    d_main = dm(pipes[-1][0])
    q_des = pick(rng, 0.8, 2.2, 0.01) * math.pi * d_main ** 2 / 4  # velocity in m/s or ft/s times area
    q_des = round(from_q(q_des), 0 if not si else 1)
    qd = to_q(q_des)
    h_des = hs + k_tot * qd ** 1.852
    if not 1.15 * hs <= h_des <= 4 * hs + (20 if si else 60):
        return None
    work = {"k": k_tot, "h_des": h_des}
    hw_rule = ("hf = 10.67 L Q^1.852 / (C^1.852 D^4.87), hf, L and D in m, Q in m^3/s (1 L/s = 0.001 m^3/s)" if si else
               "hf = 4.73 L Q^1.852 / (C^1.852 D^4.87), hf, L and D in ft, Q in cfs (1 cfs = 448.831 gpm)")
    rules = [["friction", hw_rule + "; friction only, minor losses and velocity head left out"],
             ["static", f"static lift Hs = {fmt(hs)} {u['h']} between the wet well and reservoir water surfaces"]]
    tables = [table("Table 1: pipes", ["pipe", f"length {u['len']}", f"ID {u['d']}", "C", "arrangement"], rows)]
    if diff == "easy":
        hf = k_tot * qd ** 1.852
        memo = f"Raw water main from the intake pump station, design flow {fmt(q_des)} {u['q']}."
        deliverables = [f"the friction head loss in the main at the design flow, in {u['h']}",
                        f"the total pump head needed at the design flow, in {u['h']}"]
        parts = [num_part("hf", hf, u["h"]), num_part("TDH", h_des, u["h"], 0.003)]
        rules.append(["pump head", "total head = Hs + friction loss"])
        return {"question": packet("raw water main", memo, [basis(rules)] + tables, deliverables), "parts": parts,
                "work": work}

    rules.append(["system", "system curve H = Hs + sum of friction losses; pipes in series carry the same flow, the "
                            "two loops in parallel lose the same head and their flows add" if par else
                            "system curve H = Hs + sum of friction losses; pipes in series carry the same flow"])
    rules.append(["pump", "pump curve H = H0 - a Q^2 through the shutoff head and the rated point; the operating "
                          "point is where it meets the system curve (solve numerically)"])

    def make_pump(scale):
        qr = qd * scale
        hr = (hs + k_tot * qr ** 1.852) * pick(rng, 0.95, 1.12, 0.01)
        h0 = hr * pick(rng, 1.15, 1.4, 0.01)
        return qr, hr, h0

    if not expert:
        qr, hr, h0 = make_pump(pick(rng, 0.9, 1.15, 0.01))
        qr_t = round(from_q(qr), 1 if si else 0)
        hr, h0 = round(hr, 1), round(h0, 1)
        a = (h0 - hr) / to_q(qr_t) ** 2
        eta = pick(rng, 0.65, 0.85, 0.01)
        q_op, h_op = operating_point(h0, a, hs, k_tot)
        if h0 <= hs * 1.1:
            return None
        power = pump_power(q_op, h_op, eta, si)
        memo = (f"Pump station lifting to a reservoir. Pump: shutoff head {fmt(h0)} {u['h']}, rated point "
                f"{fmt(qr_t)} {u['q']} at {fmt(hr)} {u['h']}, efficiency {fmt(eta)} at the operating point.")
        rules.append(["power", "shaft power = rho g Q H / eta" + (", rho g = 9.81 kN/m^3, kW" if si else
                                                                     ", gamma = 62.4 lb/ft^3, 550 ft lb/s per hp")])
        deliverables = [f"the operating flow, in {u['q']}", f"the operating head, in {u['h']}"]
        parts = [num_part("Q", from_q(q_op), u["q"]), num_part("H", h_op, u["h"], 0.005)]
        if par:
            kp = [hw_k(L, c, dm(d), si) for d, c, L in par]
            h_par = parallel_k(kp) * q_op ** 1.852
            qb = (h_par / kp[1]) ** (1 / 1.852)
            deliverables.append(f"the flow in loop B at the operating point, in {u['q']}")
            parts.append(num_part("QB", from_q(qb), u["q"]))
            work["qb"] = qb
        deliverables.append(f"the pump shaft power at the operating point, in {u['p']}")
        parts.append(num_part("P", power, u["p"]))
        work.update({"q_op": q_op, "h_op": h_op})
        title = "pump station and twin loops" if par else "pump station"
        return {"question": packet(title, memo, [basis(rules)] + tables, deliverables), "parts": parts, "work": work}

    # expert: pick the smallest catalog pump that meets the demand, then its motor
    scales = [0.72, 0.86, 1.0, 1.18, 1.4]
    pumps, ops = [], []
    for k, sc in enumerate(scales):
        qr, hr, h0 = make_pump(sc * pick(rng, 0.97, 1.03, 0.01))
        qr_t = round(from_q(qr), 1 if si else 0)
        hr, h0 = round(hr, 1), round(h0, 1)
        a = (h0 - hr) / to_q(qr_t) ** 2
        eta = pick(rng, 0.68, 0.84, 0.01)
        q_op, h_op = operating_point(h0, a, hs, k_tot)
        pumps.append((f"P-{k + 1}", qr_t, hr, h0, eta))
        ops.append((q_op, h_op))
    flows = [o[0] for o in ops]
    if flows != sorted(flows) or any(b / a < 1.06 for a, b in zip(flows, flows[1:])):
        return None
    target = rng.randrange(1, 5)
    q_req = flows[target - 1] + (flows[target] - flows[target - 1]) * pick(rng, 0.2, 0.8, 0.01)
    q_req_t = round(from_q(q_req), 1 if si else 0)
    q_req = to_q(q_req_t)
    if not clear_of(q_req, flows, 0.02):
        return None
    best = next(k for k, f in enumerate(flows) if f >= q_req)
    name, qr_t, hr, h0, eta = pumps[best]
    q_op, h_op = ops[best]
    power = pump_power(q_op, h_op, eta, si)
    motors = MOTOR_KW if si else MOTOR_HP
    if power > motors[-1] or not clear_of(power, motors, 0.02):
        return None
    motor = next_up(power, motors)
    kp = [hw_k(L, c, dm(d), si) for d, c, L in par]
    qb = (parallel_k(kp) * q_op ** 1.852 / kp[1]) ** (1 / 1.852)
    memo = (f"Pump station lifting to a reservoir; it must deliver at least {fmt(q_req_t)} {u['q']} with one pump "
            "running.")
    rules.append(["pump pick", "the first pump in Table 2 order whose operating flow on this system is at least the "
                               "required flow (rated flow is not the operating flow)"])
    rules.append(["power", "shaft power = rho g Q H / eta at the operating point" +
                  (", rho g = 9.81 kN/m^3, kW" if si else ", gamma = 62.4 lb/ft^3, 550 ft lb/s per hp")])
    rules.append(["motor", "the smallest standard motor at least the shaft power: " + ", ".join(fmt(m) for m in motors)
                  + f" {u['p']}"])
    tables.append(table("Table 2: pump catalog (efficiency at the operating point)",
                        ["pump", f"shutoff head {u['h']}", f"rated flow {u['q']}", f"rated head {u['h']}", "eta"],
                        [[n, fmt(h), fmt(q), fmt(r), fmt(e)] for n, q, r, h, e in pumps]))
    deliverables = ["the pump to use (give its designation)", f"its operating flow, in {u['q']}",
                    f"its operating head, in {u['h']}", f"the flow in loop B, in {u['q']}",
                    f"the pump shaft power, in {u['p']}", f"the motor size, in {u['p']}"]
    parts = [pick_part("pump", name), num_part("Q", from_q(q_op), u["q"]), num_part("H", h_op, u["h"], 0.005),
             num_part("QB", from_q(qb), u["q"]), num_part("P", power, u["p"]), num_part("motor", float(motor), u["p"], 0.001)]
    work.update({"q_op": q_op, "h_op": h_op, "qb": qb, "flows": flows, "q_req": q_req, "pump": name, "power": power})
    return {"question": packet("pump station and twin loops", memo, [basis(rules)] + tables, deliverables),
            "parts": parts, "work": work}
