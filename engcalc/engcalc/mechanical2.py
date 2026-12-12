"""Mechanical, HVAC and fire packets: cooling tower, life-cycle cost, loop flushing, fire model mesh, steel in fire.

Same shape as the load and member packets: a memo, Table 0 with every rule and constant the solver needs, data tables
with rows that do not apply, and numbered deliverables. Table picks stay clear of their edges.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, num_part, packet, pick_part, table

FT = 0.3048
GAL_FT3 = 7.48052
GAL_L = 3.785412
LB_KG = 0.4535924
BTU_KW = 1.055056  # 1 Btu/s in kW
FT2_M2 = 0.09290304
TON_KW = 3.517


def _retry(gen, rng, diff, **kw):
    while True:
        out = gen(rng, diff, **kw)
        if out:
            return out


# --- cooling tower for a chiller plant

TOWER_SOURCE = (
    "heat rejected = evaporator load x (1 + 1/COP); condenser flow gpm = Q / (500 range): "
    "https://www.pharmacheme.in/articles/cooling-tower-calculations; evaporation 0.00085 x flow x range (F), "
    "drift, blowdown = E/(N-1) - D, make-up = E + D + B: https://calculator.academy/cooling-tower-capacity-calculator, "
    "https://www.eng-tips.com/threads/cooling-tower-blowdown-and-make-up-water-calculation-confirmation.484098"
)
WB_F = [72, 74, 76, 78, 80, 82]
APP_F = [5, 6, 7, 8, 10, 12]
RANGE_F = [8, 10, 12, 14, 16]
WB_C = [21, 22, 23, 24, 25, 26]
APP_C = [2.5, 3, 3.5, 4, 5, 6]
RANGE_C = [4, 5.5, 6.5, 7.5, 9]
MODELS_US = [400, 500, 600, 750, 900, 1100, 1300, 1600, 1900, 2300, 2800, 3400, 4000]
MODELS_SI = [25, 32, 40, 50, 60, 72, 85, 100, 120, 145, 175, 210, 250]


def tower_factor(wb_f, app_f):
    """Capacity factor vs the 78 F wet bulb, 7 F approach rating point, two decimals as printed."""
    return round((app_f / 7) ** 0.9 * (1 + 0.03 * (wb_f - 78)), 2)


def range_factor(r, ref):
    return round((ref / r) ** 0.6, 2)


def heat_rejection(load, cop):
    return load * (1 + 1 / cop)


def condenser_flow_gpm(q_btuh, range_f):
    return q_btuh / (500 * range_f)


def condenser_flow_ls(q_kw, range_c, cp=4.19):
    return q_kw / (cp * range_c)


def evaporation(flow, range_deg, si=False):
    """gpm with flow in gpm and range in F; m^3/h with flow in m^3/h and range in C."""
    return 0.00085 * (1.8 if si else 1.0) * flow * range_deg


def water_balance(evap, drift, cycles):
    blow = evap / (cycles - 1) - drift
    return blow, evap + drift + blow


@task("cooling_tower_packet", "mechanical", TOWER_SOURCE, DIFFICULTIES)
def cooling_tower_packet(rng, diff):
    return _retry(_tower, rng, diff)


def _tower(rng, diff):
    si = rng.random() < 0.5
    tu = "C" if si else "F"
    names = ["CH-1", "CH-2", "CH-3", "CH-4"]
    rows, q_rej = [], 0.0
    n_ch = {"easy": 1, "medium": 2, "hard": 2, "expert": rng.choice([2, 3])}[diff]
    for name in names[:n_ch]:
        if si:
            load = pick(rng, 300, 2000, 10)
            load_kw, load_txt = load, f"{fmt(load)} kW"
            if diff == "expert" and rng.random() < 0.4:
                tr = round(load / TON_KW)
                load_kw, load_txt = tr * TON_KW, f"{fmt(tr)} TR"
        else:
            tons = pick(rng, 100, 600, 5)
            load_kw, load_txt = tons * TON_KW, f"{fmt(tons)} tons"
            if diff == "expert" and rng.random() < 0.4:
                kw = pick(rng, 350, 2100, 10)
                load_kw, load_txt = kw, f"{fmt(kw)} kW"
        if diff == "expert" and rng.random() < 0.5:
            kwt = pick(rng, 0.50, 0.75, 0.01)
            cop, eff_txt = TON_KW / kwt, f"{fmt(kwt)} kW/ton"
        else:
            cop = pick(rng, 4.5, 7.0, 0.1)
            eff_txt = f"COP {fmt(cop)}"
        q_rej += heat_rejection(load_kw, cop)
        rows.append([name, load_txt, eff_txt, "duty"])
    if diff in ("hard", "expert"):
        rows.append([names[n_ch], rows[0][1], rows[0][2], "standby, not run with the others"])
    rng.shuffle(rows)

    if si:
        rng_deg = 5.5 if diff in ("easy", "medium") else rng.choice(RANGE_C)
        flow = condenser_flow_ls(q_rej, rng_deg)  # L/s
        q_out, q_unit = q_rej, "kW"
        flow_unit = "L/s"
    else:
        rng_deg = 10 if diff in ("easy", "medium") else rng.choice(RANGE_F)
        q_btuh = q_rej / TON_KW * 12000
        flow = condenser_flow_gpm(q_btuh, rng_deg)
        q_out, q_unit = q_btuh / 1000, "MBH"
        flow_unit = "gpm"

    wbs, apps, rngs, models = (WB_C, APP_C, RANGE_C, MODELS_SI) if si else (WB_F, APP_F, RANGE_F, MODELS_US)
    to_f = (lambda w: w * 1.8 + 32, lambda a: a * 1.8) if si else (lambda w: w, lambda a: a)
    ref_range = 5.5 if si else 10
    rfac = range_factor(rng_deg, ref_range)
    cases = [(rng.choice(wbs), rng.choice(apps))]
    if diff == "expert":
        wb2 = rng.choice([w for w in wbs if w > cases[0][0]] or wbs[-1:])
        cases.append((wb2, rng.choice(apps)))
    facs = [tower_factor(to_f[0](w), to_f[1](a)) for w, a in cases]
    need = flow / (min(facs) * (rfac if diff in ("hard", "expert") else 1.0))
    if not models[0] < need < models[-1] or not clear_of(need, models, 0.02):
        return None
    if diff == "expert" and not clear_of(facs[0], [facs[1]], 0.02):
        return None
    model = next(m for m in models if m >= need)
    prefix = "CTM-" if si else "CT-"

    cycles = pick(rng, 3, 7, 0.5)
    drift_pct = rng.choice([0.001, 0.002, 0.005, 0.01, 0.02])
    circ = flow * 3.6 if si else flow  # m^3/h or gpm
    evap = evaporation(circ, rng_deg, si)
    drift = drift_pct / 100 * circ
    blow, makeup = water_balance(evap, drift, cycles)
    if blow <= 0:
        return None
    wu = "m^3/h" if si else "gpm"
    daily = makeup * 24 if si else makeup * 1440
    du = "m^3/day" if si else "gal/day"

    b = [["heat rejected", "condenser heat = evaporator load x (1 + 1/COP) for each running chiller, summed; "
                           "standby chillers are not counted"]]
    if si:
        b.append(["condenser flow", "flow (L/s) = heat (kW) / (4.19 x range in K); water 1 kg/L"])
        if diff == "expert":
            b.append(["units", "1 TR = 3.517 kW; COP = 3.517 / (kW per ton)"])
    else:
        b.append(["condenser flow", "gpm = heat (Btu/h) / (500 x range in F); 1 ton = 12,000 Btu/h; 1 MBH = 1,000 Btu/h"])
        if diff == "expert":
            b.append(["units", "1 ton = 3.517 kW; COP = 3.517 / (kW per ton)"])
    if diff != "easy":
        b.append(["tower pick", "capacity = nominal flow x Table 2 factor" +
                  (" x Table 3 range factor" if diff in ("hard", "expert") else "") +
                  "; smallest model in Table 4 with capacity at least the condenser flow; no interpolation"])
    if diff == "expert":
        b.append(["design cases", "the tower must meet both cases in the memo at the full condenser flow; "
                                  "the case needing the larger model governs"])
    if diff in ("hard", "expert"):
        e_rule = ("E (m^3/h) = 0.00085 x 1.8 x circulation (m^3/h) x range (C)" if si else
                  "E (gpm) = 0.00085 x circulation (gpm) x range (F)")
        b.append(["evaporation", e_rule])
        b.append(["water balance", "drift D = drift % x circulation; blowdown B = E/(N - 1) - D with N the cycles of "
                                   "concentration; make-up M = E + D + B"])
    tables = [basis(b), table("Table 1: chillers", ["tag", "evaporator load", "efficiency", "status"], rows)]
    if diff != "easy":
        title = f"Table 2: capacity factor by wet bulb (rows, {tu}) and approach (columns, {tu})"
        if diff == "medium":
            title += f", for a {fmt(ref_range)} {tu} range"
        tables.append(table(title, ["WB \\ approach"] + [fmt(a) for a in apps],
                            [[fmt(w)] + [f"{tower_factor(to_f[0](w), to_f[1](a)):.2f}" for a in apps] for w in wbs]))
        if diff in ("hard", "expert"):
            tables.append(table(f"Table 3: range factor (1.00 at {fmt(ref_range)} {tu})", [f"range {tu}", "factor"],
                                [[fmt(r), f"{range_factor(r, ref_range):.2f}"] for r in rngs]))
        tables.append(table("Table 4: tower models", ["model", f"nominal flow {flow_unit}"],
                            [[f"{prefix}{m}", fmt(m)] for m in models]))

    memo = f"Size the open cooling tower for the chiller plant. Condenser water range {fmt(rng_deg)} {tu}."
    if diff != "easy":
        (w1, a1) = cases[0]
        memo += f" Design wet bulb {fmt(w1)} {tu}, approach {fmt(a1)} {tu}."
        if diff == "expert":
            w2, a2 = cases[1]
            memo = memo.replace("Design wet bulb", "Case 1: design wet bulb")
            memo += f" Case 2 (0.4% hot day): wet bulb {fmt(w2)} {tu}, approach {fmt(a2)} {tu}."
    if diff in ("hard", "expert"):
        memo += f" Water treatment holds {fmt(cycles)} cycles of concentration; drift {fmt(drift_pct)}% of circulation."

    if diff == "easy":
        deliv = [f"the total heat rejected to the tower, in {q_unit}", f"the condenser water flow, in {flow_unit}"]
        parts = [num_part("heat rejected", q_out, q_unit), num_part("condenser flow", flow, flow_unit)]
    elif diff == "medium":
        deliv = [f"the total heat rejected to the tower, in {q_unit}", f"the condenser water flow, in {flow_unit}",
                 "the tower model from Table 4"]
        parts = [num_part("heat rejected", q_out, q_unit), num_part("condenser flow", flow, flow_unit),
                 pick_part("tower", f"{prefix}{model}")]
    elif diff == "hard":
        deliv = [f"the condenser water flow, in {flow_unit}", "the tower model from Table 4",
                 f"the evaporation, in {wu}", f"the make-up water flow, in {wu}"]
        parts = [num_part("condenser flow", flow, flow_unit), pick_part("tower", f"{prefix}{model}"),
                 num_part("evaporation", evap, wu), num_part("make-up", makeup, wu)]
    else:
        deliv = [f"the total heat rejected to the tower, in {q_unit}", f"the condenser water flow, in {flow_unit}",
                 "the tower model from Table 4", f"the evaporation, in {wu}", f"the blowdown, in {wu}",
                 f"the daily make-up water volume at design load, in {du}"]
        parts = [num_part("heat rejected", q_out, q_unit), num_part("condenser flow", flow, flow_unit),
                 pick_part("tower", f"{prefix}{model}"), num_part("evaporation", evap, wu),
                 num_part("blowdown", blow, wu), num_part("daily make-up", daily, du)]
    return {"question": packet("condenser water cooling tower", memo, tables, deliv), "parts": parts,
            "work": {"q_rej_kw": q_rej, "need": need, "facs": facs, "rfac": rfac, "model": model}}


# --- life-cycle cost of replacement options

LCC_SOURCE = (
    "NIST Handbook 135 / FEMP present value factors: SPV = 1/(1+d)^n, UPV = (1-(1+d)^-n)/d, "
    "UPV* = (1+e)/(d-e) [1 - ((1+e)/(1+d))^n], LCC, SIR and simple payback; worked numbers from NISTIR 6806: "
    "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=860059, "
    "https://nvlpubs.nist.gov/nistpubs/ir/2023/NIST.IR.85-3273-38.pdf"
)


def spv(d, n):
    return (1 + d) ** -n


def upv(d, n):
    return (1 - (1 + d) ** -n) / d


def upv_star(d, e, n):
    return (1 + e) / (d - e) * (1 - ((1 + e) / (1 + d)) ** n)


def lcc(first, energy_pv, maint_pv, repl_pv=0.0, resid_pv=0.0):
    return first + energy_pv + maint_pv + repl_pv - resid_pv


def sir(base, alt):
    """NIST SIR of alt over base, each a dict of PVs: operational savings over added investment-related cost."""
    saving = (base["energy"] + base["maint"]) - (alt["energy"] + alt["maint"])
    added = (alt["first"] + alt["repl"] - alt["resid"]) - (base["first"] + base["repl"] - base["resid"])
    return saving / added


LCC_JOBS = [
    ("chiller plant replacement", ["like-for-like air-cooled chiller", "water-cooled chiller and tower",
                                   "magnetic-bearing water-cooled chiller"]),
    ("air handler refurbishment", ["new belt-drive fans", "EC fan array", "EC fan array with heat recovery wheel"]),
    ("heating plant replacement", ["non-condensing boilers", "condensing boilers", "air-to-water heat pumps"]),
    ("pump set renewal", ["constant-speed pumps", "variable-speed pumps", "variable-speed pumps with smart controls"]),
]
GAS_JOBS = [
    ("heating plant replacement", ["non-condensing boilers", "condensing boilers", "condensing boilers with CHP"]),
    ("rooftop unit replacement", ["standard gas-fired RTUs", "high-efficiency RTUs with economizers",
                                  "DOAS with gas-fired condensing heat"]),
]


@task("lcc_packet", "mechanical", LCC_SOURCE, DIFFICULTIES)
def lcc_packet(rng, diff):
    # the winner is drawn once, outside the retries, so the cheap-to-draw outcome does not crowd the others out
    return _retry(_lcc, rng, diff, want=rng.choice("AB" if diff in ("easy", "medium") else "ABC"))


def _lcc(rng, diff, want):
    job, labels = rng.choice(GAS_JOBS if diff == "expert" else LCC_JOBS)
    n_opt = {"easy": 2, "medium": 2, "hard": 3, "expert": 3}[diff]
    n = rng.choice([15, 20, 25, 30]) if diff != "expert" else rng.choice([20, 25, 30])
    d = pick(rng, 0.02, 0.05, 0.001)
    e = pick(rng, -0.01, 0.03, 0.0025)
    if abs(d - e) < 0.005:
        return None
    price = pick(rng, 0.07, 0.20, 0.005)
    gas = diff == "expert"
    if gas:
        e_gas = pick(rng, -0.01, 0.03, 0.0025)
        g_price = pick(rng, 0.6, 1.6, 0.05)
        if abs(d - e_gas) < 0.005:
            return None
    base_kwh = pick(rng, 80000, 900000, 1000)
    base_first = pick(rng, 80000, 600000, 1000)
    base_therms = pick(rng, 8000, 80000, 100)
    opts = []
    for k in range(n_opt):
        o = {"label": "ABC"[k], "name": labels[k]}
        o["first"] = base_first if k == 0 else round(base_first * pick(rng, 1.1, 1.9, 0.01), -3)
        o["kwh"] = base_kwh if k == 0 else round(base_kwh * pick(rng, 0.45, 0.92, 0.01), -3)
        o["maint"] = pick(rng, 2000, 25000, 100)
        if gas:
            o["therms"] = base_therms if k == 0 else round(base_therms * pick(rng, 0.6, 0.97, 0.01), -2)
            o["life"] = rng.choice([y for y in range(n // 2 + 2, n + 11) if y != n])
        else:
            if diff != "easy" and rng.random() < 0.6:
                o["overhaul"] = round(o["first"] * pick(rng, 0.1, 0.4, 0.01), -2)
                o["year"] = rng.randint(5, n - 3)
            o["resid"] = round(o["first"] * pick(rng, 0.0, 0.3, 0.01), -2)
        opts.append(o)
    if n_opt == 3 and opts[2]["first"] <= opts[1]["first"]:
        opts[1], opts[2] = opts[2], opts[1]
        opts[1]["label"], opts[2]["label"] = "B", "C"
        opts[1]["name"], opts[2]["name"] = labels[1], labels[2]

    fu = upv_star(d, e, n)
    fu_gas = upv_star(d, e_gas, n) if gas else 0.0
    fm = upv(d, n)
    for o in opts:
        o["energy_yr"] = o["kwh"] * price + (o["therms"] * g_price if gas else 0)
        o["energy"] = o["kwh"] * price * fu + (o["therms"] * g_price * fu_gas if gas else 0)
        o["maint_pv"] = o["maint"] * fm
        if gas:
            life = o["life"]
            if life < n:
                o["repl"] = o["first"] * spv(d, life)
                resid_amt = o["first"] * (2 * life - n) / life
            else:
                o["repl"] = 0.0
                resid_amt = o["first"] * (life - n) / life
            o["resid_pv"] = resid_amt * spv(d, n)
        else:
            o["repl"] = o.get("overhaul", 0) * spv(d, o["year"]) if "overhaul" in o else 0.0
            o["resid_pv"] = o["resid"] * spv(d, n)
        o["lcc"] = lcc(o["first"], o["energy"], o["maint_pv"], o["repl"], o["resid_pv"])
    ranked = sorted(opts, key=lambda o: o["lcc"])
    best = ranked[0]
    if not clear_of(best["lcc"], [ranked[1]["lcc"]], 0.02):
        return None
    if diff != "easy" and best["label"] != want:
        return None

    rows = []
    for o in opts:
        r = [o["label"], o["name"], fmt(o["first"]), fmt(o["kwh"])]
        if gas:
            r += [fmt(o["therms"]), fmt(o["maint"]), fmt(o["life"])]
        else:
            r += [fmt(o["maint"]), f"{fmt(o['overhaul'])} in year {o['year']}" if "overhaul" in o else "none",
                  fmt(o["resid"])]
        rows.append(r)
    if gas:
        hdr = ["option", "scope", "first cost $", "electricity kWh/yr", "gas therms/yr", "maintenance $/yr",
               "service life yr"]
    else:
        hdr = ["option", "scope", "first cost $", "electricity kWh/yr", "maintenance $/yr", "overhaul $",
               "residual value $ at end of study"]

    b = [["method", "NIST Handbook 135 constant-dollar LCC: base-year prices, real discount rate d, first cost at "
                    "year 0, LCC = first cost + PV energy + PV maintenance + PV replacements - PV residual value"],
         ["factors", "SPV(n) = 1/(1+d)^n; UPV(N) = (1 - (1+d)^-N)/d; modified UPV*(N) = (1+e)/(d-e) x "
                     "[1 - ((1+e)/(1+d))^N] for a cost escalating at real rate e, first payment at end of year 1"],
         ["escalation", "energy escalates at its rate e; maintenance does not escalate (UPV)"]]
    if gas:
        b.append(["replacement", "an option whose service life L is shorter than the study period is replaced once "
                                 "at year L at its first cost; residual value at the end of the study = (cost of the "
                                 "unit then in service) x (remaining life / L), discounted with SPV(N)"])
    if diff in ("medium", "hard"):
        b.append(["overhaul and residual", "overhaul is a one-time cost in the year shown (SPV); residual value at "
                                           "year N is discounted with SPV(N)"])
    if diff == "expert":
        b.append(["SIR", "NIST: (PV energy + maintenance of A minus that of C) / (first + replacement - residual "
                         "PV of C minus that of A)"])
        b.append(["simple payback", "(first cost of C - first cost of A) / (year-1 base-price energy + "
                                    "maintenance cost of A minus that of C), years, no discounting"])
    tables = [basis(b), table(f"Table 1: options for the {job}", hdr, rows)]
    esc = f"electricity escalates at {fmt(e * 100)}%/yr"
    memo = (f"Compare the options for the {job}. Study period {n} years, real discount rate {fmt(d * 100)}%. "
            f"Electricity ${fmt(price)}/kWh at base-year prices; {esc}.")
    if gas:
        memo += f" Natural gas ${fmt(g_price)}/therm, escalating at {fmt(e_gas * 100)}%/yr."

    if diff == "easy":
        deliv = [f"the modified uniform present value factor UPV* for electricity over {n} years",
                 "the present value of option A's electricity cost over the study, in $"]
        parts = [num_part("UPV*", fu, ""), num_part("PV energy A", opts[0]["energy"], "$")]
    elif diff in ("medium", "hard"):
        deliv = [f"the LCC of option {o['label']}, in $" for o in opts] + ["the option with the lowest LCC (letter)"]
        parts = [num_part(f"LCC {o['label']}", o["lcc"], "$") for o in opts] + [pick_part("lowest", best["label"])]
    else:
        a, c = opts[0], opts[2]
        pa = {"energy": a["energy"], "maint": a["maint_pv"], "first": a["first"], "repl": a["repl"],
              "resid": a["resid_pv"]}
        pc = {"energy": c["energy"], "maint": c["maint_pv"], "first": c["first"], "repl": c["repl"],
              "resid": c["resid_pv"]}
        ratio = sir(pa, pc)
        saving = (a["energy_yr"] + a["maint"]) - (c["energy_yr"] + c["maint"])
        added = (pc["first"] + pc["repl"] - pc["resid"]) - (pa["first"] + pa["repl"] - pa["resid"])
        if saving <= 0 or added <= 0 or ratio <= 0.05:
            return None
        payback = (c["first"] - a["first"]) / saving
        if payback > 40:
            return None
        deliv = [f"the LCC of option {o['label']}, in $" for o in opts] + [
            "the option with the lowest LCC (letter)", "the SIR of option C relative to option A",
            "the simple payback of option C relative to option A, in years"]
        parts = [num_part(f"LCC {o['label']}", o["lcc"], "$") for o in opts] + [
            pick_part("lowest", best["label"]), num_part("SIR", ratio, ""), num_part("payback", payback, "yr")]
    return {"question": packet("life-cycle cost comparison", memo, tables, deliv), "parts": parts,
            "work": {"upv_star": fu, "upv": fm, "lccs": [o["lcc"] for o in opts]}}


# --- loop flushing

FLUSH_SOURCE = (
    "flow Q = v pi d^2 / 4 (https://watercalculator.us/calculators/flow/volumetric-flow-rate-calculator), pipe "
    "volume with 231 in^3 per gallon (https://www.subcontractorhub.com/tools/pipe-volume-calculator), chemical dose "
    "lb = mg/L x Mgal x 8.34 / strength (https://wateroperatorpracticetest.com/calculators/dosage)"
)
SCH40_IN = [("1", 1.049), ("1-1/4", 1.380), ("1-1/2", 1.610), ("2", 2.067), ("2-1/2", 2.469), ("3", 3.068),
            ("4", 4.026), ("5", 5.047), ("6", 6.065), ("8", 7.981)]
DN_MM = [("DN25", 26.6), ("DN32", 35.1), ("DN40", 40.9), ("DN50", 52.5), ("DN65", 62.7), ("DN80", 77.9),
         ("DN100", 102.3), ("DN125", 128.2), ("DN150", 154.1), ("DN200", 202.7)]
EQUIPMENT = ["boiler B-1", "buffer tank", "plate heat exchanger", "air separator", "fan coil circuits",
             "air handler coil", "expansion vessel", "chiller evaporator"]
CHEMICALS = [("pre-commission cleaner", 0.30, 1.10), ("dispersant cleaner", 0.20, 1.05),
             ("nitrite inhibitor", 0.40, 1.25), ("biocide", 0.15, 1.02)]


def flush_flow_ls(v_ms, d_mm):
    return v_ms * math.pi * (d_mm / 1000) ** 2 / 4 * 1000


def flush_flow_gpm(v_fps, d_in):
    return v_fps * math.pi * (d_in / 12) ** 2 / 4 * GAL_FT3 * 60


def pipe_volume_gal(d_in, length_ft):
    return math.pi * (d_in / 12) ** 2 / 4 * length_ft * GAL_FT3


def pipe_volume_l(d_mm, length_m):
    return math.pi * (d_mm / 1000) ** 2 / 4 * length_m * 1000


def dose_lb(ppm, gallons, strength):
    return ppm * gallons * 8.34 / 1e6 / strength


def dose_kg(ppm, litres, strength):
    return ppm * litres / 1e6 / strength


@task("flushing_packet", "mechanical", FLUSH_SOURCE, DIFFICULTIES)
def flushing_packet(rng, diff):
    return _retry(_flush, rng, diff)


def _flush(rng, diff):
    si = rng.random() < 0.5
    sizes = DN_MM if si else SCH40_IN
    n_runs = {"easy": 3, "medium": 4, "hard": 5, "expert": 5}[diff]
    idx = sorted(rng.sample(range(len(sizes)), n_runs))
    runs, vol, isolated = [], 0.0, None
    if diff in ("hard", "expert"):
        isolated = idx[-1] if rng.random() < 0.6 else rng.choice(idx[:-1])
    live = [i for i in idx if i != isolated]
    for i in idx:
        name, dia = sizes[i]
        if si:
            if diff == "expert" and rng.random() < 0.4:
                lf = pick(rng, 30, 600, 5)
                length, ltxt = lf * FT, f"{fmt(lf)} ft"
            else:
                length = pick(rng, 10, 250, 1)
                ltxt = f"{fmt(length)} m"
            v = pipe_volume_l(dia, length)
        else:
            if diff == "expert" and rng.random() < 0.4:
                lm = pick(rng, 10, 180, 1)
                length, ltxt = lm / FT, f"{fmt(lm)} m"
            else:
                length = pick(rng, 30, 800, 5)
                ltxt = f"{fmt(length)} ft"
            v = pipe_volume_gal(dia, length)
        status = "isolated, flushed later" if i == isolated else "in the flush"
        if i != isolated:
            vol += v
        runs.append([name if si else f'{name}"', ltxt, status])
    rng.shuffle(runs)
    big_name, big_d = sizes[max(live)]
    if si:
        v_t = pick(rng, 1.0, 2.0, 0.1)
        q_need = flush_flow_ls(v_t, big_d)
        qu, vu = "L/s", "L"
    else:
        v_t = pick(rng, 3.0, 6.5, 0.5)
        q_need = flush_flow_gpm(v_t, big_d)
        qu, vu = "gpm", "gal"

    equip = []
    if diff != "easy":
        for name in rng.sample(EQUIPMENT, rng.randint(2, 3)):
            ev = pick(rng, 50, 1500, 10) if si else pick(rng, 15, 400, 5)
            etxt = f"{fmt(ev)} {vu}"
            if diff == "expert" and rng.random() < 0.4:
                etxt = f"{fmt(round(ev / GAL_L))} gal" if si else f"{fmt(round(ev * GAL_L))} L"
                ev = round(ev / GAL_L) * GAL_L if si else round(ev * GAL_L) / GAL_L
            inloop = rng.random() < 0.7
            equip.append([name, etxt, "in the flush" if inloop else "bypassed"])
            if inloop:
                vol += ev

    # pumps
    pump_rows, pump = [], None
    if diff in ("medium", "hard"):
        w, r = rng.randint(1, 4), pick(rng, 1.25, 1.5, 0.01)
        u = rng.uniform(1.04, r / 1.04)
        rated = sorted({round(q_need * u * r ** (k - w), 1 if si else 0) for k in range(6)})
        if len(rated) < 6 or not clear_of(q_need, rated, 0.03) or q_need > rated[-1]:
            return None
        pump = next(k for k, r in enumerate(rated) if r >= q_need)
        pump_rows = [[f"FP-{k + 1}", fmt(r)] for k, r in enumerate(rated)]
    head_txt = ""
    if diff == "expert":
        h1, h2 = (10, 25) if si else (30, 80)
        if si:
            kpa = pick(rng, 120, 230, 5)
            head = kpa / 9.81
            head_txt = f"{fmt(kpa)} kPa"
        else:
            psi = pick(rng, 15, 33, 0.5)
            head = psi * 2.31
            head_txt = f"{fmt(psi)} psi"
        if not h1 < head < h2:
            return None
        k_rows, fl = [], q_need * pick(rng, 0.45, 0.7, 0.01)
        for k in range(6):
            fl *= pick(rng, 1.15, 1.45, 0.01)
            drop = pick(rng, 0.25, 0.7, 0.01)
            k_rows.append((round(fl, 1 if si else 0), round(fl * (1 - drop), 1 if si else 0)))
        at_head = [a + (b_ - a) * (head - h1) / (h2 - h1) for a, b_ in k_rows]
        if not clear_of(q_need, at_head, 0.03):
            return None
        ok = [k for k, q in enumerate(at_head) if q >= q_need]
        if not ok:
            return None
        pump = ok[0]
        if pump == 0 and rng.random() < 0.7:
            return None
        powers = sorted(pick(rng, 1, 30, 0.5) for _ in range(6))
        if len(set(powers)) < 6:
            return None
        pump_rows = [[f"FP-{k + 1}", fmt(powers[k]), fmt(a), fmt(b_)] for k, (a, b_) in enumerate(k_rows)]

    chem = rng.choice(CHEMICALS)
    ppm = pick(rng, 100, 2000, 50) if diff in ("hard", "expert") else 0
    mass = dose_kg(ppm, vol, chem[1]) if si else dose_lb(ppm, vol, chem[1])
    mu = "kg" if si else "lb"
    prod_vol = mass / chem[2] if si else mass / (8.34 * chem[2])
    turns = rng.choice([3, 4, 5, 6])
    t_turn = turns * vol / q_need / 3600 if si else turns * vol / q_need / 60

    b = []
    if si:
        b.append(["flush flow", f"each pipe size needs Q = v x pi d^2 / 4 at the target velocity, d the inside "
                                "diameter of Table 2; the flush pump must supply the flow of the largest size "
                                "in the flush"])
        b.append(["volume", "pipe volume = pi d^2 / 4 x length, 1 m^3 = 1000 L, plus equipment in the flush"])
    else:
        b.append(["flush flow", "each pipe size needs Q = v x pi d^2 / 4 at the target velocity, d the inside "
                                "diameter of Table 2; 1 ft^3 = 7.48052 gal; the flush pump must supply the flow of "
                                "the largest size in the flush"])
        b.append(["volume", "pipe volume = pi d^2 / 4 x length in ft^3 x 7.48052 gal, plus equipment in the flush"])
    if diff == "expert":
        b.append(["units", "1 ft = 0.3048 m; 1 gal = 3.785412 L" + ("; head (m) = kPa / 9.81" if si else
                                                                     "; head (ft) = psi x 2.31")])
    if diff in ("medium", "hard"):
        b.append(["pump pick", "smallest pump in Table 4 whose rated flow is at least the needed flow"])
    if diff == "expert":
        b.append(["pump pick", "the lowest-power pump in Table 4 whose flow at the required head, linear between the "
                               "two listed heads, is at least the needed flow"])
        b.append(["turnovers", "one turnover = one system volume circulated at the needed flush flow"])
    if diff in ("hard", "expert"):
        b.append(["dose", "target mg/L of active ingredient over the system volume to be flushed; " +
                  ("product kg = mg/L x volume (L) / 10^6 / strength; product L = kg / SG" if si else
                   "product lb = mg/L x volume (gal) x 8.34 / 10^6 / strength; product gal = lb / (8.34 x SG)")])

    tables = [basis(b), table("Table 1: pipe runs", ["size", "length", "status"], runs),
              table("Table 2: inside diameters" + (" (mm)" if si else " (in), Schedule 40"),
                    ["size", "ID"], [[n if si else f'{n}"', fmt(dd)] for n, dd in sizes])]
    if equip:
        tables.append(table("Table 3: equipment water content", ["item", "volume", "status"], equip))
    if pump_rows:
        if diff == "expert":
            hu = "m" if si else "ft"
            tables.append(table("Table 4: flush pumps", ["pump", "motor kW", f"{qu} at {h1} {hu}", f"{qu} at {h2} {hu}"],
                                pump_rows))
        else:
            tables.append(table("Table 4: flush pumps", ["pump", f"rated flow {qu}"], pump_rows))

    vtxt = f"{fmt(v_t)} m/s" if si else f"{fmt(v_t)} ft/s"
    memo = f"Pre-commission flush of the heating water loop. Target flushing velocity {vtxt} in every pipe size."
    if diff == "expert":
        memo += f" The flush rig must deliver its flow against {head_txt}."
    if diff in ("hard", "expert"):
        memo += (f" Dose {chem[0]} to {fmt(ppm)} mg/L of active ingredient; the product is {fmt(chem[1] * 100)}% "
                 f"active by mass, SG {fmt(chem[2])}.")

    big = big_name if si else f'{big_name}"'
    q_lbl = f"the flush flow needed for the largest pipe size in the flush ({big}), in {qu}"
    if diff == "easy":
        q_lbl = f"the flush flow needed for the largest pipe size, in {qu}"
        deliv = [q_lbl, f"the water volume of the pipe runs, in {vu}"]
        parts = [num_part("flush flow", q_need, qu), num_part("volume", vol, vu)]
    elif diff == "medium":
        deliv = [q_lbl, "the flush pump from Table 4", f"the system volume to be flushed, in {vu}"]
        parts = [num_part("flush flow", q_need, qu), pick_part("pump", f"FP-{pump + 1}"), num_part("volume", vol, vu)]
    elif diff == "hard":
        deliv = [f"the flush flow needed for the largest pipe size in the flush, in {qu}", "the flush pump from Table 4",
                 f"the system volume to be flushed, in {vu}", f"the mass of product to dose, in {mu}"]
        parts = [num_part("flush flow", q_need, qu), pick_part("pump", f"FP-{pump + 1}"), num_part("volume", vol, vu),
                 num_part("product mass", mass, mu)]
    else:
        tu = "hours"
        deliv = [f"the flush flow needed for the largest pipe size in the flush, in {qu}", "the flush pump from Table 4",
                 f"the system volume to be flushed, in {vu}", f"the time for {turns} turnovers, in {tu}",
                 f"the mass of product to dose, in {mu}", f"the volume of product, in {'L' if si else 'gal'}"]
        parts = [num_part("flush flow", q_need, qu), pick_part("pump", f"FP-{pump + 1}"), num_part("volume", vol, vu),
                 num_part("turnover time", t_turn, tu), num_part("product mass", mass, mu),
                 num_part("product volume", prod_vol, "L" if si else "gal")]
    return {"question": packet("heating loop flush", memo, tables, deliv), "parts": parts,
            "work": {"q_need": q_need, "vol": vol, "pump": pump}}


# --- fire model mesh resolution

MESH_SOURCE = (
    "FDS User Guide mesh resolution: D* = (Q / (rho cp T sqrt g))^(2/5), D*/dx of 4, 10 and 16 for coarse, moderate "
    "and fine (NUREG-1824 validation range): https://cloudhpc.cloud/2022/10/12/fds-mesh-resolution-how-to-properly-"
    "calculate-fds-mesh-size, worked example https://fdstutorial.com/fds-mesh-sensitivity-analysis-example"
)
CELLS = [0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
CLASSES = [(16, "fine"), (10, "moderate"), (4, "coarse"), (0, "too coarse")]
FIRES = [("upholstered sofa", 1200, 3000), ("car in a car park", 3000, 8000), ("office workstation", 800, 2500),
         ("retail shelving", 2000, 7000), ("pool fire, diesel", 500, 4000), ("waste bin store", 300, 1500),
         ("warehouse rack", 5000, 20000), ("kiosk", 1500, 5000)]


def d_star(q_kw, rho=1.204, cp=1.005, t=293.0, g=9.81):
    return (q_kw / (rho * cp * t * math.sqrt(g))) ** 0.4


def mesh_class(ratio):
    return next(name for edge, name in CLASSES if ratio >= edge)


def cells(dims, dx):
    n = 1
    for length in dims:
        n *= math.ceil(round(length / dx, 6))
    return n


@task("fire_mesh_packet", "mechanical", MESH_SOURCE, DIFFICULTIES)
def fire_mesh_packet(rng, diff):
    # an outer mesh coarser than the fire mesh is never fine in practice, so expert asks among the other three
    classes = [c[1] for c in CLASSES][1 if diff == "expert" else 0:]
    return _retry(_mesh, rng, diff, want=rng.choice(classes))


def _mesh(rng, diff, want):
    fire, lo, hi = rng.choice(FIRES)
    t_amb = 293.0
    rho = 1.204
    area_txt = None
    if diff in ("hard", "expert"):
        hrrpua = pick(rng, 250, 2500, 50)
        if diff == "expert" and rng.random() < 0.5:
            area_ft2 = pick(rng, 5, 200, 1)
            area = area_ft2 * FT2_M2
            area_txt = f"{fmt(area_ft2)} ft^2"
        else:
            area = pick(rng, 0.5, 20, 0.1)
            area_txt = f"{fmt(area)} m^2"
        q = hrrpua * area
        if not lo <= q <= hi:
            return None
        hrr_txt = f"{fmt(hrrpua)} kW/m^2"
        if diff == "expert" and rng.random() < 0.4:
            hrr_btu = round(hrrpua / BTU_KW * FT2_M2, 2)
            hrrpua = hrr_btu * BTU_KW / FT2_M2
            q = hrrpua * area
            hrr_txt = f"{fmt(hrr_btu)} Btu/(s·ft^2)"
        if diff == "expert":
            t_c = pick(rng, 10, 35, 1)
            t_amb = t_c + 273
            rho = 353 / t_amb
    else:
        q = pick(rng, lo, hi, 50)
    ds = d_star(q, rho=rho, t=t_amb)
    cu = "m"

    b = [["D*", "characteristic fire diameter D* = (Q / (rho cp T sqrt(g)))^(2/5), Q in kW, cp = 1.005 kJ/(kg·K), "
                "g = 9.81 m/s^2" + (", rho = 1.204 kg/m^3, T = 293 K" if diff != "expert" else
                                    ", T = ambient in K (C + 273), rho = 353 / T kg/m^3")]]
    if diff in ("hard", "expert"):
        b.append(["fire size", "Q = heat release rate per unit area x burning area" +
                  ("; 1 Btu/s = 1.055056 kW, 1 ft^2 = 0.09290304 m^2" if diff == "expert" else "")])
    if diff != "easy":
        b.append(["resolution class", "D*/dx of 16 or more fine; 10 to under 16 moderate; 4 to under 10 coarse; under "
                                      "4 too coarse (FDS User Guide practice)"])
    if diff in ("medium", "expert"):
        b.append(["cell size", "the largest cell size in the allowed list with D*/dx at least the target "
                               f"(m: {', '.join(fmt(c) for c in CELLS)})"])
        b.append(["cell count", "cubic cells; cells along each side = length / dx rounded up to a whole number; "
                                "mesh cells = product of the three"])

    tables = [basis(b)]
    memo = f"Fire model (FDS) for {'an' if fire[0] in 'aeiou' else 'a'} {fire} design fire."
    if diff in ("hard", "expert"):
        memo += f" Burning area {area_txt}, heat release rate per unit area {hrr_txt}."
    else:
        memo += f" Peak heat release rate {fmt(q)} kW."
    if diff == "expert":
        memo += f" Ambient {fmt(t_amb - 273)} C."

    if diff == "easy":
        target = rng.choice([4, 10, 16])
        memo += f" Target D*/dx = {target}."
        deliv = ["the characteristic fire diameter D*, in m", f"the cell size giving D*/dx = {target}, in m"]
        parts = [num_part("D*", ds, cu), num_part("cell size", ds / target, cu)]
        work = {"ds": ds}
    elif diff == "medium":
        target = rng.choice([10, 16])
        x = ds / target
        if not clear_of(x, CELLS, 0.02) or not CELLS[0] < x < CELLS[-1]:
            return None
        dx = max(c for c in CELLS if c <= x)
        dims = [pick(rng, 6, 40, 0.5), pick(rng, 4, 25, 0.5), pick(rng, 2.5, 8, 0.1)]
        n_cells = cells(dims, dx)
        if not 2e5 <= n_cells <= 4e7:
            return None
        memo += (f" Target D*/dx = {target}. One mesh over the room, {fmt(dims[0])} m x {fmt(dims[1])} m x "
                 f"{fmt(dims[2])} m high.")
        deliv = ["the characteristic fire diameter D*, in m", "the cell size from the allowed list, in m",
                 "the number of cells in the mesh"]
        parts = [num_part("D*", ds, cu), num_part("cell size", dx, cu, 0.001), num_part("cells", n_cells, "cells")]
        work = {"ds": ds, "x": x}
    elif diff == "hard":
        band = {"fine": (16.5, 30), "moderate": (10.3, 15.5), "coarse": (4.2, 9.7), "too coarse": (2, 3.85)}[want]
        dx = round(ds / rng.uniform(*band), 2)
        if dx < 0.02:
            return None
        ratio = ds / dx
        if not clear_of(ratio, [4, 10, 16], 0.02):
            return None
        memo += f" The consultant proposes a uniform cell size of {fmt(dx)} m."
        deliv = ["the peak heat release rate Q, in kW", "the characteristic fire diameter D*, in m",
                 "the D*/dx of the proposed mesh", "its resolution class (fine, moderate, coarse or too coarse)"]
        parts = [num_part("Q", q, "kW"), num_part("D*", ds, cu), num_part("D*/dx", ratio, ""),
                 pick_part("class", mesh_class(ratio))]
        work = {"ds": ds, "ratio": ratio}
    else:
        target = rng.choice([10, 16, 20])
        k_out = rng.choice([2, 3, 4])
        x = ds / target
        if not clear_of(x, CELLS, 0.02) or not CELLS[0] < x < CELLS[-1]:
            return None
        dx = max(c for c in CELLS if c <= x)
        outer = k_out * dx
        ratio = ds / outer
        if not clear_of(ratio, [4, 10, 16], 0.02) or mesh_class(ratio) != want:
            return None
        fire_dims = [pick(rng, 3, 10, 0.5), pick(rng, 3, 10, 0.5), pick(rng, 2.5, 6, 0.1)]
        outer_dims = [pick(rng, 15, 60, 1), pick(rng, 10, 40, 1), fire_dims[2]]
        n_cells = cells(fire_dims, dx) + cells(outer_dims, outer)
        if not 2e5 <= n_cells <= 6e7:
            return None
        memo += (f" Target D*/dx = {target} in the fire mesh, {fmt(fire_dims[0])} m x {fmt(fire_dims[1])} m x "
                 f"{fmt(fire_dims[2])} m high. The outer mesh, {fmt(outer_dims[0])} m x {fmt(outer_dims[1])} m x "
                 f"{fmt(outer_dims[2])} m high, uses {k_out} times the fire mesh cell size (treat the meshes as separate "
                 "blocks, no overlap).")
        deliv = ["the peak heat release rate Q, in kW", "the characteristic fire diameter D*, in m",
                 "the fire mesh cell size from the allowed list, in m", "the total number of cells in both meshes",
                 "the D*/dx of the outer mesh", "the resolution class of the outer mesh"]
        parts = [num_part("Q", q, "kW"), num_part("D*", ds, cu), num_part("cell size", dx, cu, 0.001),
                 num_part("cells", n_cells, "cells"), num_part("outer D*/dx", ratio, ""),
                 pick_part("class", mesh_class(ratio))]
        work = {"ds": ds, "x": x, "ratio": ratio}
    return {"question": packet("fire model mesh resolution", memo, tables, deliv), "parts": parts, "work": work}


# --- steel member temperature in the standard fire

STEEL_SOURCE = (
    "EN 1991-1-2 3.2.1 ISO 834 curve, EN 1993-1-2 4.2.5 unprotected (4.25, ksh 4.26a) and protected (4.27) steel "
    "heating, 4.22 critical temperature, constant ca 600 J/(kg·K) as in the JRC worked examples: "
    "https://eurocodes.jrc.ec.europa.eu/sites/default/files/2022-06/2012_11_WS_fire.pdf, "
    "https://www.phd.eng.br/wp-content/uploads/2015/12/en.1993.1.2.2005.pdf"
)
SIGMA = 5.67e-8
RHO_STEEL, CA = 7850.0, 600.0
# (name, h, b, tw, tf, r mm, A cm^2, Wpl,y cm^3), European catalogue values
SECTIONS = [
    ("IPE200", 200, 100, 5.6, 8.5, 12, 28.48, 220.6), ("IPE240", 240, 120, 6.2, 9.8, 15, 39.12, 366.6),
    ("IPE270", 270, 135, 6.6, 10.2, 15, 45.94, 484.0), ("IPE300", 300, 150, 7.1, 10.7, 15, 53.81, 628.4),
    ("IPE330", 330, 160, 7.5, 11.5, 18, 62.61, 804.3), ("IPE360", 360, 170, 8.0, 12.7, 18, 72.73, 1019),
    ("IPE400", 400, 180, 8.6, 13.5, 21, 84.46, 1307), ("IPE450", 450, 190, 9.4, 14.6, 21, 98.82, 1702),
    ("IPE500", 500, 200, 10.2, 16.0, 21, 115.5, 2194), ("HEA200", 190, 200, 6.5, 10.0, 18, 53.83, 429.5),
    ("HEA240", 230, 240, 7.5, 12.0, 21, 76.84, 744.6), ("HEA300", 290, 300, 8.5, 14.0, 27, 112.5, 1383),
    ("HEB200", 200, 200, 9.0, 15.0, 18, 78.08, 642.5), ("HEB300", 300, 300, 11.0, 19.0, 27, 149.1, 1869),
]
PRODUCTS = [("board P1", 0.15, 800, 1700), ("spray S1", 0.12, 350, 1200), ("board P2", 0.20, 870, 1500)]
APV_ROWS = [80, 100, 120, 140, 160, 180, 200, 250, 300]
TCR_COLS = [500, 550, 600, 650, 700]
BOARDS = [10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80]


def iso834(t_min):
    return 20 + 345 * math.log10(8 * t_min + 1)


def perimeter(sec, sides=4):
    _, h, b, tw, _, r, _, _ = sec
    p = 2 * h + 4 * b - 2 * tw + (2 * math.pi - 8) * r
    return p - b if sides == 3 else p


def box_perimeter(sec, sides=4):
    _, h, b = sec[:3]
    return 2 * h + (b if sides == 3 else 2 * b)


def section_factor(p_mm, a_cm2):
    return 10 * p_mm / a_cm2


def unprotected_step(theta, t_s, dt, kam, ca=CA, eps=0.7, alpha=25.0):
    gm = (iso834(t_s / 60) + iso834((t_s + dt) / 60)) / 2
    h = alpha * (gm - theta) + eps * SIGMA * ((gm + 273) ** 4 - (theta + 273) ** 4)
    return theta + kam / (ca * RHO_STEEL) * h * dt


def protected_phi(apv, dp, rho_p, cp_p, ca=CA):
    return cp_p * rho_p * dp * apv / (ca * RHO_STEEL)


def protected_step(theta, t_s, dt, apv, dp, lam, rho_p, cp_p, ca=CA):
    g0, g1 = iso834(t_s / 60), iso834((t_s + dt) / 60)
    phi = protected_phi(apv, dp, rho_p, cp_p, ca)
    d = lam * apv / (dp * ca * RHO_STEEL) * ((g0 + g1) / 2 - theta) / (1 + phi / 3) * dt - (math.exp(phi / 10) - 1) * (g1 - g0)
    if d < 0 and g1 > g0:
        d = 0.0
    return theta + d


def heat_path(step, t0, theta0, dt, n):
    temps, t = [theta0], t0
    for _ in range(n):
        temps.append(step(temps[-1], t, dt))
        t += dt
    return temps


def time_to(temps, t0, dt, target):
    for k in range(1, len(temps)):
        if temps[k] >= target:
            return t0 + dt * (k - 1 + (target - temps[k - 1]) / (temps[k] - temps[k - 1]))
    return None


def critical_temp(mu0):
    return 39.19 * math.log(1 / (0.9674 * mu0**3.833) - 1) + 482


def protected_temp_at(minutes, apv, dp, lam, rho_p, cp_p, dt=30):
    th, t = 20.0, 0.0
    for _ in range(int(minutes * 60 / dt)):
        th = protected_step(th, t, dt, apv, dp, lam, rho_p, cp_p)
        t += dt
    return th


_thickness_cache = {}


def thickness_table(product, minutes):
    """Least thickness in whole mm keeping the steel at or under each critical temperature at the rating time."""
    key = (product, minutes)
    if key not in _thickness_cache:
        _, lam, rho_p, cp_p = product
        out = {}
        for apv in APV_ROWS:
            for tcr in TCR_COLS:
                lo, hi = 4, 121  # temp(lo) > tcr assumed, temp(hi) checked
                if protected_temp_at(minutes, apv, hi / 1000, lam, rho_p, cp_p) > tcr:
                    out[apv, tcr] = None
                    continue
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if protected_temp_at(minutes, apv, mid / 1000, lam, rho_p, cp_p) <= tcr:
                        hi = mid
                    else:
                        lo = mid
                out[apv, tcr] = hi
        _thickness_cache[key] = out
    return _thickness_cache[key]


@task("steel_fire_packet", "mechanical", STEEL_SOURCE, DIFFICULTIES)
def steel_fire_packet(rng, diff):
    return _retry(_steel_expert if diff == "expert" else _steel, rng, diff)


def _steel_basis(dt, unprotected=True):
    rows = [["fire curve", "ISO 834: theta_g = 20 + 345 log10(8 t + 1), t in minutes, C"]]
    if unprotected:
        rows.append(["steel heating", f"EN 1993-1-2 4.25 step by step, dt = {dt} s: d_theta = ksh (Am/V) / (ca rho_a) "
                                      "h_net dt; h_net = 25 (theta_g - theta_a) + 0.7 x 5.67e-8 x [(theta_g + 273)^4 "
                                      "- (theta_a + 273)^4]; theta_g = mean of the curve at the start and end of the "
                                      "step, theta_a = steel at the start of the step"])
    rows.append(["steel", "rho_a = 7850 kg/m^3, ca = 600 J/(kg·K) constant; carry full precision between steps"])
    return rows


def _steel(rng, diff):
    dt = 30
    n_steps = {"easy": 3, "medium": rng.choice([4, 5]), "hard": rng.choice([5, 6])}[diff]
    sec = rng.choice(SECTIONS)
    sides = 4 if sec[0].startswith("HE") or rng.random() < 0.5 else 3
    p = perimeter(sec, sides)
    amv = section_factor(p, sec[6])
    amv_b = section_factor(box_perimeter(sec, sides), sec[6])
    ksh = 0.9 * amv_b / amv if diff == "hard" else 1.0
    if diff == "easy":
        kam = pick(rng, 60, 250, 1)
    else:
        kam = ksh * amv

    full = heat_path(lambda th, t, d: unprotected_step(th, t, d, kam), 0.0, 20.0, dt, 240)
    if diff == "hard":
        tcr = pick(rng, 500, 700, 1)
        j = next((k for k, th in enumerate(full) if th >= tcr), None)
        if j is None:
            return None
        start = j - rng.randint(2, n_steps - 1)
    else:
        start = rng.randint(4, 40)
        tcr = None
    if start < 1:
        return None
    t0 = start * dt
    theta0 = round(full[start])
    temps = heat_path(lambda th, t, d: unprotected_step(th, t, d, kam), t0, theta0, dt, n_steps)
    t_end = (t0 + n_steps * dt) / 60
    if diff == "hard":
        t_cr = time_to(temps, t0, dt, tcr)
        if t_cr is None or theta0 >= tcr:
            return None

    b = _steel_basis(dt)
    if diff != "easy":
        b.append(["section factor", "Am/V = exposed perimeter / area; I-section perimeter exposed on 4 sides = 2h + 4b "
                                    "- 2tw + (2 pi - 8) r, on 3 sides (top flange under a slab) subtract b"])
    if diff == "hard":
        b.append(["shadow effect", "ksh = 0.9 (Am/V)b / (Am/V), (Am/V)b the box value: box perimeter 2h + 2b on 4 "
                                   "sides, 2h + b on 3 sides"])
        b.append(["critical time", "linear between the step-end temperatures that bracket the critical temperature"])
    elif diff == "medium":
        b.append(["shadow effect", "take ksh = 1.0"])
    tables = [basis(b)]
    if diff != "easy":
        picks = rng.sample([s for s in SECTIONS if s is not sec], 3) + [sec]
        rng.shuffle(picks)
        tables.append(table("Table 1: sections", ["section", "h mm", "b mm", "tw mm", "tf mm", "r mm", "A cm^2"],
                            [[s[0]] + [fmt(v) for v in s[1:7]] for s in picks]))
        expo = "4 sides (column)" if sec[0].startswith("HE") else (
            "4 sides" if sides == 4 else "3 sides, top flange under the concrete slab")
        memo = f"Unprotected {sec[0]} member, exposed on {expo}, in the ISO 834 standard fire."
    else:
        memo = f"Unprotected steel member, ksh Am/V = {fmt(kam)} m^-1, in the ISO 834 standard fire."
    memo += (f" The heating sheet gives the steel at {fmt(theta0)} C at t = {fmt(t0 / 60)} min; continue it for "
             f"{n_steps} steps of {dt} s from there.")
    if diff == "hard":
        memo += f" Critical temperature {fmt(tcr)} C."

    if diff == "easy":
        deliv = [f"the gas temperature at t = {fmt(t_end)} min, in C",
                 f"the steel temperature at t = {fmt(t_end)} min, in C"]
        parts = [num_part("gas temperature", iso834(t_end), "C"), num_part("steel temperature", temps[-1], "C")]
    elif diff == "medium":
        deliv = ["the section factor Am/V, in m^-1", f"the gas temperature at t = {fmt(t_end)} min, in C",
                 f"the steel temperature at t = {fmt(t_end)} min, in C"]
        parts = [num_part("Am/V", amv, "1/m"), num_part("gas temperature", iso834(t_end), "C"),
                 num_part("steel temperature", temps[-1], "C")]
    else:
        deliv = ["the section factor Am/V, in m^-1", "the shadow factor ksh",
                 f"the steel temperature at t = {fmt(t_end)} min, in C",
                 "the time the steel reaches the critical temperature, in min"]
        parts = [num_part("Am/V", amv, "1/m"), num_part("ksh", ksh, ""), num_part("steel temperature", temps[-1], "C"),
                 num_part("critical time", t_cr / 60, "min")]
    return {"question": packet("steel member in the standard fire", memo, tables, deliv), "parts": parts,
            "work": {"kam": kam, "temps": temps, "t0": t0, "amv": amv}}


def _steel_expert(rng, diff):
    dt = 30
    n_steps = rng.choice([4, 5, 6])
    sec = rng.choice(SECTIONS)
    column = sec[0].startswith("HE")
    sides = 4 if column else 3
    apv = section_factor(box_perimeter(sec, sides), sec[6])
    if not APV_ROWS[0] < apv < APV_ROWS[-1] or not clear_of(apv, APV_ROWS, 0.02):
        return None
    fy = rng.choice([235, 275, 355])
    m_res = sec[7] * fy / 1000  # kN m with gamma_M,fi = 1.0
    mu0 = pick(rng, 0.25, 0.7, 0.01)
    m_fi = round(mu0 * m_res, 1)
    mu0 = m_fi / m_res
    tcr = critical_temp(mu0)
    if not TCR_COLS[0] < tcr < TCR_COLS[-1] + 50 or not clear_of(tcr, TCR_COLS, 0.02):
        return None
    product = rng.choice(PRODUCTS)
    name, lam, rho_p, cp_p = product
    minutes = rng.choice([60, 90, 120])
    tab = thickness_table(product, minutes)
    row = next(r for r in APV_ROWS if r >= apv)
    col = max(c for c in TCR_COLS if c <= tcr)
    need = tab[row, col]
    if need is None or need > BOARDS[-1]:
        return None
    board = next(x for x in BOARDS if x >= need)

    trial = rng.choice([x for x in BOARDS if 10 <= x <= 40])
    dp = trial / 1000
    phi = protected_phi(apv, dp, rho_p, cp_p)

    def step(th, t, d):
        return protected_step(th, t, d, apv, dp, lam, rho_p, cp_p)

    start = minutes * 2 - n_steps - rng.randint(0, 20)
    full = heat_path(step, 0.0, 20.0, dt, start)
    t0 = start * dt
    theta0 = round(full[-1])
    if not 200 <= theta0 <= 750:
        return None
    temps = heat_path(step, t0, theta0, dt, n_steps)
    t_end = (t0 + n_steps * dt) / 60

    b = _steel_basis(dt, unprotected=False)
    b += [
        ["protected heating", f"EN 1993-1-2 4.27 step by step, dt = {dt} s: d_theta = lam_p (Ap/V) / (dp ca rho_a) x "
                              "(theta_g - theta_a) / (1 + phi/3) x dt - (e^(phi/10) - 1) d_theta_g, phi = cp rho_p dp "
                              "(Ap/V) / (ca rho_a); theta_g = mean of the curve at the start and end of the step, "
                              "d_theta_g = its rise over the step, theta_a at the start; a negative d_theta is taken "
                              "as 0"],
        ["section factor", "board or box protection: Ap/V = box perimeter / area, 2h + 2b on 4 sides, 2h + b on 3 sides "
                           "(beam under a slab)"],
        ["critical temperature", "EN 1993-1-2 4.22: theta_cr = 39.19 ln[1 / (0.9674 mu0^3.833) - 1] + 482, "
                                 "mu0 = M_fi,Ed / (Wpl fy), gamma_M,fi = 1.0"],
        ["thickness pick", f"Table 2 row: smallest Ap/V at least the member's; column: highest critical temperature "
                           f"not above the member's; then the thinnest stock thickness at least that value (mm: "
                           f"{', '.join(fmt(x) for x in BOARDS)})"],
    ]
    picks = rng.sample([s for s in SECTIONS if s is not sec], 3) + [sec]
    rng.shuffle(picks)
    tables = [
        basis(b),
        table("Table 1: sections", ["section", "h mm", "b mm", "tw mm", "tf mm", "r mm", "A cm^2", "Wpl,y cm^3"],
              [[s[0]] + [fmt(v) for v in s[1:]] for s in picks]),
        table(f"Table 2: {name} thickness (mm) for R{minutes}, by Ap/V (rows, m^-1) and critical temperature "
              "(columns, C)", ["Ap/V"] + [str(c) for c in TCR_COLS],
              [[str(r)] + [str(tab[r, c]) if tab[r, c] else "-" for c in TCR_COLS] for r in APV_ROWS]),
    ]
    what = "column, boxed on 4 sides" if column else "beam under a concrete slab, boxed on 3 sides"
    memo = (f"{sec[0]} {what}, S{fy} (fy = {fy} MPa), required R{minutes}. Fire design moment M_fi,Ed = {fmt(m_fi)} kN·m. "
            f"Protection {name}: lam_p = {fmt(lam)} W/(m·K), rho_p = {fmt(rho_p)} kg/m^3, cp = {fmt(cp_p)} J/(kg·K). "
            f"For the check sheet with a trial {trial} mm layer, the steel is at {fmt(theta0)} C at t = "
            f"{fmt(t0 / 60)} min; continue for {n_steps} steps of {dt} s.")
    deliv = ["the critical temperature, in C", "the section factor Ap/V, in m^-1", f"phi for the trial {trial} mm layer",
             f"the steel temperature at t = {fmt(t_end)} min with the trial layer, in C",
             f"the {name} thickness to specify for R{minutes}, in mm"]
    parts = [num_part("critical temperature", tcr, "C"), num_part("Ap/V", apv, "1/m"), num_part("phi", phi, ""),
             num_part("steel temperature", temps[-1], "C"), num_part("thickness", float(board), "mm", 0.001)]
    return {"question": packet("fire protection of a steel member", memo, tables, deliv), "parts": parts,
            "work": {"apv": apv, "tcr": tcr, "need": need, "board": board, "row": row, "col": col, "temps": temps}}
