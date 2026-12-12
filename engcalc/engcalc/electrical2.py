"""Electrical power packets: available fault current, a medium voltage cable in a duct bank, a PV interconnection
screen and a service transformer with its protection.

Every packet carries its own design basis (Table 0) with the method, factors and rounding rule for each pick, so the
answer rests on what the prompt says and not on a remembered code edition. Conductor, cable, C value and demand
tables are packet tables with illustrative values, not copies of NEC or manufacturer tables.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, interp_rows, num_part, packet, pick_part, table

SQRT3 = math.sqrt(3)
FT = 0.3048
MILE_KM = 1.609344
HP_KW = 0.7457


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


def _list(xs):
    return ", ".join(fmt(x) for x in xs)


# --- available fault current, point-to-point

FAULT_SOURCE = (
    "Bussmann / Eaton point-to-point method: Isc = FLA x 100 / %Z on an infinite bus, second-transformer step "
    "f = Isc,p Vp 1.732 %Z / (100000 kVA), conductor step f = 1.732 L I / (C n E), M = 1 / (1 + f), motor contribution "
    "4 x motor FLA, UL 1561 %Z tolerance x 0.9: "
    "https://files.engineering.com/files/09ac941e-866e-4b45-9a7e-e59d686d32ee/Point_to_Point_Short_Circuit_Calculations.PDF, "
    "worked example https://entogo.ca/insights/battery-storage-interconnection-transformer-sizing"
)
RATINGS_KA = [10, 14, 18, 22, 25, 35, 42, 50, 65, 85, 100, 125, 150, 200]
# copper, 600 V, three single conductors: C (ft/ohm) in steel and in nonmagnetic conduit, and the per-set ampacity
# used only to draw a realistic number of sets. packet table
C_TABLE = [
    ("1/0", 8880, 9290, 150), ("2/0", 10720, 11390, 175), ("3/0", 12800, 13890, 200), ("4/0", 15030, 16630, 230),
    ("250", 16450, 18560, 255), ("350", 19650, 22700, 310), ("500", 22150, 26680, 380), ("750", 24100, 29700, 475),
]
# nameplate full-load amps by hp, before a small per-motor spread
MOTOR_FLA = {
    480: {10: 14, 15: 21, 20: 27, 25: 34, 30: 40, 40: 52, 50: 65, 60: 77, 75: 96, 100: 124, 125: 156},
    208: {5: 16.7, 7.5: 24.2, 10: 30.8, 15: 46.2, 20: 59.4, 25: 74.8, 30: 88, 40: 114},
}
CONDUITS = [("PVC", 2), ("aluminium", 2), ("steel (RMC)", 1), ("steel (EMT)", 1)]


def transformer_fla(kva, v):
    return kva * 1000 / (SQRT3 * v)


def infinite_bus_isc(kva, v, z_pct):
    return transformer_fla(kva, v) * 100 / z_pct


def secondary_isc(i_primary, vp, vs, kva, z_pct):
    """Bussmann procedure for a transformer with a known primary fault current (three phase)."""
    f = i_primary * vp * SQRT3 * z_pct / (100000 * kva)
    return vp / vs * i_primary / (1 + f)


def point_to_point(i, length_ft, c, n, v):
    f = SQRT3 * length_ft * i / (c * n * v)
    return i / (1 + f)


def lowest_rating(ka):
    return next(r for r in RATINGS_KA if r >= ka)


@task("fault_packet", "electrical", FAULT_SOURCE, DIFFICULTIES)
def fault_packet(rng, diff):
    return _retry(_fault, rng, diff)


def _run(rng, sizes, need_amps, metric):
    """A conductor run: (size, C, n, length in ft, text). Sets drawn so the run carries need_amps."""
    size, c_steel, c_nm, amp = rng.choice(sizes)
    n = math.ceil(need_amps / amp)
    conduit, col = rng.choice(CONDUITS)
    c = c_nm if col == 2 else c_steel
    if metric:
        m = pick(rng, 4, 90, 0.5)
        length, ltxt = m / FT, f"{fmt(m)} m"
    else:
        length = pick(rng, 10, 300, 5)
        ltxt = f"{fmt(length)} ft"
    sets = f"{n} sets" if n > 1 else "1 set"
    return size, c, n, length, f"{sets} of {size} copper, {ltxt} in {conduit} conduit"


def _fault(rng, diff):
    low = rng.random() < 0.3
    vs = 208 if low else 480
    kva = rng.choice([75, 112.5, 150, 225, 300, 500] if low else [300, 500, 750, 1000, 1500, 2000, 2500])
    z = pick(rng, 2.0, 5.5, 0.1) if low else pick(rng, 3.0, 6.5, 0.25)
    z_used = 0.9 * z if diff == "expert" else z
    vp = rng.choice([4160, 12470, 13200, 13800])
    finite = diff == "medium" or (diff in ("hard", "expert") and rng.random() < 0.6)
    fla = transformer_fla(kva, vs)
    if finite:
        if rng.random() < 0.5:
            mva = pick(rng, 40, 500, 10)
            i_p = mva * 1e6 / (SQRT3 * vp)
            src = f"{fmt(mva)} MVA three-phase short-circuit capacity at the {fmt(vp / 1000)} kV primary"
        else:
            i_p = pick(rng, 3, 30, 0.5) * 1000
            src = f"{fmt(i_p / 1000)} kA three-phase symmetrical fault current at the {fmt(vp / 1000)} kV primary"
        if not 3000 <= i_p <= 40000:
            return None
        i_t = secondary_isc(i_p, vp, vs, kva, z_used)
    else:
        src = "infinite bus (take the source impedance as zero)"
        i_t = infinite_bus_isc(kva, vs, z_used)
    work = {"i_t": i_t, "fla": fla, "finite": finite}

    metric_run = rng.randint(0, 1) if diff == "expert" else None
    runs, i_msb, i_p1 = [], i_t, None
    if diff != "easy":
        size, c, n, length, text = _run(rng, C_TABLE[2:], 1.25 * fla, metric_run == 0)
        if n > 12:
            return None
        i_msb = point_to_point(i_t, length, c, n, vs)
        runs.append(f"Service conductors from T1 to switchboard MSB: {text}.")
    if diff in ("hard", "expert"):
        panel = rng.choice([100, 225, 400, 600, 800])
        n2 = 1 if panel <= 400 else 2
        fits = [r for r in C_TABLE if r[3] * n2 >= panel][:2]
        size, c, n, length, text = _run(rng, fits, panel, metric_run == 1)
        i_p1 = point_to_point(i_msb, length, c, n, vs)
        runs.append(f"Feeder from MSB to panel P1 ({panel} A): {text}.")

    motor_rows, motor_a = [], 0.0
    if diff in ("hard", "expert"):
        hps = list(MOTOR_FLA[vs])
        for k in range(rng.randint(2, 4)):
            hp = rng.choice(hps)
            a = round(MOTOR_FLA[vs][hp] * pick(rng, 0.95, 1.05, 0.01), 1)
            motor_a += a
            where = rng.choice(["MSB", "P1"])
            motor_rows.append([f"M{k + 1}", fmt(hp), fmt(a), where, "running"])
        others = [("T2", "running"), ("MSB", "removed"), ("P1", "spare, not connected")]
        for k, (where, status) in enumerate(rng.sample(others, 1 if diff == "hard" else 2)):
            hp = rng.choice(hps)
            motor_rows.append([f"M{len(motor_rows) + 1}", fmt(hp), fmt(MOTOR_FLA[vs][hp]), where, status])
        rng.shuffle(motor_rows)
        for k, r in enumerate(motor_rows):
            r[0] = f"M{k + 1}"
        if motor_a > 0.5 * fla:
            return None
    motor_c = 4 * motor_a
    work["motor_c"] = motor_c

    ka_t, ka_msb = i_t / 1000, (i_msb + motor_c) / 1000
    ka_p1 = None if i_p1 is None else (i_p1 + motor_c) / 1000
    checked = [ka_t] if diff == "easy" else [ka_msb] if diff == "medium" else [ka_msb, ka_p1]
    if max(checked) > RATINGS_KA[-1] or not all(clear_of(x, RATINGS_KA, 0.02) for x in checked):
        return None
    # below 10 kA every pick is the 10 kA floor, which would crowd the spread
    if min(checked) < 7:
        return None

    rows = [["method", "Bussmann point-to-point, three-phase bolted fault, symmetrical rms amperes"]]
    if finite:
        rows.append(["transformer", "where the source is in MVA, Isc,p = MVA x 10^6 / (1.732 Vp); f = Isc,p x Vp x "
                                    "1.732 x %Z / (100000 x kVA), M = 1/(1+f), Isc,s = (Vp/Vs) x M x Isc,p, all "
                                    "voltages line-to-line"])
    else:
        rows.append(["transformer", "Isc = FLA x 100 / %Z, FLA = kVA x 1000 / (1.732 x secondary line-to-line V)"])
    if diff == "expert":
        rows.append(["%Z", "UL 1561 tolerance: use 0.9 x nameplate %Z for the worst-case fault"])
    if diff != "easy":
        rows.append(["conductors", "f = 1.732 x L x I / (C x n x E), M = 1/(1+f), I downstream = I x M; L one-way "
                                   "length in ft, n sets in parallel, E line-to-line V, I the fault at the start of "
                                   "the run without motor contribution; C from Table 2 (PVC and aluminium conduit are "
                                   "nonmagnetic)"])
    if motor_rows:
        rows.append(["motors", "add 4 x the summed nameplate FLA of every running motor on T1 (MSB and P1) to the "
                               "fault at each bus; not reduced by conductors"])
    rows.append(["interrupting rating", f"lowest standard rating at least the bus fault, motors included (kA: "
                                        f"{_list(RATINGS_KA)})"])
    tables = [basis(rows)]
    if motor_rows:
        tables.append(table("Table 1: motors", ["motor", "hp", "nameplate FLA A", "fed from", "status"], motor_rows))
    if diff != "easy":
        tables.append(table("Table 2: C values, copper, 600 V, three single conductors (packet table)",
                            ["size AWG/kcmil", "steel conduit", "nonmagnetic conduit"],
                            [[r[0], r[1], r[2]] for r in C_TABLE]))

    sec = "208Y/120" if low else "480Y/277"
    memo = (f"Fault duty for the new service. Source: {src}. Transformer T1: {fmt(kva)} kVA, {fmt(vp / 1000)} kV to "
            f"{sec} V, {fmt(z)}% nameplate impedance. " + " ".join(runs))
    if diff == "easy":
        memo += " Switchboard MSB is close-coupled to T1: its fault duty is the T1 secondary terminal fault."
    deliverables, parts = [], []
    if diff in ("easy", "medium", "expert"):
        deliverables.append("the three-phase fault current at the T1 secondary terminals, motors excluded, in kA")
        parts.append(num_part("terminal fault", ka_t, "kA"))
    if diff == "easy":
        deliverables.append("the interrupting rating for MSB, in kA")
        parts.append(num_part("MSB rating", float(lowest_rating(ka_t)), "kA", 0.001))
    else:
        if diff == "medium":
            deliverables.append("the fault current at MSB, in kA")
        else:
            deliverables.append("the fault current at MSB including motor contribution, in kA")
        deliverables.append("the interrupting rating for MSB, in kA")
        parts += [num_part("MSB fault", ka_msb, "kA"), num_part("MSB rating", float(lowest_rating(ka_msb)), "kA", 0.001)]
    if diff in ("hard", "expert"):
        deliverables += ["the fault current at P1 including motor contribution, in kA",
                         "the interrupting rating for P1, in kA"]
        parts += [num_part("P1 fault", ka_p1, "kA"), num_part("P1 rating", float(lowest_rating(ka_p1)), "kA", 0.001)]
    return {"question": packet("available fault current, service T1", memo, tables, deliverables), "parts": parts,
            "work": work}


# --- medium voltage cable in a duct bank

MV_CABLE_SOURCE = (
    "Three-phase I = S / (1.732 V); duct-bank ampacity times soil resistivity, depth and grouping factors (packet "
    "tables, IEEE 835 / NEC 311.60 style); VD = 1.732 I L (R cos phi + X sin phi): "
    "https://www.visionmatrixinstitute.com/blog/voltage-drop-calculation-formula-examples; losses 3 I^2 R, loss "
    "factor 0.3 LF + 0.7 LF^2: https://gridintegration.lbl.gov/sites/default/files/2025-03/REFA_documentation.pdf; "
    "present worth of a uniform annual cost (1 - (1 + i)^-n) / i and economic sizing by lowest total cost: "
    "https://elek.com/articles/economic-and-energy-efficient-cable-sizing"
)
# 15 kV class, single-conductor copper, 90 °C, one circuit per duct bank at rho 90 and 0.75 m to the top of the bank:
# (size, ampacity A, R ohm/1000 ft at 90 °C, X ohm/1000 ft, installed cost USD per ft of three-phase circuit).
# packet table
MV_CABLES = [
    ("1/0", 215, 0.129, 0.054, 27), ("2/0", 245, 0.102, 0.052, 29), ("4/0", 320, 0.0642, 0.049, 34),
    ("250", 350, 0.0544, 0.048, 37), ("350", 425, 0.0390, 0.046, 43), ("500", 505, 0.0276, 0.044, 51),
    ("750", 620, 0.0187, 0.042, 66), ("1000", 705, 0.0143, 0.041, 80),
]
RHO = [(60, 1.08), (90, 1.0), (120, 0.93), (150, 0.87), (200, 0.79)]
DEPTH = [(0.75, 1.0), (1.0, 0.97), (1.25, 0.95), (1.5, 0.93), (2.0, 0.9)]
BANK = [(1, 1.0), (2, 0.88), (3, 0.8), (4, 0.75), (6, 0.67)]


def pw_factor(rate, years):
    """Present worth of 1 per year for n years at rate i, paid at each year end."""
    return (1 - (1 + rate) ** -years) / rate


def loss_factor(load_factor):
    return 0.3 * load_factor + 0.7 * load_factor**2


def vd_pct(i, r, x, pf, length, v):
    """Three phase, R and X per unit length, length in the same unit, V line-to-line."""
    return SQRT3 * i * (r * pf + x * math.sqrt(1 - pf * pf)) * length / v * 100


def loss_kw(i, r, length, phases=3):
    """I^2 R loss in kW, R per unit length times the one-way length."""
    return phases * i * i * r * length / 1000


@task("mv_cable_packet", "electrical", MV_CABLE_SOURCE, DIFFICULTIES)
def mv_cable_packet(rng, diff):
    return _retry(_mv_cable, rng, diff)


def _mv_cable(rng, diff):
    v = rng.choice([12470, 13200, 13800])
    pf = pick(rng, 0.85, 0.97, 0.01)
    if diff == "expert":
        mw = pick(rng, 1.5, 11, 0.05)
        kva = mw * 1000 / pf
        load_text = f"{fmt(mw)} MW at {fmt(pf)} power factor lagging"
    else:
        kva = pick(rng, 2000, 12000, 50)
        load_text = f"{fmt(kva)} kVA at {fmt(pf)} power factor lagging"
    i = kva * 1000 / (SQRT3 * v)

    rho, k_rho = rng.choice(RHO)
    depth, k_depth = DEPTH[0]
    n_circ, k_bank = BANK[0]
    site = f"native soil thermal resistivity {fmt(rho)} °C·cm/W"
    if diff != "easy":
        depth, k_depth = rng.choice(DEPTH)
        n_circ, k_bank = rng.choice(BANK)
        if diff == "expert":
            # survey gives a resistivity and depth between rows
            rho = pick(rng, 60, 200, 5)
            k_rho = interp_rows(RHO, rho)[0]
            depth_ft = pick(rng, 2.5, 6.5, 0.25)
            depth = depth_ft * FT
            if not DEPTH[0][0] <= depth <= DEPTH[-1][0]:
                return None
            k_depth = interp_rows(DEPTH, depth)[0]
            site = (f"measured soil thermal resistivity {fmt(rho)} °C·cm/W, {fmt(depth_ft)} ft from grade to the top "
                    "of the bank")
        else:
            site = f"soil thermal resistivity {fmt(rho)} °C·cm/W, {fmt(depth)} m from grade to the top of the bank"
        if diff in ("hard", "expert") and n_circ > 1:
            spare = rng.randint(1, 2)
            site += (f"; the bank carries this circuit and {n_circ - 1} existing loaded "
                     f"circuit{'s' if n_circ > 2 else ''}, plus {spare} empty spare duct{'s' if spare > 1 else ''}")
        else:
            site += f"; {n_circ} loaded circuit{'s' if n_circ > 1 else ''} in the bank including this one"
    else:
        site += "; this is the only circuit in the bank, at the standard 0.75 m depth"
    k = k_rho * k_depth * k_bank
    need = i / k
    amps = [c[1] for c in MV_CABLES]
    if need > amps[-1] or not clear_of(need, amps, 0.02):
        return None
    first = next(j for j, c in enumerate(MV_CABLES) if c[1] >= need)
    size = MV_CABLES[first][0]
    work = {"i": i, "k": k, "need": need}

    if diff == "expert":
        length_m = pick(rng, 400, 4000, 10)
        length = length_m / FT / 1000
        route = f"Route length {fmt(length_m)} m one way."
    else:
        length_ft = pick(rng, 800, 12000, 50)
        length = length_ft / 1000
        route = f"Route length {fmt(length_ft)} ft one way."
    vds = [vd_pct(i, c[2], c[3], pf, length, v) for c in MV_CABLES]
    if vds[first] > 3:
        return None

    rows = [["load current", "three phase, I = S / (1.732 x line-to-line V), S in VA"],
            ["ampacity", "Table 1 ampacity x every applicable correction factor must be at least the load current; "
                         "the smallest such size"]]
    if diff == "easy":
        rows.append(["correction", "soil resistivity factor from Table 2 only (single circuit at the standard depth)"])
    elif diff == "expert":
        rows.append(["correction", "soil resistivity (Table 2), depth (Table 3) and loaded circuits in the bank "
                                   "(Table 4) factors multiplied; Tables 2 and 3 linear between rows; spare ducts "
                                   "are not circuits"])
    else:
        rows.append(["correction", "soil resistivity (Table 2), depth (Table 3) and loaded circuits in the bank "
                                   "(Table 4) factors multiplied; spare ducts are not circuits"])
    deliverables = ["the load current, in A", "the smallest cable size meeting ampacity (as written in Table 1)"]
    parts = [num_part("load current", i, "A"), pick_part("ampacity size", size)]

    if diff in ("medium", "hard"):
        rows.append(["voltage drop", "VD% = 1.732 x I x L x (R cos phi + X sin phi) / V x 100, at the load current, "
                                     "L one-way, R and X from Table 1"])
        deliverables.append("the voltage drop on that size, in % of nominal")
        parts.append(num_part("voltage drop", vds[first], "%"))
    if diff == "hard":
        lsf = pick(rng, 0.25, 0.7, 0.01)
        price = pick(rng, 0.06, 0.18, 0.005)
        annual = loss_kw(i, MV_CABLES[first][2], length) * 8760 * lsf * price
        rows.append(["losses", f"3 I^2 R L at the load current, R at 90 °C from Table 1, times 8760 h times loss "
                               f"factor {fmt(lsf)}; energy at {fmt(price)} USD/kWh"])
        deliverables.append("the annual cost of the I^2R losses on that size, in USD per year")
        parts.append(num_part("annual loss cost", annual, "USD/yr"))
        work["annual"] = annual
    if diff == "expert":
        lf = pick(rng, 0.35, 0.85, 0.01)
        lsf = loss_factor(lf)
        price = pick(rng, 0.06, 0.18, 0.005)
        rate = pick(rng, 0.04, 0.1, 0.005)
        years = rng.choice([15, 20, 25, 30, 40])
        pwf = pw_factor(rate, years)
        pw = [loss_kw(i, c[2], length) * 8760 * lsf * price * pwf for c in MV_CABLES]
        total = [c[4] * length * 1000 + p for c, p in zip(MV_CABLES, pw)]
        cands = sorted(range(first, len(MV_CABLES)), key=lambda j: total[j])
        if len(cands) < 2 or total[cands[1]] < 1.02 * total[cands[0]]:
            return None
        best = cands[0]
        if vds[best] > 3:
            return None
        rows += [
            ["losses", "3 I^2 R L at the load current, R at 90 °C from Table 1, times 8760 h times the loss factor "
                       "0.3 LF + 0.7 LF^2 (LF = annual load factor)"],
            ["study", f"{years} years at {fmt(rate * 100)}% per year, annual loss cost paid at each year end: present "
                      f"worth = annual cost x (1 - (1 + i)^-n) / i"],
            ["economic size", "lowest installed cost (Table 1, per ft of route) plus present worth of losses, among "
                              "the ampacity size and every larger size"],
            ["voltage drop", "VD% = 1.732 x I x L x (R cos phi + X sin phi) / V x 100 at the load current"],
        ]
        deliverables += ["the present worth of losses on the ampacity size, in USD",
                         "the economic cable size (as written in Table 1)",
                         "the voltage drop on the economic size, in % of nominal"]
        parts += [num_part("loss present worth", pw[first], "USD"), pick_part("economic size", MV_CABLES[best][0]),
                  num_part("voltage drop", vds[best], "%")]
        route += f" Annual load factor {fmt(lf)}, energy {fmt(price)} USD/kWh."
        work.update({"lsf": lsf, "pwf": pwf, "total": total, "best": best})

    tables = [basis(rows),
              table("Table 1: 15 kV copper cable in duct, one circuit, rho 90, 0.75 m (packet table)",
                    ["size AWG/kcmil", "ampacity A", "R ohm/1000 ft", "X ohm/1000 ft", "installed USD/ft"],
                    [[c[0], c[1], fmt(c[2]), fmt(c[3]), c[4]] for c in MV_CABLES]),
              table("Table 2: soil resistivity factor", ["rho °C·cm/W", "factor"], [[a, fmt(b)] for a, b in RHO])]
    if diff != "easy":
        tables.append(table("Table 3: depth factor", ["depth to top of bank m", "factor"],
                            [[fmt(a), fmt(b)] for a, b in DEPTH]))
        tables.append(table("Table 4: grouping factor", ["loaded circuits in bank", "factor"],
                            [[a, fmt(b)] for a, b in BANK]))
    memo = (f"New {fmt(v / 1000)} kV three-phase feeder in a concrete-encased duct bank to a substation serving "
            f"{load_text}. Site: {site}. {route}")
    return {"question": packet(f"{fmt(v / 1000)} kV duct bank feeder", memo, tables, deliverables), "parts": parts,
            "work": work}


# --- PV interconnection screening

PV_SOURCE = (
    "FERC SGIP fast track screens: aggregate generation on the line section no more than 15% of line section annual "
    "peak load, aggregate generation on the circuit no more than 10% of the maximum fault current at the primary "
    "point nearest the change of ownership (https://www.osti.gov/servlets/purl/1647728, NRECA PV impact guide "
    "https://www.cooperative.com/programs-services/bts/Documents/SUNDA/NRECA%20-%20SUNDA%20Impact%20Guide-v3%20final.pdf); "
    "inverter fault contribution 1.2 x rated current; voltage rise dV/V = (P R + Q X) / V^2: "
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC9098646, "
    "https://turn2engineering.com/electrical-engineering/power-systems-engineering/voltage-regulation"
)
PF_SETTINGS = [1.0, 0.97, 0.94, 0.9]
# overhead line conductors: R and X ohm per mile per phase. packet table
LINES = [("1/0 ACSR", 0.89, 0.69), ("4/0 ACSR", 0.59, 0.66), ("336 ACSR", 0.31, 0.63), ("477 AAC", 0.21, 0.61)]


def inverter_fault_a(kva, v, k=1.2):
    return k * kva * 1000 / (SQRT3 * v)


def voltage_rise_pct(p_kw, q_kvar, r, x, v):
    """Three-phase P and Q exported (Q positive when the plant supplies vars), R and X per phase, V line-to-line."""
    return (p_kw * 1000 * r + q_kvar * 1000 * x) / v**2 * 100


def absorbing_q(p_kw, pf):
    return -p_kw * math.tan(math.acos(pf))


@task("pv_interconnect_packet", "electrical", PV_SOURCE, DIFFICULTIES)
def pv_interconnect_packet(rng, diff):
    # draw the screen outcome first and redraw until it holds, so pass and fail come out near even
    want = (rng.random() < 0.5, rng.randrange(len(PF_SETTINGS)))
    while True:
        out = _pv(rng, diff, want)
        if out:
            return out


def _pv(rng, diff, want):
    v = rng.choice([12470, 13200] if diff == "expert" else [12470, 13200, 24940])
    p = pick(rng, 500, 5000, 50)
    # in the expert item the inverter must have the kVA for the target setting
    lo = 1 / PF_SETTINGS[want[1]] + 0.01 if diff == "expert" else 1.0
    kva = round(p * pick(rng, math.ceil(lo * 100) / 100, 1.2, 0.01) / 10) * 10
    if kva < p:
        return None
    peak_mw = pick(rng, 4, 30, 0.1)

    # other generation: (name, kW, kVA, kind, where, status)
    ders = []
    for k in range(rng.randint(2, 5) if diff != "easy" else rng.randint(1, 3)):
        kw = pick(rng, 50, 3000, 50)
        ders.append([f"G{k + 1}", kw, round(kw * 1.05 / 10) * 10, "inverter",
                     rng.choice(["section B", "section B", "section A"]),
                     rng.choice(["in service", "in service", "queued ahead"])])
    if diff == "expert":
        kw = pick(rng, 300, 1500, 50)
        ders.append([f"G{len(ders) + 1}", kw, round(kw / 0.85 / 10) * 10, "synchronous, X''d 0.18",
                     rng.choice(["section A", "section B"]), "in service"])
    distract = [("section B", "withdrawn"), ("feeder F3", "in service"), ("section A", "withdrawn")]
    for where, status in rng.sample(distract, 1 if diff in ("easy", "medium") else 2):
        kw = pick(rng, 100, 2000, 50)
        ders.append([f"G{len(ders) + 1}", kw, round(kw * 1.05 / 10) * 10, "inverter", where, status])
    rng.shuffle(ders)
    for k, d in enumerate(ders):
        d[0] = f"G{k + 1}"
    live = [d for d in ders if d[5] != "withdrawn" and d[4] != "feeder F3"]
    on_b = sum(d[1] for d in live if d[4] == "section B") + p
    ratio = on_b / (peak_mw * 1000) * 100
    if not clear_of(ratio, [15], 0.03) or not 3 < ratio < 40:
        return None

    def contribution(d):
        if d[3].startswith("synchronous"):
            return d[2] * 1000 / (SQRT3 * v) / 0.18
        return inverter_fault_a(d[2], v)

    # Thevenin at the PCC, per phase
    if diff == "expert":
        s_sc = pick(rng, 150, 600, 10)
        xr = pick(rng, 4, 12, 0.5)
        zs = v**2 / (s_sc * 1e6)
        rs, xs = zs / math.sqrt(1 + xr * xr), zs * xr / math.sqrt(1 + xr * xr)
        segs, r, x = [], rs, xs
        for name, rm, xm in rng.sample(LINES, 2):
            if rng.random() < 0.5:
                mi = pick(rng, 0.3, 3, 0.1)
                segs.append(f"{fmt(mi)} miles of {name}")
            else:
                km = pick(rng, 0.5, 5, 0.1)
                mi = km / MILE_KM
                segs.append(f"{fmt(km)} km of {name}")
            r += rm * mi
            x += xm * mi
        isc = v / (SQRT3 * math.hypot(r, x))
    else:
        r = pick(rng, 0.8, 6, 0.05)
        x = round(r * pick(rng, 0.9, 2.5, 0.1), 2)
        isc = round(v / (SQRT3 * math.hypot(r, x)), -1)
    fault_on = sum(contribution(d) for d in live) + inverter_fault_a(kva, v)
    f_ratio = fault_on / isc * 100
    if not clear_of(f_ratio, [10], 0.03) or not 2 < f_ratio < 30:
        return None
    rise1 = voltage_rise_pct(p, 0, r, x, v)
    pf_hard = pick(rng, 0.9, 0.98, 0.01)
    rise_pf = voltage_rise_pct(p, absorbing_q(p, pf_hard), r, x, v)
    work = {"ratio": ratio, "f_ratio": f_ratio, "isc": isc, "r": r, "x": x, "rise1": rise1}
    if not 0.3 < rise1 < 6 or rise_pf <= 0.1:
        return None
    s1 = "PASS" if ratio <= 15 else "FAIL"
    s2 = "PASS" if f_ratio <= 10 else "FAIL"
    # keep the screen outcomes near even, or a model could learn to always say pass
    if diff in ("easy", "hard") and (s1 == "PASS") != want[0]:
        return None
    if diff == "expert" and (s2 == "PASS") != want[0]:
        return None

    if diff == "expert":
        scr = SQRT3 * v * isc / 1e6 / (kva / 1000)
        rises = [voltage_rise_pct(p, absorbing_q(p, f), r, x, v) for f in PF_SETTINGS]
        # the limit is drawn last, between the rise at the target setting and the one before it
        ok = [j for j, f in enumerate(PF_SETTINGS) if p / f <= kva and all(clear_of(p / g, [kva], 0.005)
                                                                             for g in PF_SETTINGS[:j + 1])]
        # the target setting is drawn up front so the picks spread evenly
        ok = [j for j in ok if j == want[1]]

        def limits_for(j):
            hi = rises[j - 1] / 1.03 if j else 4.0
            return [q / 10 for q in range(10, 41) if rises[j] * 1.03 <= q / 10 <= hi
                    and all(clear_of(rr, [q / 10], 0.03) for rr in rises[:j + 1])]

        ok = [j for j in ok if limits_for(j)]
        if not ok:
            return None
        j = rng.choice(ok)
        limit = rng.choice(limits_for(j))
        setting = PF_SETTINGS[j]
        work.update({"rises": rises, "setting": setting, "limit": limit})

    rows = [["screen 1", "SGIP 2.2.1.2: generation on line section B, proposal included, at most 15% of the section "
                         "annual peak load; nameplate kW AC; count in-service and queued-ahead units, not withdrawn"]]
    if diff != "easy":
        rows.append(["peak", "section B annual peak = its highest reading in Table 2"])
        rows.append(["screen 2", "SGIP 2.2.1.3: fault current of all generation on feeder F2 (both sections), proposal "
                                 "included, same units as screen 1 (in service and queued ahead, not withdrawn), at most 10% "
                                 "of the maximum fault current at the PCC; inverters 1.2 x rated "
                                 "current (from kVA) at feeder voltage"
                     + ("; synchronous units rated current / X''d" if diff == "expert" else "")])
        rows.append(["voltage rise", "dV% = 100 (P R + Q X) / V^2: P, Q three-phase from the proposal at rated kW, Q "
                                     "negative when absorbing; R, X per phase at the PCC; V line-to-line"])
    if diff == "expert":
        rows.append(["PCC impedance", "source R, X from the bus fault MVA and X/R (|Z| = V^2 / S) plus the line "
                                      "(Table 3); maximum PCC fault current = V / (1.732 |Z|)"])
        rows.append(["SCR", "PCC fault MVA / proposal kVA rating"])
        rows.append(["pf setting", f"rise at most {fmt(limit)}%: the setting from {_list(PF_SETTINGS)} (absorbing) "
                                   "nearest unity that meets it with kW / pf no more than the plant kVA"])
    tables = [basis(rows)]
    if diff != "easy":
        seasons = ["winter", "spring", "summer", "fall"]
        b = [round(peak_mw * f, 1) for f in (pick(rng, 0.6, 0.95, 0.01), pick(rng, 0.5, 0.8, 0.01), 1,
                                              pick(rng, 0.55, 0.9, 0.01))]
        rng.shuffle(b)
        if max(b) != peak_mw or b.count(peak_mw) > 1:
            return None
        a = [round(peak_mw * pick(rng, 0.5, 1.4, 0.01), 1) for _ in seasons]
        tables.append(table("Table 2: line section peak loads last year, MW", ["season", "section A", "section B"],
                            [[s, fmt(x1), fmt(x2)] for s, x1, x2 in zip(seasons, a, b)]))
    tables.insert(1, table("Table 1: other generation", ["unit", "kW AC", "kVA", "type", "location", "status"],
                           [[d[0], fmt(d[1]), fmt(d[2]), d[3], d[4] if d[4] == "feeder F3" else "F2 " + d[4], d[5]]
                            for d in ders]))
    if diff == "expert":
        tables.append(table("Table 3: line conductors, per phase", ["conductor", "R ohm/mile", "X ohm/mile"],
                            [[n, fmt(a), fmt(b)] for n, a, b in LINES]))

    memo = (f"Interconnection request: a {fmt(p)} kW AC / {fmt(kva)} kVA inverter-based PV plant on line section B of "
            f"feeder F2, {fmt(v / 1000)} kV, PCC on the primary (customer owns the step-up transformer).")
    if diff == "easy":
        memo += f" Line section B annual peak load {fmt(peak_mw)} MW."
    elif diff == "expert":
        memo += (f" Substation bus: {fmt(s_sc)} MVA three-phase fault, X/R {fmt(xr)}. Line from the substation to the "
                 f"PCC: {segs[0]} then {segs[1]}.")
    else:
        memo += (f" At the PCC: R = {fmt(r)} ohm, X = {fmt(x)} ohm per phase, maximum three-phase fault current "
                 f"{fmt(isc)} A.")
    if diff == "hard":
        memo += f" The plant runs at a fixed {fmt(pf_hard)} power factor absorbing."

    deliverables = ["aggregate generation on line section B as a percentage of its annual peak load, in %"]
    parts = [num_part("penetration", ratio, "%")]
    if diff in ("easy", "hard"):
        deliverables.append("the screen 1 result (PASS or FAIL)")
        parts.append(pick_part("screen 1", s1))
    if diff != "easy":
        deliverables.append("the generation fault current as a percentage of the maximum PCC fault current, in %")
        parts.append(num_part("fault share", f_ratio, "%"))
    if diff == "medium":
        deliverables.append("the voltage rise at the PCC at unity power factor, in %")
        parts.append(num_part("voltage rise", rise1, "%"))
    if diff == "hard":
        deliverables.append("the voltage rise at the PCC at the stated power factor, in %")
        parts.append(num_part("voltage rise", rise_pf, "%"))
    if diff == "expert":
        deliverables += ["the screen 2 result (PASS or FAIL)", "the short-circuit ratio (SCR) at the PCC",
                         "the voltage rise at the PCC at unity power factor, in %",
                         "the power factor setting to specify"]
        parts += [pick_part("screen 2", s2), num_part("SCR", scr, ""), num_part("voltage rise", rise1, "%"),
                  num_part("pf setting", setting, "", 0.001)]
    return {"question": packet("PV interconnection screen, feeder F2", memo, tables, deliverables), "parts": parts,
            "work": work}


# --- service transformer, demand load and protection

TRANSFORMER_SOURCE = (
    "NEC 220 style demand (220.44 receptacles first 10 kVA at 100% and the rest at 50%, 220.56 kitchen equipment by "
    "number of units, not below the two largest, 220.60 noncoincident heating and cooling, 430.24 largest motor at "
    "125%), NEC 450.3(B) percentages (125% primary only with Note 1 next size up, 250% primary with 125% secondary), "
    "240.6(A) standard ratings: https://www.jcrproductions.com/blogs/news/transformer-overcurrent-protection-450-3-b, "
    "https://www.ecmag.com/magazine/articles/article-detail/codes-standards-branch-circuit-feeder-and-service-calculations-part-xv"
)
STD_A = [15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 110, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450,
         500, 600, 700, 800, 1000, 1200, 1600, 2000, 2500, 3000, 4000]
XFMR_KVA = [30, 45, 75, 112.5, 150, 225, 300, 500, 750]
KITCHEN = [(1, 1.0), (2, 1.0), (3, 0.9), (4, 0.8), (5, 0.7), (6, 0.65)]
# copper 75 °C, per set: (size, ampacity A, R ohm/1000 ft), X taken as 0.04 ohm/1000 ft for every size. packet table
SEC_CONDUCTORS = [
    ("2/0", 172, 0.097), ("3/0", 198, 0.077), ("4/0", 228, 0.062), ("250", 252, 0.053), ("300", 282, 0.044),
    ("350", 308, 0.038), ("400", 332, 0.033), ("500", 378, 0.027), ("600", 418, 0.023), ("750", 470, 0.019),
]
SEC_X = 0.04
LIGHTING = ["Office lighting", "Corridor lighting", "High-bay lighting", "Sales floor lighting"]
RECEPTACLES = ["Office receptacles", "Workroom receptacles", "Break room receptacles"]
KITCHEN_UNITS = ["Fryer", "Convection oven", "Range", "Dishwasher booster", "Steam kettle", "Griddle", "Warmer"]
MOTORS = ["Exhaust fan EF-1", "Booster pump P-1", "Air compressor AC-1", "Elevator machine", "Conveyor drive"]
OTHER = ["Server room UPS", "Sign lighting", "Water heater WH-1", "Door heaters"]


def next_up(x, sizes=STD_A):
    return next(s for s in sizes if s >= x - 1e-9)


def next_down(x, sizes=STD_A):
    return max(s for s in sizes if s <= x + 1e-9)


def receptacle_demand(kva):
    return min(kva, 10) + 0.5 * max(kva - 10, 0)


def kitchen_demand(units):
    n = min(len(units), 6)
    f = dict(KITCHEN)[n]
    top2 = sum(sorted(units)[-2:])
    return max(sum(units) * f, top2)


@task("transformer_packet", "electrical", TRANSFORMER_SOURCE, DIFFICULTIES)
def transformer_packet(rng, diff):
    # expert: decide up front whether the voltage drop check pushes the size up, so both cases are common
    tries = 0
    while True:
        if tries % 3000 == 0:
            push = rng.random() < 0.5
            # hard and expert: the transformer size is drawn first too, the demand mix otherwise crowds one size
            size = rng.choice([75, 112.5, 150, 225, 300, 500]) if diff in ("hard", "expert") else None
        tries += 1
        out = _transformer(rng, diff, push, size)
        if out:
            return out


def _kva_text(rng, kva, mixed):
    if mixed and rng.random() < 0.4:
        va = round(kva * 1000, -1)
        return f"{fmt(va)} VA", va / 1000
    return f"{fmt(kva)} kVA", kva


def _transformer(rng, diff, push, size):
    vp = rng.choice([480, 600]) if diff != "easy" else 480
    mixed = diff == "expert"
    # building size, so the transformer pick spreads over the table
    scale = pick(rng, 0.2, 2.6, 0.1) if size else pick(rng, 0.3, 2.2, 0.1)

    def rating(lo, hi):
        return max(0.5, round(pick(rng, lo, hi, 0.5) * scale * 2) / 2)

    rows, demand = [], 0.0
    light = []
    for name in rng.sample(LIGHTING, 1 if diff in ("easy", "expert") else 2):
        text, x = _kva_text(rng, rating(5, 40), mixed)
        light.append(x)
        rows.append([name, text, "lighting"])
    demand += 1.25 * sum(light)
    rec = []
    for name in rng.sample(RECEPTACLES, 2 if diff == "medium" else 1):
        text, x = _kva_text(rng, rating(4, 30), mixed)
        rec.append(x)
        rows.append([name, text, "receptacles"])
    demand += receptacle_demand(sum(rec))
    if diff != "expert":
        name = rng.choice(OTHER)
        text, x = _kva_text(rng, rating(2, 25), mixed)
        rows.append([name, text, "other fixed"])
        demand += x

    if diff != "easy":
        motors = []
        for name in rng.sample(MOTORS, rng.randint(1, 2) if diff == "expert" else rng.randint(1, 3)):
            if mixed and rng.random() < 0.7:
                hp = rng.choice([5, 7.5, 10, 15, 20, 25, 30, 40])
                eff, mpf = pick(rng, 0.86, 0.93, 0.01), pick(rng, 0.8, 0.88, 0.01)
                x = hp * HP_KW / (eff * mpf)
                text = f"{fmt(hp)} hp, eff {fmt(eff)}, pf {fmt(mpf)}"
            else:
                x = rating(3, 25)
                text = f"{fmt(x)} kVA input"
            motors.append(x)
            rows.append([name, text, "motor"])
        demand += sum(motors) + 0.25 * max(motors)
    if diff in ("hard", "expert"):
        n_units = rng.randint(2, 3) if diff == "expert" else rng.randint(2, 6)
        units = [rating(3, 15) for _ in range(n_units)]
        for name, x in zip(rng.sample(KITCHEN_UNITS, n_units), units):
            rows.append([name, f"{fmt(x)} kVA", "kitchen"])
        demand += kitchen_demand(units)
        heat, cool = rating(5, 40), rating(5, 40)
        if not clear_of(heat, [cool], 0.05):
            return None
        rows.append(["Duct heaters", f"{fmt(heat)} kVA", "heating"])
        rows.append(["RTU-1 cooling", f"{fmt(cool)} kVA", "cooling"])
        demand += max(heat, cool)
    rows = [r + ["T2"] for r in rows]
    na = [("Parking lot lighting", "lighting", "house panel"),
          ("Future tenant", "other fixed", "spare, unconnected"),
          ("Old walk-in cooler", "motor", "removed")]
    for name, kind, status in rng.sample(na, {"easy": 0, "medium": 1, "hard": 2, "expert": 2}[diff]):
        rows.append([name, f"{fmt(rating(3, 25))} kVA", kind, status])
    rng.shuffle(rows)

    spare = {"easy": 0, "medium": 0, "hard": rng.choice([0, 0.15, 0.2]), "expert": rng.choice([0.15, 0.2, 0.25])}[diff]
    need = demand * (1 + spare)
    if need > XFMR_KVA[-1] or not clear_of(need, XFMR_KVA, 0.02):
        return None
    kva = next_up(need, XFMR_KVA)
    if size and kva != size:
        return None
    fp = kva * 1000 / (SQRT3 * vp)
    fs = kva * 1000 / (SQRT3 * 208)
    work = {"demand": demand, "need": need, "fp": fp, "fs": fs}

    basis_rows = [
        ["demand", "Table 2 factors on the loads fed from T2, in kVA, added arithmetically"],
        ["transformer", f"smallest standard kVA ({_list(XFMR_KVA)}) at least the demand"
                        + (f" plus {fmt(spare * 100)}% spare" if spare else "")],
    ]
    deliverables = ["the demand load, in kVA", "the transformer rating, in kVA"]
    parts = [num_part("demand", demand, "kVA"), num_part("transformer", float(kva), "kVA", 0.001)]
    std = f"standard ratings (A): {_list([s for s in STD_A if 60 <= s <= 3000])}"
    if diff == "medium":
        x = 1.25 * fp
        if not clear_of(x, STD_A, 0.02):
            return None
        basis_rows.append(["protection", "NEC 450.3(B) primary only (Table 3), percent of the transformer rated primary current "
                                         "(from its kVA); where 125% is not a standard rating, "
                                         "the next higher one; " + std])
        deliverables.append("the maximum primary overcurrent device rating, in A")
        parts.append(num_part("primary device", float(next_up(x)), "A", 0.001))
    if diff in ("hard", "expert"):
        xp, xs = 2.5 * fp, 1.25 * fs
        if not clear_of(xp, STD_A, 0.02) or not clear_of(xs, STD_A, 0.02):
            return None
        prim, sec = next_down(xp), next_up(xs)
        basis_rows.append(["protection", "NEC 450.3(B), percent of the transformer rated current (from its kVA) on each "
                                         "side: primary at most 250% (largest "
                                         "standard rating not above it); secondary 125%, next higher standard rating "
                                         "allowed; " + std])
        deliverables += ["the maximum primary overcurrent device rating, in A",
                         "the maximum secondary overcurrent device rating, in A"]
        parts += [num_part("primary device", float(prim), "A", 0.001),
                  num_part("secondary device", float(sec), "A", 0.001)]
        work.update({"prim": prim, "sec": sec})
    if diff == "expert":
        amps = [c[1] for c in SEC_CONDUCTORS]
        sets = [n for n in range(1, 9) if 160 <= sec / n <= amps[-1] and clear_of(sec / n, amps, 0.02)]
        if not sets:
            return None
        n = rng.choice(sets)
        first = next(j for j, c in enumerate(SEC_CONDUCTORS) if c[1] >= sec / n)
        length = pick(rng, 30, 350, 5)
        dpf = pick(rng, 0.85, 0.95, 0.01)
        limit = rng.choice([1.0, 1.5, 2.0])
        i_d = demand * 1000 / (SQRT3 * 208)
        vds = [vd_pct(i_d, c[2] / n, SEC_X / n, dpf, length / 1000, 208) for c in SEC_CONDUCTORS]
        if not clear_of(limit, vds[first:], 0.03):
            return None
        final = next((j for j in range(first, len(SEC_CONDUCTORS)) if vds[j] <= limit), None)
        if final is None or (final > first) != push:
            return None
        basis_rows += [
            ["secondary conductors", f"{n} parallel set{'s' if n > 1 else ''}; Table 4 ampacity x sets at least the "
                                     "secondary device rating"],
            ["voltage drop", f"VD% = 1.732 I L (R cos phi + X sin phi) / (sets x 208) x 100 at the demand current "
                             f"(no spare), pf {fmt(dpf)}, X {fmt(SEC_X)} ohm/1000 ft; at most {fmt(limit)}%, else "
                             "upsize until it passes"],
        ]
        deliverables += ["the voltage drop on the smallest size meeting ampacity, in %",
                         "the conductor size to install (size as in Table 4)"]
        parts += [num_part("voltage drop", vds[first], "%"), pick_part("installed size", SEC_CONDUCTORS[final][0])]
        work.update({"vds": vds, "first": first, "final": final, "length": length, "sets": n})

    demand_rows = [["lighting", "125% (continuous)"], ["receptacles", "all together: first 10 kVA at 100%, rest at 50%"],
                   ["other fixed", "100%"]]
    if diff != "easy":
        demand_rows.append(["motor", "100% of each plus 25% of the largest"
                            + (" (input kVA = hp x 0.7457 / (eff x pf))" if diff == "expert" else "")])
    if diff in ("hard", "expert"):
        demand_rows += [["kitchen", "sum x factor by unit count (1-2: 1, 3: 0.9, 4: 0.8, 5: 0.7, 6+: 0.65), at "
                                    "least the two largest added"],
                        ["heating / cooling", "noncoincident: only the larger of total heating and total cooling"]]
    tables = [basis(basis_rows),
              table("Table 1: connected loads", ["load", "rating", "type", "fed from"], rows),
              table("Table 2: demand factors (NEC 220 style, packet table)", ["type", "demand"], demand_rows)]
    if diff == "medium":
        tables.append(table("Table 3: transformer protection, 1000 V or less (NEC 450.3(B) style)",
                            ["scheme", "primary, 9 A or more", "primary, under 9 A", "secondary"],
                            [["primary only", "125%", "167%", "not required"],
                             ["primary and secondary", "250%", "250%", "125%"]]))
    if diff == "expert":
        tables.append(table("Table 4: copper 75 °C per set (packet table)",
                            ["size AWG/kcmil", "ampacity A", "R ohm/1000 ft"],
                            [[c[0], c[1], fmt(c[2])] for c in SEC_CONDUCTORS]))
    memo = f"New dry-type transformer T2, {vp} V delta to 208Y/120 V, three phase, feeding panel LP-1"
    memo += f" through {fmt(work['length'])} ft (one way) of secondary conductors." if diff == "expert" else "."
    return {"question": packet("service transformer T2", memo, tables, deliverables), "parts": parts, "work": work}
