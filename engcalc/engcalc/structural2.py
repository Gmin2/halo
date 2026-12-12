"""More structural packets: a steel roof deck bay, a bolted shear tab, roof components and cladding wind.

Same shape as loads.py and members.py: a memo, Table 0 with every rule the answer needs, data tables with some rows
that do not apply, and numbered deliverables. Picks come from our own illustrative tables and stay clear of their
edges, so a 1% slip in the working cannot flip a pick.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .loads import KD, KE_FT, KE_M, KZ, KZ_FT, KZ_M, LB_KN, PSF_KPA, kz_at, velocity_pressure
from .packets import basis, clear_of, interp_rows, num_part, packet, pick_part, table

FRAC = {0.1875: "3/16", 0.25: "1/4", 0.3125: "5/16", 0.375: "3/8", 0.5: "1/2", 0.75: "3/4", 0.8125: "13/16",
        0.875: "7/8", 0.9375: "15/16", 1.0: "1", 1.125: "1-1/8", 1.25: "1-1/4", 1.5: "1-1/2", 1.75: "1-3/4",
        2.0: "2"}


def _retry(gen, rng, diff):
    while True:
        out = gen(rng, diff)
        if out:
            return out


# --- steel roof deck: gravity gauge, deflection, diaphragm shear and fastening

DECK_SOURCE = (
    "ASCE 7-22 2.4.1 ASD D + (Lr or S), 0.6W, 0.7E; IBC Table 1604.3 roof L/240 under Lr or S; triple-span deck "
    "M = 0.1 w L^2, deflection 0.0069 w L^4 1728/(E I) (Verco Roof Deck Design Guide, worked example App. B.3: "
    "https://www.vercodeck.com/files/datasheets/RoofDeckTechNotes-VercoMarch_25.pdf); flexible diaphragm v = wL/(2b) "
    "(https://pdhonline.com/courses/s184/s184content.pdf); SDI style allowable = nominal / Omega "
    "(https://www.structuremag.org/article/steel-deck-diaphragm-design-101)"
)
# illustrative 1-1/2 in B deck, Fy 50 ksi: label, t (in), I (in^4/ft), S (in^3/ft)
DECKS = [("B22", 0.0295, 0.155, 0.186), ("B20", 0.0358, 0.201, 0.234), ("B18", 0.0474, 0.277, 0.318),
         ("B16", 0.0598, 0.348, 0.400)]
DECK_SPANS = [5, 6, 7, 8, 9]
# diaphragm options, lightest first: label, fastening, allowable ASD wind shear (plf) for B22 at 6 ft spans
DIAPH = [("F1", "36/4, 3", 280), ("F2", "36/4, 5", 340), ("F3", "36/5, 5", 405), ("F4", "36/5, 8", 480),
         ("F5", "36/7, 8", 565), ("F6", "36/7, 12", 660)]
GAUGE_FACTOR = {"B22": 1.0, "B20": 1.22, "B18": 1.6, "B16": 1.95}
OMEGA_DIAPH = {"wind": 2.35, "seismic": 3.0}


def deck_allowable(s, span, fy=50.0, omega=1.67):
    """ASD total uniform load (psf) a triple-span deck carries in bending, M = 0.1 w L^2; s in in^3/ft, span in ft."""
    return fy * 1000 * s / omega / 12 / (0.1 * span**2)


def deck_deflection_load(i, span, limit=240, e=29.5e6):
    """Uniform load (psf) that deflects a triple-span deck span/limit: 0.0069 w L^4 1728 / (E I), E in psi."""
    return span * 12 / limit * e * i / (0.0069 * span**4 * 1728)


DECK_TABLE = {d[0]: {L: (round(deck_allowable(d[3], L)), round(deck_deflection_load(d[2], L))) for L in DECK_SPANS}
              for d in DECKS}


def diaphragm_allowable(base, gauge, span):
    """Allowable ASD wind shear (plf) of one option, rounded to 5 plf as a supplier table would print it."""
    return 5 * round(base * GAUGE_FACTOR[gauge] * (6 / span) ** 0.25 / 5)


def diaphragm_shear(w, length, depth):
    """Unit shear at the end walls of a simple-span flexible diaphragm, v = wL/(2b)."""
    return w * length / (2 * depth)


def gravity_gauge(w, live, col, deflection=True):
    for name, *_ in DECKS:
        strength, defl = DECK_TABLE[name][col]
        if strength >= w and (not deflection or defl >= live):
            return name
    return None


@task("roof_deck_packet", "structural", DECK_SOURCE, DIFFICULTIES)
def roof_deck_packet(rng, diff):
    return _retry(_roof_deck, rng, diff)


def _roof_deck(rng, diff):
    expert = diff == "expert"
    if diff in ("hard", "expert"):
        span = pick(rng, 5, 9, 0.5)
    else:
        span = float(rng.choice(DECK_SPANS[1:] if diff == "easy" else DECK_SPANS))
    col = next(L for L in DECK_SPANS if L >= span)
    lr = 20.0
    snow = pick(rng, 10, 75, 1)
    dead_rows = None
    if expert:
        dead_rows, dead = [], 0.0
        items = [("Deck (any gauge)", 3.0, "deck"), ("Insulation, membrane", pick(rng, 2.5, 6, 0.5), "deck"),
                 ("Collateral", pick(rng, 3, 8, 1), "deck")]
        for name, psf, where in items:
            if name.startswith("Insulation") and rng.random() < 0.6:
                kpa = round(psf * PSF_KPA, 3)
                psf = kpa / PSF_KPA
                dead_rows.append([name, f"{fmt(kpa)} kPa", where])
            else:
                dead_rows.append([name, f"{fmt(psf)} psf", where])
            dead += psf
        dead_rows.append(["Ceiling", f"{fmt(pick(rng, 2, 4, 0.5))} psf", "mezzanine floor below"])
        dead_rows.append(["Rooftop unit RTU-2", f"{fmt(pick(rng, 30, 60, 5))} psf", "dunnage to the girders"])
        rng.shuffle(dead_rows)
        snow_kpa = round(snow * PSF_KPA, 2)
        snow = snow_kpa / PSF_KPA
    else:
        dead = pick(rng, 10, 30, 1)
    live = max(lr, snow)
    w = dead + live
    strengths = [DECK_TABLE[d[0]][col][0] for d in DECKS]
    defls = [DECK_TABLE[d[0]][col][1] for d in DECKS]
    deflection = diff != "easy"
    if not clear_of(w, strengths, 0.02) or (deflection and not clear_of(live, defls, 0.02)):
        return None
    if expert and not clear_of(snow, [lr], 0.02):
        return None
    gauge = gravity_gauge(w, live, col, deflection)
    if gauge is None:
        return None
    # the light deck is the usual answer; thin it out so the pick is not a coin with one face
    if gauge == "B22" and rng.random() < 0.75:
        return None
    if deflection and gauge != gravity_gauge(w, live, col, False):
        pushed = True
    else:
        pushed = False

    rows = [["gravity load", "ASCE 7-22 2.4.1 ASD: w = D + (Lr or S), the larger of Lr and S; no other load"
             + ("; D = the Table 3 loads carried by the deck" if expert else "")],
            ["deck strength", "the gauge's Table 1 allowable total load at the span must be at least w"
             + ("; between span columns use the next longer span" if diff in ("hard", "expert") else "")]]
    if deflection:
        rows.append(["deflection", "IBC Table 1604.3: L/240 under the larger of Lr and S alone; its Table 1 L/240 "
                                   "row must be at least that load"])
        rows.append(["gauge", "lightest gauge (Table 1 lists lightest first) passing both checks"])
    else:
        rows.append(["gauge", "lightest gauge (Table 1 lists lightest first) passing the strength check; deflection "
                              "is checked separately, not in this item"])
    tables = []
    span_txt = f"{fmt(span)} ft" if span == int(span) else f"{int(span)} ft {int(round((span - int(span)) * 12))} in"
    memo = f"Roof bay: 1-1/2 in B deck, continuous over 3 or more spans, joists at {span_txt} centres. "
    if expert:
        memo += (f"Dead loads in Table 3. Roof live load Lr = {fmt(lr)} psf (unreduced); flat roof snow load "
                 f"{fmt(snow_kpa)} kPa.")
    else:
        memo += (f"Roof dead load D = {fmt(dead)} psf including the deck. Roof live load Lr = {fmt(lr)} psf "
                 f"(unreduced); flat roof snow load S = {fmt(snow)} psf.")
    deliverables = ["the ASD gravity load w on the deck, in psf", "the deck gauge to use (give its label)"]
    parts = [num_part("gravity load", w, "psf"), pick_part("deck", gauge)]
    work = {"w": w, "live": live, "col": col, "gauge": gauge, "pushed": pushed}

    if diff != "easy":
        length = pick(rng, 80, 320, 5)
        depth = pick(rng, 50, 200, 5)
        if not 1.0 <= length / depth <= 4.0:
            return None
        kind = "wind"
        if diff == "medium":
            w_lat = pick(rng, 100, 800, 5)
            lat_txt = f"ASD lateral line load w = {fmt(w_lat)} plf (wind, already 0.6W)"
        elif diff == "hard":
            wu = pick(rng, 200, 1400, 10)
            w_lat = 0.6 * wu
            lat_txt = f"strength-level wind line load on the roof edge {fmt(wu)} plf"
        else:
            kind = rng.choice(["wind", "seismic"])
            if kind == "wind":
                p = pick(rng, 20, 60, 1)
                wall_h = pick(rng, 14, 32, 1)
                parapet = pick(rng, 0, 4, 0.5)
                w_lat = 0.6 * p * (wall_h / 2 + parapet)
                lat_txt = (f"strength-level wind, windward + leeward wall pressure {fmt(p)} psf, walls {fmt(wall_h)} ft "
                           "slab to roof" + (f" plus a {fmt(parapet)} ft parapet" if parapet else ", no parapet") +
                           "; the roof takes the walls from mid-height up" + (", parapet included" if parapet else ""))
            else:
                force_kn = pick(rng, 100, 2500, 5)
                w_lat = 0.7 * force_kn / LB_KN / length
                lat_txt = (f"strength-level seismic diaphragm force on the roof Fpx = {fmt(force_kn)} kN, spread "
                           "uniformly along the length L")
        v = diaphragm_shear(w_lat, length, depth)
        if not 100 <= v <= 1500:
            return None
        memo += f" Roof diaphragm L = {fmt(length)} ft between end walls, depth b = {fmt(depth)} ft; {lat_txt}."
        rows.append(["diaphragm", "flexible, simple span between end walls: v = w L / (2 b), w = ASD line load along L"
                     + ("; ASCE 7-22 2.4.1 ASD level: wind 0.6W, seismic 0.7E" if diff in ("hard", "expert") else "")])
        deliverables.append("the diaphragm unit shear v at the end walls, in plf")
        parts.append(num_part("diaphragm shear", v, "plf"))
        work.update({"w_lat": w_lat, "v": v})

    if diff in ("hard", "expert"):
        caps = {g[0]: [diaphragm_allowable(b, g[0], span) for _, _, b in DIAPH] for g in DECKS}
        if expert:
            om = OMEGA_DIAPH[kind]
            nominal = {g: [10 * round(c * 2.35 / 10) for c in cs] for g, cs in caps.items()}
            caps = {g: [c / om for c in cs] for g, cs in nominal.items()}
            shown = nominal
            title = f"Table 2: diaphragm nominal shear Sn (plf), joists at {span_txt}"
        else:
            shown = caps
            title = f"Table 2: diaphragm allowable ASD wind shear (plf), joists at {span_txt}"
        names = [d[0] for d in DECKS]
        start = names.index(gauge)
        final = None
        for g in names[start:]:
            if not clear_of(v, caps[g], 0.02):
                return None
            if max(caps[g]) >= v:
                final = g
                break
        if final is None or (not expert and final != gauge):
            return None
        if expert and final == gauge and rng.random() < 0.3:
            return None
        option = next(o[0] for o, c in zip(DIAPH, caps[final]) if c >= v)
        if option == "F1" and rng.random() < 0.4:
            return None
        tables.append(table(title, ["option", "welds per sheet, sidelap screws per span"] + names,
                            [[o[0], o[1]] + [fmt(shown[g][i]) for g in names] for i, o in enumerate(DIAPH)]))
        if expert:
            rows.append(["fastening", "allowable = Sn / Omega (2.35 wind, 3.00 seismic). First option in Table 2 "
                                      "reaching v on the gravity gauge; if none, step up a gauge until one does"])
            deliverables[1] = "the deck gauge for gravity alone (give its label)"
            parts[1] = pick_part("gravity deck", gauge)
            deliverables.append("the final deck gauge after the diaphragm check (give its label)")
            parts.append(pick_part("deck", final))
        else:
            rows.append(["fastening", "first option in Table 2 (fewest fasteners) whose value for the chosen gauge is "
                                      "at least v"])
        deliverables.append("the diaphragm fastening option (give its label)")
        parts.append(pick_part("fastening", option))
        work.update({"final": final, "option": option})

    hdr = ["row"] + [f"{L} ft" for L in DECK_SPANS]
    deck_rows = []
    for name, *_ in DECKS:
        deck_rows.append([name] + [DECK_TABLE[name][L][0] for L in DECK_SPANS])
        deck_rows.append([name + " L/240"] + [DECK_TABLE[name][L][1] for L in DECK_SPANS])
    tables.insert(0, table("Table 1: 1-1/2 in B deck, triple span, ASD uniform load (psf) by span: allowable total "
                           "load, and on the L/240 rows the load giving L/240", hdr, deck_rows))
    tables.insert(0, basis(rows))
    if expert:
        tables.append(table("Table 3: dead loads", ["item", "load", "carried by"], dead_rows))
    return {"question": packet("steel roof deck", memo, tables, deliverables), "parts": parts, "work": work}


# --- bolted single-plate shear tab, AISC 360-22 chapter J

BOLT_SOURCE = (
    "AISC 360-22 J3.7 Rn = Fnv Ab (Table J3.2), J3.11 bearing 2.4 d t Fu and tearout 1.2 lc t Fu, J4.3 block shear "
    "Rn = 0.6 Fu Anv + Ubs Fu Ant <= 0.6 Fy Agv + Ubs Fu Ant, J2.4 fillet Rn = 0.6 FEXX (0.707 w) L, phi 0.75 / "
    "Omega 2.00, B4.3 hole + 1/16 in for net areas: https://www.aisc.org/globalassets/aisc/publications/standards/"
    "a360-22w.pdf, worked example https://skyciv.com/docs/skyciv-connection-design/"
    "design-of-steel-connections-using-aisc-360-16/single-plate-shear-connection-design-example"
)
# nominal bolt diameter, standard hole (Table J3.3)
BOLTS = [(0.75, 0.8125), (0.875, 0.9375), (1.0, 1.125)]
FNV = {("A325", "N"): 54, ("A325", "X"): 68, ("A490", "N"): 68, ("A490", "X"): 84}
PLATE_STEEL = {"A36": (36, 58), "A572 Gr 50": (50, 65)}
PITCH = 3.0
FEXX = 70


def bolt_shear(db, fnv):
    """Nominal shear of one bolt in single shear, kips."""
    return fnv * math.pi * db * db / 4


def bearing(lc, db, t, fu):
    """J3.11: the smaller of tearout 1.2 lc t Fu and bearing 2.4 d t Fu, one bolt, kips."""
    return min(1.2 * lc * t * fu, 2.4 * db * t * fu)


def bolt_bearings(n, db, dh, lev, t, fu, s=PITCH):
    """Bearing/tearout of each bolt, bottom (edge) bolt first; load acts down toward the bottom edge."""
    return [bearing(lev - dh / 2, db, t, fu)] + [bearing(s - dh, db, t, fu)] * (n - 1)


def block_shear(n, lev, leh, t, fy, fu, dh, dh_t=None, s=PITCH):
    """J4.3 on the L-shaped block of a single bolt line, Ubs = 1. dh_t is the hole across the tension plane."""
    dh_t = dh if dh_t is None else dh_t
    agv = t * (lev + (n - 1) * s)
    anv = agv - t * (n - 0.5) * (dh + 1 / 16)
    ant = t * (leh - 0.5 * (dh_t + 1 / 16))
    return min(0.6 * fu * anv, 0.6 * fy * agv) + fu * ant


def fillet_weld(w, length, fexx=FEXX, lines=2):
    """J2.4 nominal strength of fillet welds loaded along their length, kips."""
    return 0.6 * fexx * 0.707 * w * length * lines


def tab_strengths(n, db, dh, fnv, t, fy, fu, lev, leh, weld):
    """Nominal strengths of the tab: bolt shear, bearing sum, bolt group, block shear, weld."""
    rv = bolt_shear(db, fnv)
    bears = bolt_bearings(n, db, dh, lev, t, fu)
    depth = 2 * lev + (n - 1) * PITCH
    return {"shear": n * rv, "bearing": sum(bears), "bolts": sum(min(rv, b) for b in bears),
            "block": block_shear(n, lev, leh, t, fy, fu, dh), "weld": fillet_weld(weld, depth)}


@task("bolt_connection_packet", "structural", BOLT_SOURCE, DIFFICULTIES)
def bolt_connection_packet(rng, diff):
    return _retry(_bolt, rng, diff)


def _bolt(rng, diff):
    lrfd = rng.random() < 0.6
    f = 0.75 if lrfd else 0.5
    db, dh = rng.choice(BOLTS)
    grade, threads = rng.choice(["A325", "A490"]), rng.choice("NX")
    fnv = FNV[(grade, threads)]
    steel = rng.choice(list(PLATE_STEEL))
    fy, fu = PLATE_STEEL[steel]
    t = rng.choice([0.25, 0.3125, 0.375, 0.5])
    # AISC Manual Part 10 caps a conventional tab at about db/2 + 1/16 so it can rotate
    if t > db / 2 + 1 / 16:
        return None
    n = rng.randint(2, 7)
    lev = rng.choice([1.25, 1.5])
    leh = rng.choice([1.5, 1.75, 2.0])
    weld = rng.choice([0.1875, 0.25, 0.3125])
    depth = 2 * lev + (n - 1) * PITCH
    st = tab_strengths(n, db, dh, fnv, t, fy, fu, lev, leh, weld)
    rv = bolt_shear(db, fnv)
    bears = bolt_bearings(n, db, dh, lev, t, fu)
    for lc in (lev - dh / 2, PITCH - dh):
        if not clear_of(1.2 * lc, [2.4 * db], 0.02):
            return None
    if not clear_of(rv, bears, 0.02):
        return None
    agv = t * (lev + (n - 1) * PITCH)
    anv = agv - t * (n - 0.5) * (dh + 1 / 16)
    if not clear_of(fu * anv, [fy * agv], 0.02):
        return None
    word = "design" if lrfd else "allowable"
    codes = {"A": st["bolts"], "B": st["block"], "C": st["weld"]}
    gov = min(codes, key=codes.get)
    if diff in ("hard", "expert"):
        if not clear_of(codes[gov], [c for k, c in codes.items() if k != gov], 0.02):
            return None
        # block shear of a thin tab governs most draws; thin it out so the letter is not a giveaway
        if gov == "B" and rng.random() < 0.8:
            return None

    rows = [["method", "AISC 360-22 " + ("LRFD, phi = 0.75" if lrfd else "ASD, Omega = 2.00") + " for every limit "
             "state here"],
            ["bolt shear", "J3.7: Rn = Fnv Ab per bolt, single shear, Fnv from Table 1, Ab from the nominal diameter; "
                           "bolt group loaded concentrically (no eccentricity)"],
            ["bearing", "J3.11, deformation at service a design consideration: per bolt Rn = 1.2 lc t Fu, not more "
                        "than 2.4 d t Fu. Load acts down: lc = Lev - dh/2 for the bottom bolt, s - dh for the others "
                        "(dh = nominal hole)"]]
    if diff != "easy":
        rows.append(["bolt group", "each bolt gives the smaller of its shear and its bearing/tearout strength; the "
                                   "bolt group strength is the sum over the bolts"])
    if diff in ("hard", "expert"):
        rows.append(["block shear", "J4.3 on the plate, block between the bolt line and the free edge: Agv = t (Lev + "
                                    "(n-1) s), Anv = Agv - (n - 0.5)(dh + 1/16) t, Ant = (Leh - 0.5 (dh + 1/16)) t; "
                                    "Rn = min(0.6 Fu Anv, 0.6 Fy Agv) + Ubs Fu Ant, Ubs = 1"])
        rows.append(["weld", "J2.4: Rn = 0.6 FEXX (0.707 w) L per line, two lines, L = plate depth (no end "
                             "deduction), load along the weld; base metal not checked"])
        rows.append(["governing", "connection strength = smallest of A bolt group, B block shear of the plate, C weld "
                                  "to the support; report the code letter"])
    memo = (f"Single-plate shear tab: PL {FRAC[t]} in {steel}, shop welded both sides to the column flange with "
            f"{FRAC[weld]} in E70XX fillet welds over the full plate depth, field bolted to the beam web with {n} "
            f"{FRAC[db]} in {grade} bolts, threads {'included (N)' if threads == 'N' else 'excluded (X)'}, in one "
            f"vertical row at {fmt(PITCH)} in pitch, standard holes {FRAC[dh]} in. Edge distance from the bottom and "
            f"top bolts to the plate ends Lev = {FRAC[lev]} in; bolt line to the free vertical edge Leh = {FRAC[leh]} "
            f"in. Plate depth {fmt(depth)} in. Beam web and column are checked elsewhere.")
    tables = [table("Table 1: bolt strengths (Table J3.2 excerpt, ksi)", ["bolt", "threads", "Fnt", "Fnv"],
                    [[g, th, 90 if g == "A325" else 113, FNV[(g, th)]] for g in ("A325", "A490") for th in "NX"]),
              table("Table 2: steels (ksi)", ["grade", "Fy", "Fu", "use"],
                    [["A36", 36, 58, "plates"], ["A572 Gr 50", 50, 65, "plates"], ["A992", 50, 65, "W shapes only"]])]
    work = {k: f * v for k, v in st.items()}
    work["gov"] = gov

    if diff == "easy":
        deliverables = [f"the {word} shear strength of the {n} bolts together, in kips",
                        f"the {word} bearing/tearout strength of the plate at all {n} bolt holes together, in kips"]
        parts = [num_part("bolt shear", f * st["shear"], "kips"), num_part("bearing", f * st["bearing"], "kips")]
    elif diff == "medium":
        deliverables = [f"the {word} shear strength of the {n} bolts together, in kips",
                        f"the {word} bearing/tearout strength of the plate at all {n} bolt holes together, in kips",
                        f"the {word} strength of the bolt group, in kips"]
        parts = [num_part("bolt shear", f * st["shear"], "kips"), num_part("bearing", f * st["bearing"], "kips"),
                 num_part("bolt group", f * st["bolts"], "kips")]
    else:
        deliverables = [f"the {word} strength of the bolt group, in kips", f"the {word} block shear strength of the "
                        "plate, in kips", f"the {word} strength of the welds, in kips",
                        "the governing limit state (give its code letter)"]
        parts = [num_part("bolt group", f * st["bolts"], "kips"), num_part("block shear", f * st["block"], "kips"),
                 num_part("weld", f * st["weld"], "kips"), pick_part("governing", gov)]
    if diff == "expert":
        si_load = rng.random() < 0.5
        dead = pick(rng, 5, 40, 0.5)
        live = round(dead * pick(rng, 0.5, 2.5, 0.05), 1)
        demand = max(1.4 * dead, 1.2 * dead + 1.6 * live) if lrfd else dead + live
        if si_load:
            dead_kn, live_kn = round(dead * 4.448222, 0), round(live * 4.448222, 0)
            dead, live = dead_kn / 4.448222, live_kn / 4.448222
            demand = max(1.4 * dead, 1.2 * dead + 1.6 * live) if lrfd else dead + live
            load_txt = f"D = {fmt(dead_kn)} kN, L = {fmt(live_kn)} kN"
        else:
            load_txt = f"D = {fmt(dead)} kips, L = {fmt(live)} kips"
        strengths = []
        for k in range(2, 13):
            s_k = tab_strengths(k, db, dh, fnv, t, fy, fu, lev, leh, weld)
            strengths.append(f * min(s_k["bolts"], s_k["block"], s_k["weld"]))
        if demand > strengths[-1] or not clear_of(demand, strengths, 0.02):
            return None
        n_req = next(k for k, s_k in zip(range(2, 13), strengths) if s_k >= demand)
        if n_req == n and rng.random() < 0.5:
            return None
        rows.append(["demand", "ASCE 7-22 " + ("2.3.1 LRFD: Vu = the larger of 1.4D and 1.2D + 1.6L" if lrfd else
                                               "2.4.1 ASD: Va = D + L") + "; 1 kip = 4.448 kN"])
        rows.append(["bolt count", "more bolts keep the same pitch, Lev, Leh, plate and weld size; plate depth and weld "
                                   "length grow by one pitch per added bolt; 2 to 12 bolts"])
        memo += f" Beam end reaction (service): {load_txt}."
        deliverables.insert(0, f"the {'factored' if lrfd else 'ASD'} end shear demand, in kips")
        parts.insert(0, num_part("demand", demand, "kips"))
        deliverables.append("the smallest number of bolts whose connection strength meets that demand")
        parts.append(num_part("bolts needed", float(n_req), "bolts", 0.001))
        work.update({"demand": demand, "n_req": n_req})
    tables.insert(0, basis(rows))
    return {"question": packet("bolted shear tab", memo, tables, deliverables), "parts": parts, "work": work}


# --- components and cladding wind on a low-slope roof, ASCE 7-22 ch 30 part 1

CC_SOURCE = (
    "ASCE 7-22 26.10-1 qh = 0.00256 Kh Kzt Ke V^2 and 30.3-1 p = qh Kd [(GCp) - (GCpi)] (Kd moved out of qh), "
    "Fig 30.3-2A roof zones 1', 1, 2, 3 for h <= 60 ft and slope <= 7 degrees, log-linear in area, zone 3 as zone 2 "
    "behind a 3 ft parapet, 30.2.2 16 psf minimum: https://www.carlislesyntec.com/en/Resources/Media/Blog-Landing-Page/"
    "SpecTopics/2025/02/20/Adjustments-Between-ASCE-7-16-and-ASCE-7-22, worked example ASCE Guide to the Wind Load "
    "Provisions of ASCE 7-16 ch 6 https://pdfcoffee.com/wind-loads-guide-to-the-wind-load-provisions-of-asce-7-16-pdf"
    "-free.html, https://www.cedengineering.com/userfiles/S05-019.pdf"
)
# zone, (A1 ft^2, GCp at A1 and below), (A2 ft^2, GCp at A2 and above)
CC_ROOF = [("1'", 100, -0.9, 1000, -0.4), ("1", 10, -1.7, 500, -1.0), ("2", 10, -2.3, 500, -1.4),
           ("3", 10, -3.2, 500, -1.4)]
CC_OTHER = [("roof, positive", 10, 0.3, 100, 0.2), ("wall zone 5", 10, -1.4, 500, -0.8)]
AREA_SI = {10: 0.93, 100: 9.29, 500: 46.45, 1000: 92.9}
CC_MIN = (16.0, 0.77)  # psf, kPa
# clip label, description, allowable ASD uplift: lb, kN
CLIPS = [("C1", "standard clip, 2 #12 screws", 220, 0.98), ("C2", "standard clip, 3 #12 screws", 320, 1.42),
         ("C3", "heavy clip, 2 #14 screws", 400, 1.78), ("C4", "heavy clip, 3 #14 screws", 520, 2.31),
         ("C5", "heavy clip, 4 #14 screws", 650, 2.89), ("C6", "high-wind clip, 4 1/4 in bolts", 820, 3.65)]


def gcp_log(area, a1, g1, a2, g2):
    """GCp linear in log(area) between two breakpoints, flat outside them."""
    if area <= a1:
        return g1
    if area >= a2:
        return g2
    return g1 + (g2 - g1) * math.log10(area / a1) / math.log10(a2 / a1)


def roof_gcp(zone, area, si=False):
    _, a1, g1, a2, g2 = next(z for z in CC_ROOF if z[0] == zone)
    if si:
        a1, a2 = AREA_SI[a1], AREA_SI[a2]
    return gcp_log(area, a1, g1, a2, g2)


def cc_pressure(qh, gcp, gcpi, kd=KD):
    """ASCE 7-22 30.3-1, internal sign given."""
    return qh * kd * (gcp - gcpi)


def effective_area(span, width):
    """26.2: span times the larger of the tributary width and a third of the span."""
    return span * max(width, span / 3)


@task("wind_cc_packet", "structural", CC_SOURCE, DIFFICULTIES)
def wind_cc_packet(rng, diff):
    return _retry(_wind_cc, rng, diff)


def _wind_cc(rng, diff):
    si = rng.random() < 0.4
    exp = rng.choice("CD")
    heights = KZ_M if si else KZ_FT
    hu, pu, au, fu_ = ("m", "kPa", "m^2", "kN") if si else ("ft", "psf", "ft^2", "lb")
    if diff in ("easy", "medium"):
        h = heights[rng.randint(1, 6)]
    else:
        h = pick(rng, 3.5, 18.2, 0.1) if si else pick(rng, 12, 60, 0.5)
    v = pick(rng, 40, 80, 1) if si else pick(rng, 95, 180, 5)
    kzt = pick(rng, 1.0, 1.2, 0.01) if diff in ("hard", "expert") else 1.0
    elev = None
    if diff == "expert":
        elev = pick(rng, 0, 1800, 10) if si else pick(rng, 0, 6000, 50)
        ke = interp_rows(KE_M if si else KE_FT, elev)[0]
    elif diff == "hard":
        ke = rng.choice([1.0, 0.96, 0.93])
    else:
        ke = 1.0
    kh = kz_at(heights, KZ[exp], h)
    qh = velocity_pressure(kh, kzt, ke, v, si) / (1000 if si else 1)
    partial = diff in ("hard", "expert") and rng.random() < 0.3
    gcpi = 0.55 if partial else 0.18
    pmin = CC_MIN[1] if si else CC_MIN[0]
    parapet = None
    to_m2 = 0.092903

    rows = [["velocity pressure", "ASCE 7-22 26.10-1: qh = " + ("0.613 Kh Kzt Ke V^2 in Pa, V in m/s" if si else
                                                                 "0.00256 Kh Kzt Ke V^2 in psf, V in mph")
             + "; Kd is not in qh"],
            ["design pressure", "ASCE 7-22 30.3-1: p = qh Kd [(GCp) - (GCpi)], Kd = 0.85; "
             + ("partially enclosed, GCpi = +/-0.55" if partial else "enclosed, GCpi = +/-0.18")
             + ", sign giving the larger uplift; magnitude at least "
             + (f"{fmt(pmin)} kPa" if si else f"{fmt(pmin)} psf") + " (30.2.2)"],
            ["GCp", "Table 2 by zone and effective wind area A: linear in log10(A) between A1 and A2, end values "
                    "outside them"]]
    memo = (f"Enclosed low-rise building with a flat roof (slope under 7 degrees), mean roof height {fmt(h)} {hu}, "
            f"Exposure {exp}, basic wind speed {fmt(v)} {'m/s' if si else 'mph'}, Kzt = {fmt(kzt)}")
    if partial:
        memo = memo.replace("Enclosed", "Partially enclosed (large dock doors)", 1)
    if diff == "easy":
        memo += f", Ke = 1.0, Kh = {fmt(kh)} (given)."
    elif diff == "expert":
        memo += f", ground elevation {fmt(elev)} {hu}."
    else:
        memo += f", Ke = {fmt(ke)}."
    if diff != "easy":
        rows.append(["Kh", "Table 1 at h, linear between heights; the first row holds up to its top"])
    tables = []
    work = {"qh": qh, "kh": kh}

    if diff == "easy":
        zone = rng.choice(["1'", "1", "2", "3"])
        a1 = next(z[1] for z in CC_ROOF if z[0] == zone)
        area = pick(rng, 2, a1, 1) if not si else round(pick(rng, 2, a1, 1) * to_m2, 2)
        gcp = roof_gcp(zone, area, si)
        p = abs(cc_pressure(qh, gcp, gcpi))
        memo += f" Roof component in Zone {zone} with an effective wind area of {fmt(area)} {au}."
        deliverables = [f"qh, in {pu}", f"the magnitude of the design uplift pressure on the component, in {pu}"]
        if not clear_of(p, [pmin], 0.02):
            return None
        parts = [num_part("qh", qh, pu), num_part("uplift pressure", max(p, pmin), pu)]
        work.update({"gcp": gcp, "p": p})
    elif diff == "medium":
        zone = rng.choice(["1'", "1", "2", "3"])
        if si:
            span, width = pick(rng, 4, 12, 0.5), pick(rng, 1.2, 3, 0.1)
        else:
            span, width = pick(rng, 12, 40, 1), pick(rng, 4, 10, 0.5)
        area = effective_area(span, width)
        gcp = roof_gcp(zone, area, si)
        p = abs(cc_pressure(qh, gcp, gcpi))
        if not clear_of(p, [pmin], 0.02):
            return None
        rows.append(["effective wind area", "26.2: span times the larger of the tributary width and one third of the "
                                            "span"])
        memo += (f" Check a roof joist in Zone {zone}: span {fmt(span)} {hu}, joists at {fmt(width)} {hu} centres.")
        deliverables = [f"qh, in {pu}", f"the magnitude of GCp for the joist (Zone {zone})",
                        f"the magnitude of the design uplift pressure on the joist, in {pu}"]
        parts = [num_part("qh", qh, pu), num_part("GCp", abs(gcp), "-"), num_part("uplift pressure", max(p, pmin), pu)]
        work.update({"gcp": gcp, "area": area, "p": p})
    else:
        parapet = (pick(rng, 0.3, 1.5, 0.05) if si else pick(rng, 1, 5, 0.5))
        limit = 0.9 if si else 3.0
        if not clear_of(parapet, [limit], 0.05):
            return None
        zone = "2" if parapet >= limit else "3"
        if si:
            purlin = pick(rng, 1.2, 1.8, 0.1)
            clip_mm = rng.choice([300, 400, 500, 600, 750, 900, 1200])
            clip = clip_mm / 1000
            spacing_txt = f"{clip_mm} mm"
        else:
            purlin = pick(rng, 4, 6, 0.5)
            clip_in = rng.choice([12, 16, 18, 24, 30, 36, 48])
            clip = clip_in / 12
            spacing_txt = f"{clip_in} in" if diff == "expert" else f"{fmt(clip)} ft"
        area = purlin * clip
        gcp = roof_gcp(zone, area, si)
        p = abs(cc_pressure(qh, gcp, gcpi))
        if p < 1.05 * pmin:
            return None
        rows.append(["parapet", "Fig 30.3-2A: with a parapet " + ("0.9 m" if si else "3 ft") + " or higher all "
                     "round, Zone 3 takes the Zone 2 values"])
        rows.append(["clip area", "effective wind area of a clip = its tributary area, purlin spacing x clip spacing"])
        memo += (f" Parapet {fmt(parapet)} {hu} high all round. Standing seam panels on purlins at {fmt(purlin)} {hu}, "
                 f"panel clips at {spacing_txt} along each purlin. Design the clips in the worst roof zone.")
        deliverables = [f"qh, in {pu}", "the magnitude of GCp in the governing zone at the clip's effective wind area",
                        f"the magnitude of the design uplift pressure there, in {pu}"]
        parts = [num_part("qh", qh, pu), num_part("GCp", abs(gcp), "-"), num_part("uplift pressure", p, pu)]
        if diff == "hard":
            force = 0.6 * p * area
            rows.append(["clip force", "ASCE 7-22 2.4.1 ASD: 0.6W, force = 0.6 p A; panel dead load ignored"])
        else:
            if si:
                dead_kg = pick(rng, 8, 20, 1)
                dead = dead_kg * 9.81 / 1000
                dead_txt = f"{fmt(dead_kg)} kg/m^2"
            else:
                dead_kpa = pick(rng, 0.08, 0.2, 0.01)
                dead = dead_kpa / PSF_KPA
                dead_txt = f"{fmt(dead_kpa)} kPa"
            force = 0.6 * (p - dead) * area
            memo += f" Roof panels and insulation weigh {dead_txt}."
            rows.append(["clip force", "ASCE 7-22 2.4.1 ASD combination 0.6D + 0.6W: net uplift = 0.6 (|p| - D) A, |p| the uplift magnitude, D resisting"])
        deliverables.append(f"the ASD uplift force on one clip, in {fu_}")
        parts.append(num_part("clip force", force, fu_))
        work.update({"gcp": gcp, "area": area, "p": p, "zone": zone, "force": force, "si": si,
                     "parapet": parapet, "limit": limit})
        if diff == "expert":
            caps = [c[3] if si else c[2] for c in CLIPS]
            if force > caps[-1] or not clear_of(force, caps, 0.02):
                return None
            best = next(c[0] for c, cap in zip(CLIPS, caps) if cap >= force)
            tables.append(table(f"Table 4: panel clips, allowable ASD uplift ({fu_})", ["clip", "description",
                                                                                         "allowable"],
                                [[c[0], c[1], fmt(cap)] for c, cap in zip(CLIPS, caps)]))
            rows.append(["clip", "first clip in Table 4 (lightest first) whose allowable is at least the clip force"])
            deliverables.append("the clip to use (give its label)")
            parts.append(pick_part("clip", best))
            work["clip"] = best
        elif not (0.05 < force < (3.8 if si else 900)):
            return None

    if diff != "easy":
        lo = heights[:7]
        tables.insert(0, table(f"Table 1: Kh (ASCE 7-22 Table 26.10-1 excerpt, z in {hu})", ["z", "Exposure C",
                                                                                               "Exposure D"],
                               [[("0-" if i == 0 else "") + fmt(z), fmt(KZ["C"][i]), fmt(KZ["D"][i])]
                                for i, z in enumerate(lo)]))
    area_txt = (lambda a: fmt(AREA_SI[a])) if si else (lambda a: fmt(a))
    gtab = table(f"Table 2: C&C GCp, h <= 60 ft, slope <= 7 degrees (Fig 30.3-2A excerpt, A in {au})",
                 ["surface / zone", "A1", "GCp, A <= A1", "A2", "GCp, A >= A2"],
                 [[f"roof zone {z}", area_txt(a1), fmt(g1), area_txt(a2), fmt(g2)] for z, a1, g1, a2, g2 in CC_ROOF]
                 + [[name, area_txt(a1), fmt(g1), area_txt(a2), fmt(g2)] for name, a1, g1, a2, g2 in CC_OTHER])
    tables.insert(1 if diff != "easy" else 0, gtab)
    if diff == "expert":
        rows.append(["Ke", "Table 3 at the ground elevation, linear between rows"])
        tables.insert(2, table("Table 3: Ke (Table 26.9-1)", [f"elevation ({hu})", "Ke"],
                               [[fmt(a), fmt(b)] for a, b in (KE_M if si else KE_FT)]))
    tables.insert(0, basis(rows))
    return {"question": packet("roof components and cladding wind", memo, tables, deliverables), "parts": parts,
            "work": work}
