"""Structural member packets: a reinforced concrete beam, a spread footing and a steel column.

Each prompt carries its design basis (Table 0), so the answer rests on the clauses stated, not on which code edition
the model remembers. Items alternate between US customary and SI.
"""

import math

from .core import DIFFICULTIES, fmt, pick, task
from .packets import basis, clear_of, num_part, packet, pick_part, table

PSF_KPA = 0.0478803

# --- concrete beam, ACI 318-19

RC_BEAM_SOURCE = (
    "ACI 318-19 22.2 (stress block, beta1 Table 22.2.2.4.3), 21.2.2 (tension controlled at eps_t >= eps_ty + 0.003), "
    "9.6.1.2 (As,min), 25.2.1 (clear bar spacing); ASCE 7-22 2.3.1 combinations: "
    "https://structurepoint.org/publication/pdf/Simply%20Supported%20Reinforced%20Concrete%20Beam%20Analysis%20and%20Design%20(ACI%20318-14).pdf, "
    "https://www.structuremag.org/article/flexural-design-of-reinforced-concrete-beam-sections"
)
# designation, area, diameter: in^2 and in, or mm^2 and mm
BARS_US = [("#5", 0.31, 0.625), ("#6", 0.44, 0.75), ("#7", 0.60, 0.875), ("#8", 0.79, 1.0), ("#9", 1.00, 1.128),
           ("#10", 1.27, 1.27)]
BARS_SI = [("16 mm", 201, 16), ("20 mm", 314, 20), ("25 mm", 491, 25), ("32 mm", 804, 32)]


def beta1(fc, si):
    """ACI 318-19 Table 22.2.2.4.3, f'c in psi (US) or MPa (SI)."""
    if si:
        # the SI table steps to 0.65 at 55 MPa, where the line still gives 0.657
        return 0.65 if fc >= 55 else min(0.85, 0.85 - 0.05 * (fc - 28) / 7)
    return min(0.85, max(0.65, 0.85 - 0.05 * (fc - 4000) / 1000))


def as_required(mu, b, d, fc, fy, phi=0.9):
    """As from Mu = phi As fy (d - a/2), a = As fy / (0.85 f'c b), smaller root. Consistent units: kip-in, in, ksi
    or N mm, mm, MPa."""
    k = fy / (1.7 * fc * b)
    disc = d * d - 4 * k * mu / (phi * fy)
    if disc < 0:  # the section cannot carry Mu as singly reinforced
        return math.inf
    return (d - math.sqrt(disc)) / (2 * k)


def as_min(b, d, fc, fy, si):
    """ACI 318-19 9.6.1.2, f'c and fy in psi (US) or MPa (SI)."""
    if si:
        return max(0.25 * math.sqrt(fc), 1.4) / fy * b * d
    return max(3 * math.sqrt(fc), 200) / fy * b * d


def section(as_, b, d, fc, fy, si):
    """Stress block depth a, neutral axis c and eps_t for a single layer at depth d; fc, fy in psi or MPa."""
    a = as_ * fy / (0.85 * fc * b)
    c = a / beta1(fc, si)
    return a, c, 0.003 * (d - c) / c


def phi_mn(as_, b, d, fc, fy):
    a = as_ * fy / (0.85 * fc * b)
    return 0.9 * as_ * fy * (d - a / 2)


def clear_spacing(db, agg, si):
    """ACI 318-19 25.2.1: the largest of 1 in (25 mm), db and 4/3 of the aggregate size."""
    return max(25.0 if si else 1.0, db, 4 * agg / 3)


def layer_width(n, db, cover, stirrup, agg, si):
    return 2 * (cover + stirrup) + n * db + (n - 1) * clear_spacing(db, agg, si)


def bar_sets(bars, b, cover, stirrup, agg, si):
    """Every (area, designation, n) that fits one layer in width b, at least 2 bars."""
    out = []
    for name, area, db in bars:
        n = 2
        while layer_width(n, db, cover, stirrup, agg, si) <= b:
            out.append((n * area, name, n))
            n += 1
    return sorted(out)


def span_moment(w, span, m1, m2):
    """Largest positive moment in a span under uniform w with hogging end moments m1, m2 (positive numbers)."""
    x = span / 2 + (m1 - m2) / (w * span)
    return w * span * x / 2 - w * x * x / 2 - m1 + (m1 - m2) * x / span


@task("rc_beam_packet", "structural", RC_BEAM_SOURCE, DIFFICULTIES)
def rc_beam_packet(rng, diff):
    while True:
        out = _rc_beam(rng, diff)
        if out:
            return out


def _rc_beam(rng, diff):
    si = rng.random() < 0.5
    if si:
        b = pick(rng, 250, 500, 50)
        h = pick(rng, 400, 900, 50)
        d = h - 65
        span = pick(rng, 4, 10, 0.1)
        fc = rng.choice([25, 28, 32, 35, 40])
        fy = 420
        sw = b * h / 1e6 * 23.6
        u = {"len": "m", "w": "kN/m", "m": "kN·m", "area": "mm^2", "dim": "mm", "f": "MPa"}
        slender = span * 1000 / h
    else:
        b = rng.choice([12, 14, 16, 18, 20, 24])
        h = pick(rng, 18, 36, 2)
        d = h - 2.5
        span = pick(rng, 14, 32, 0.5)
        fc = rng.choice([3000, 4000, 5000, 6000])
        fy = 60000
        sw = b * h / 144 * 0.150
        u = {"len": "ft", "w": "kip/ft", "m": "kip-ft", "area": "in^2", "dim": "in", "f": "psi"}
        slender = span * 12 / h
    # ACI 318-19 Table 9.3.1.1 gives l/16 for a simply supported beam; keep depths a designer would draw
    if not (1.2 <= h / b <= 3 and 9 <= slender <= 16):
        return None

    rows, na_rows = [], []
    if diff == "expert":
        trib = pick(rng, 2.5, 5, 0.25) if si else pick(rng, 8, 16, 0.5)
        if si:
            slab = pick(rng, 125, 200, 5)
            sdl = pick(rng, 0.5, 1.5, 0.05)
            live = rng.choice([1.9, 2.4, 3.8, 4.8])
            wall = pick(rng, 0, 8, 0.5)
            wd = slab / 1000 * 23.6 * trib + sdl * trib + wall + sw
            wl = live * trib
            rows = [["Slab", f"{fmt(slab)} mm at 23.6 kN/m^3", "on this beam"],
                    ["Superimposed dead", f"{fmt(sdl)} kPa", "on this beam"],
                    ["Floor live", f"{fmt(live)} kPa", "on this beam"]]
            if wall:
                rows.append(["Partition wall on the beam line", f"{fmt(wall)} kN/m", "on this beam"])
            na_rows = [["Roof snow", f"{fmt(pick(rng, 1, 2, 0.1))} kPa", "roof only, not this floor"],
                       ["Plant on beam B-4", f"{fmt(pick(rng, 10, 40, 1))} kN/m", "on beam B-4, not this beam"]]
        else:
            slab = pick(rng, 5, 8, 0.5)
            sdl = pick(rng, 10, 30, 1)
            live = rng.choice([40, 50, 80, 100])
            wall = pick(rng, 0, 600, 50)
            wd = slab / 12 * 0.150 * trib + sdl / 1000 * trib + wall / 1000 + sw
            wl = live / 1000 * trib
            rows = [["Slab", f"{fmt(slab)} in at 150 pcf", "on this beam"],
                    ["Superimposed dead", f"{fmt(sdl)} psf", "on this beam"],
                    ["Floor live", f"{fmt(live)} psf", "on this beam"]]
            if wall:
                rows.append(["Partition wall on the beam line", f"{fmt(wall)} plf", "on this beam"])
            na_rows = [["Roof snow", f"{fmt(pick(rng, 20, 40, 1))} psf", "roof only, not this floor"],
                       ["Plant on beam B-4", f"{fmt(pick(rng, 0.5, 3, 0.1))} kip/ft", "on beam B-4, not this beam"]]
    else:
        if si:
            wsd = pick(rng, 10, 40, 0.5)
            wl = pick(rng, 8, 35, 0.5)
        else:
            wsd = pick(rng, 0.4, 2.5, 0.05)
            wl = pick(rng, 0.3, 2.0, 0.05)
        wd = wsd + (sw if diff != "easy" else 0.0)

    wu = max(1.4 * wd, 1.2 * wd + 1.6 * wl) if diff != "easy" else 1.2 * wd + 1.6 * wl
    m0 = wu * span**2 / 8
    m1 = m2 = 0.0
    ends = diff in ("hard", "expert") and rng.random() < 0.6
    if ends:
        if 1.4 * wd > 1.2 * wd + 1.6 * wl:
            return None
        m1 = round(m0 * pick(rng, 0.3, 0.8, 0.05))
        m2 = round(m0 * pick(rng, 0.3, 0.8, 0.05)) if rng.random() < 0.6 else 0.0
        if not m1 and not m2:
            return None
        # keep end moments under 0.9 of the fixed-end moment: wL^2/12 with both ends held, wL^2/8 with one pinned
        if m1 and m2 and max(m1, m2) > 0.9 * m0 * 8 / 12:
            return None
    mu = span_moment(wu, span, m1, m2)

    # flexure in N mm and MPa, or kip-in and ksi
    if si:
        as_flex = as_required(mu * 1e6, b, d, fc, fy)
    else:
        as_flex = as_required(mu * 12, b, d, fc / 1000, fy / 1000)
    if not math.isfinite(as_flex):
        return None
    amin = as_min(b, d, fc, fy, si)
    if not clear_of(as_flex, [amin], 0.02):
        return None
    as_req = max(as_flex, amin) if diff != "easy" else as_flex
    eps_limit = fy / (200000 if si else 29e6) + 0.003
    _, _, eps_req = section(as_req, b, d, fc, fy, si)
    if eps_req < 1.15 * eps_limit or as_req / (b * d) < 0.0025:
        return None

    tables = []
    combo = "the larger of 1.4D and 1.2D + 1.6L" if diff != "easy" else "1.2D + 1.6L"
    sw_rule = (f"beam self-weight from b and h at {'23.6 kN/m^3' if si else '150 pcf'} is dead load"
               if diff != "easy" else "the dead load given includes the beam self-weight")
    if diff == "expert":
        sw_rule += "; the slab counts over the full tributary width, with no deduction where it sits over the web"
    moment_rule = "Mu = wu L^2 / 8, simply supported"
    if ends:
        moment_rule = ("Mu is the largest positive moment in the span with the factored support moments acting "
                       "(it is not at midspan when they differ)")
    es = "200,000 MPa" if si else "29,000,000 psi"
    b1 = ("0.85 for f'c up to 28 MPa, less 0.05 per 7 MPa above, not below 0.65" if si
          else "0.85 for f'c up to 4000 psi, less 0.05 per 1000 psi above, not below 0.65")
    amin_rule = ("larger of 0.25 sqrt(f'c) bw d / fy and 1.4 bw d / fy (MPa)" if si
                 else "larger of 3 sqrt(f'c) bw d / fy and 200 bw d / fy (psi)")
    rules = [
        ["loads", f"ASCE 7-22 2.3.1: {combo}; {sw_rule}"],
        ["moment", moment_rule],
        ["flexure", "ACI 318-19 22.2: phi Mn = 0.9 As fy (d - a/2), a = As fy / (0.85 f'c b), singly reinforced"],
    ]
    if diff != "easy":
        rules.append(["minimum steel", f"ACI 318-19 9.6.1.2: As,min is the {amin_rule}; As,req is not less"])
        rules.append(["strain", f"c = a / beta1, beta1 {b1} (Table 22.2.2.4.3); eps_t = 0.003 (d - c) / c; "
                                f"tension controlled when eps_t >= fy/Es + 0.003, Es = {es}"])
    deliverables = [f"the factored design moment Mu, in {u['m']}", f"the required tension steel As,req, in {u['area']}"]
    parts = [num_part("Mu", mu, u["m"]), num_part("As,req", as_req, u["area"])]
    work = {"wd": wd, "wl": wl, "wu": wu, "as_flex": as_flex, "as_min": amin}

    if diff in ("hard", "expert"):
        bars = BARS_SI if si else BARS_US
        if si:
            cover, stirrup, agg = rng.choice([40, 50]), rng.choice([10, 12]), rng.choice([20, 25])
        else:
            cover, stirrup, agg = 1.5, rng.choice([0.375, 0.5]), rng.choice([0.75, 1.0])
        sets = bar_sets(bars, b, cover, stirrup, agg, si)
        ok = [s for s in sets if s[0] >= as_req]
        if not ok or not clear_of(as_req, [s[0] for s in sets], 0.02):
            return None
        best = ok[0]
        # a second set within 1% of the same area would make the pick a coin toss
        if len(ok) > 1 and ok[1][0] < 1.01 * best[0]:
            return None
        widths = [layer_width(n, db, cover, stirrup, agg, si) for _, _, db in bars for n in range(2, 12)]
        if not clear_of(b, widths, 0.01):
            return None
        db = next(x[2] for x in bars if x[0] == best[1])
        if h - cover - stirrup - db / 2 < d - (3 if si else 0.125):
            return None
        as_prov = best[0]
        _, _, eps_prov = section(as_prov, b, d, fc, fy, si)
        if eps_prov < 1.1 * eps_limit:
            return None
        pmn = phi_mn(as_prov, b, d, fc, fy) / (1e6 if si else 12000)
        unit = "mm" if si else "in"
        rules.append(["bars", f"one layer, one bar size from Table 2, at least 2 bars; clear spacing at least the "
                              f"largest of {'25 mm' if si else '1 in'}, db and 4/3 of the aggregate size (ACI 318-19 "
                              "25.2.1); width needed 2 (cover + stirrup) + n db + (n - 1) × clear spacing <= b; use "
                              "the set with the least area >= As,req; d unchanged"])
        header = ["bar", f"area {u['area']}", f"diameter {unit}"]
        bar_rows = [[n, fmt(a), fmt(db)] for n, a, db in bars]
        if diff == "expert":
            # rows that are in the table but may not be used for the flexural bars
            small = ["10 mm", "79", "10", "stirrups only"] if si else ["#4", "0.2", "0.5", "stirrups only"]
            big = ["40 mm", "1257", "40", "not stocked"] if si else ["#11", "1.56", "1.41", "not stocked"]
            bar_rows = [small] + [r + ["stocked"] for r in bar_rows] + [big]
            header.append("status")
        tables.append(table("Table 2: bars", header, bar_rows))
        deliverables.append(f"the area of the bar set picked under the bars rule (n × bar area), in {u['area']}")
        deliverables.append(f"phi Mn with those bars, in {u['m']}")
        parts += [num_part("As,provided", as_prov, u["area"], 0.001), num_part("phi Mn", pmn, u["m"])]
        if diff == "expert":
            deliverables.append("eps_t with those bars")
            parts.append(num_part("eps_t", eps_prov, "-"))
        work.update({"bars": f"{best[2]} x {best[1]}", "cover": cover, "stirrup": stirrup, "agg": agg})
    elif diff == "medium":
        deliverables.append("eps_t at As,req")
        parts.append(num_part("eps_t", eps_req, "-"))

    w = u["w"]
    memo = f"Floor beam B-3, b = {fmt(b)} {u['dim']}, h = {fmt(h)} {u['dim']}, d = {fmt(d)} {u['dim']}, span {fmt(span)} {u['len']}. "
    memo += f"f'c = {fmt(fc)} {u['f']}, fy = {fmt(fy)} {u['f']}. "
    if diff == "expert":
        memo += f"Tributary width {fmt(trib)} {u['len']}; loads in Table 1. "
        rows = rows + na_rows
        rng.shuffle(rows)
        tables.insert(0, table("Table 1: loads", ["item", "value", "status"], rows))
    elif diff == "easy":
        memo += f"Service dead load {fmt(wd)} {w} (self-weight included), live load {fmt(wl)} {w}. "
    else:
        memo += f"Superimposed dead load {fmt(wsd)} {w}, live load {fmt(wl)} {w}. "
    if ends:
        sup = f"left {fmt(m1)} {u['m']}" + (f", right {fmt(m2)} {u['m']}" if m2 else ", right end pinned")
        memo += f"Continuity gives factored hogging support moments under 1.2D + 1.6L: {sup}. "
    if diff in ("hard", "expert"):
        memo += f"Cover {fmt(cover)} {unit} to the stirrups, stirrup diameter {fmt(stirrup)} {unit}, max aggregate {fmt(agg)} {unit}."
    tables.insert(0, basis(rules))
    return {"question": packet("concrete beam B-3", memo.strip(), tables, deliverables), "parts": parts, "work": work}


# --- spread footing, ACI 318-19, with a clay settlement on expert

FOOTING_SOURCE = (
    "ACI 318-19 Table 22.6.5.2 two-way shear, Table 22.5.5.1(c) one-way shear, 22.5.5.1.3 size effect, 13.2.6.2 "
    "(size effect may be neglected for isolated footings): https://www.concrete.org/portals/0/files/pdf/318-example-1_rf_r1.pdf, "
    "https://eng-tips.com/threads/risacalc-spread-footing-module-size-effect-factor-per-aci-318-19.515753; "
    "2:1 stress spread and Cc consolidation: https://structville.com/depth-and-rate-of-consolidation-settlement-on-clay-soils"
)


def lambda_s(d, si):
    """ACI 318-19 22.5.5.1.3, d in in or mm."""
    return min(1.0, math.sqrt(2 / (1 + (0.004 * d if si else d / 10))))


def punching_vc(fc, c, d, si, size_effect=False, alpha_s=40, beta=1.0):
    """Two-way vc, ACI 318-19 Table 22.6.5.2, square column c, lambda = 1. psi or MPa."""
    bo = 4 * (c + d)
    ls = lambda_s(d, si) if size_effect else 1.0
    if si:
        k = min(0.33, 0.17 * (1 + 2 / beta), 0.083 * (2 + alpha_s * d / bo))
    else:
        k = min(4.0, 2 + 4 / beta, 2 + alpha_s * d / bo)
    return k * ls * math.sqrt(fc)


def punching_phi_vc(fc, c, d, si, size_effect=False):
    """phi Vc in kip (c, d in in, f'c psi) or kN (mm, MPa)."""
    return 0.75 * punching_vc(fc, c, d, si, size_effect) * 4 * (c + d) * d / 1000


def punching_vu(pu, qu, c, d, si):
    """Pu less the pressure inside the critical perimeter; B units ft or m, c and d in in or mm."""
    side = (c + d) / (1000 if si else 12)
    return pu - qu * side * side


def oneway_phi_vc(fc, rho, bw, d, si, size_effect=False):
    """ACI 318-19 Table 22.5.5.1(c), no shear reinforcement, Nu = 0. bw, d in in (lb out / 1000 = kip) or mm (kN)."""
    ls = lambda_s(d, si) if size_effect else 1.0
    k = 0.66 if si else 8.0
    return 0.75 * k * ls * rho ** (1 / 3) * math.sqrt(fc) * bw * d / 1000


def oneway_vu(qu, B, c, d, si):
    k = 1000 if si else 12
    return max(0.0, qu * B * ((B - c / k) / 2 - d / k))


def stress_2to1(p, B, z):
    return p / ((B + z) * (B + z))


def effective_stress(layers, gw):
    """layers: (thickness, unit weight, below water table) from the surface down."""
    return sum(h * (g - gw if wet else g) for h, g, wet in layers)


def consolidation(cc, H, e0, s0, ds):
    return cc * H / (1 + e0) * math.log10((s0 + ds) / s0)


@task("footing_packet", "structural", FOOTING_SOURCE, DIFFICULTIES)
def footing_packet(rng, diff):
    while True:
        out = _footing(rng, diff)
        if out:
            return out


def _footing(rng, diff):
    si = rng.random() < 0.5
    if si:
        c = pick(rng, 350, 750, 50)
        D = pick(rng, 700, 3000, 10)
        L = pick(rng, 300, 1600, 10)
        qa = pick(rng, 150, 350, 5)
        Df = pick(rng, 1, 2, 0.1)
        h = pick(rng, 500, 1000, 50)
        gc, gs = 23.6, 18.0
        qnet = qa - h / 1000 * gc - (Df - h / 1000) * gs
        inc, dstep, dmin = 0.1, 25, 250
        fc = rng.choice([25, 28, 32, 35])
        u = {"len": "m", "dim": "mm", "p": "kN", "q": "kPa", "f": "MPa"}
    else:
        c = pick(rng, 14, 30, 2)
        D = pick(rng, 150, 650, 5)
        L = pick(rng, 60, 350, 5)
        qa = pick(rng, 3000, 6000, 250)
        Df = pick(rng, 3, 6, 0.5)
        h = pick(rng, 18, 42, 6)
        gc, gs = 150.0, 120.0
        qnet = qa - h / 12 * gc - (Df - h / 12) * gs
        inc, dstep, dmin = 0.5, 1, 10
        fc = rng.choice([3000, 4000, 5000])
        u = {"len": "ft", "dim": "in", "p": "kip", "q": "ksf", "f": "psi"}
    if Df * (1000 if si else 12) < h + (150 if si else 6) or L > D:
        return None
    if diff == "easy":
        qnet = qa
    p_service = D + L
    b_raw = math.sqrt(p_service / (qnet if si else qnet / 1000))
    if not clear_of(b_raw, [k * inc for k in range(1, 200)], 0.01):
        return None
    B = round(math.ceil(b_raw / inc) * inc, 6)
    if not (1.5 <= B <= 5 if si else 5 <= B <= 16):
        return None
    pu = max(1.4 * D, 1.2 * D + 1.6 * L)
    qu = pu / B**2
    work = {"b_raw": b_raw, "qnet": qnet, "pu": pu}

    tables, rules = [], []
    if diff == "easy":
        memo = (f"Square spread footing under a {fmt(c)} {u['dim']} square column. Service loads D = {fmt(D)} "
                f"{u['p']}, L = {fmt(L)} {u['p']}. Net allowable bearing {fmt(qa)} {'kPa' if si else 'psf'}. Size B "
                f"from D + L over the net allowable bearing, rounded up to the next {fmt(inc)} {u['len']}. Factored "
                f"net pressure qu = Pu / B^2 with Pu the larger of 1.4D and 1.2D + 1.6L.")
        deliverables = [f"the footing width B, in {u['len']}", f"the factored net pressure qu, in {u['q']}"]
        parts = [num_part("B", B, u["len"], 0.001), num_part("qu", qu, u["q"])]
        return {"question": packet("column footing F-1", memo, tables, deliverables), "parts": parts, "work": work}

    gu = "kN/m^3" if si else "pcf"
    rules.append(["plan size", f"B = sqrt((D + L) / q_net), q_net = q_allow less the footing weight ({fmt(gc)} {gu} "
                               f"over h) and the soil above it ({fmt(gs)} {gu} from grade down to the footing top, so the base depth less h); round B up to the next {fmt(inc)} {u['len']}"])
    rules.append(["factored pressure", "qu = Pu / B^2, Pu the larger of 1.4D and 1.2D + 1.6L (column load only)"])
    rules.append(["punching shear", "ACI 318-19 22.6: perimeter at d/2, bo = 4 (c + d), Vu = Pu - qu (c + d)^2; "
                                    "phi = 0.75; vc = least of " + ("0.33, 0.17 (1 + 2/beta) and 0.083 (2 + alpha_s d/bo), "
                                    "times lambda_s lambda sqrt(f'c) MPa" if si else "4, (2 + 4/beta) and (2 + alpha_s "
                                    "d/bo), times lambda_s lambda sqrt(f'c) psi") + "; beta = 1, alpha_s = 40, lambda = 1"])
    size_effect = False
    rho = 0.0
    if diff == "medium":
        rules.append(["size effect", "lambda_s = 1, neglected as ACI 318-19 13.2.6.2 permits for isolated footings"])
    if diff in ("hard", "expert"):
        size_effect = rng.random() < 0.5
        rho = pick(rng, 0.0018, 0.004, 0.0001)
        rules.append(["one-way shear", "ACI 318-19 Table 22.5.5.1(c), no shear reinforcement: phi Vc = 0.75 × "
                                       f"{'0.66' if si else '8'} lambda_s lambda rho_w^(1/3) sqrt(f'c) B d, rho_w = "
                                       f"{fmt(rho)}; section at d from the column face, Vu = qu B ((B - c)/2 - d)"])
        if size_effect:
            rules.append(["size effect", "project rule: apply lambda_s = sqrt(2 / (1 + " + ("0.004 d))) <= 1, d in mm"
                                         if si else "d/10)) <= 1, d in in") + " (22.5.5.1.3) to both shear checks"])
        else:
            rules.append(["size effect", "lambda_s = 1, neglected as ACI 318-19 13.2.6.2 permits for isolated footings"])
        rules.append(["depth", f"the smallest d, a multiple of {dstep} {u['dim']}, that passes both shear checks"])

        def util(dd):
            return max(punching_vu(pu, qu, c, dd, si) / punching_phi_vc(fc, c, dd, si, size_effect),
                       oneway_vu(qu, B, c, dd, si) / oneway_phi_vc(fc, rho, B * (1000 if si else 12), dd, si, size_effect))

        d = dmin
        while util(d) > 1:
            d += dstep
            if d > (1200 if si else 48):
                return None
        if d == dmin or util(d) > 0.98 or util(d - dstep) < 1.02:
            return None
        # the depth found should be near the thickness assumed for the overburden
        if not 0 <= h - d - (100 if si else 4) <= (250 if si else 10):
            return None
        work["util"] = util(d)
    else:
        d = h - (100 if si else 4)
    vu2 = punching_vu(pu, qu, c, d, si)
    pvc = punching_phi_vc(fc, c, d, si, size_effect)
    # the trial depth on medium should be one a designer might try, so the check can go either way
    if diff == "medium" and not 0.6 <= vu2 / pvc <= 1.3:
        return None
    work.update({"d": d, "vu2": vu2, "phi_vc2": pvc})

    memo = (f"Square spread footing F-1 under a {fmt(c)} {u['dim']} square column, f'c = {fmt(fc)} {u['f']}. "
            f"Service column loads D = {fmt(D)} {u['p']}, L = {fmt(L)} {u['p']}. ")
    qa_text = f"{fmt(qa / 1000)} ksf" if diff == "expert" and not si else f"{fmt(qa)} {'kPa' if si else 'psf'}"
    memo += (f"Gross allowable bearing {qa_text}; footing base {fmt(Df)} {u['len']} below grade, footing thickness h = "
             f"{fmt(h)} {u['dim']} for the overburden.")
    if diff == "medium":
        memo += f" Check punching at d = {fmt(d)} {u['dim']}."
        deliverables = [f"the footing width B, in {u['len']}", f"the punching shear Vu, in {u['p']}",
                        f"the punching shear strength phi Vc, in {u['p']}"]
        parts = [num_part("B", B, u["len"], 0.001), num_part("Vu", vu2, u["p"]), num_part("phi Vc", pvc, u["p"])]
    else:
        deliverables = [f"the footing width B, in {u['len']}", f"the factored net pressure qu, in {u['q']}",
                        f"the required effective depth d, in {u['dim']}", f"phi Vc for punching at that d, in {u['p']}"]
        parts = [num_part("B", B, u["len"], 0.001), num_part("qu", qu, u["q"]), num_part("d", float(d), u["dim"], 0.001),
                 num_part("phi Vc", pvc, u["p"])]

    if diff == "expert":
        if si:
            ds = Df + pick(rng, 1, 4, 0.1)
            H = pick(rng, 2, 6, 0.1)
            dw = pick(rng, 0.5, ds, 0.1)
            g_dry, g_sat, g_clay, gw = pick(rng, 16, 18, 0.1), pick(rng, 18.5, 20.5, 0.1), pick(rng, 17, 19.5, 0.1), 9.81
            p_settle = p_service
        else:
            ds = Df + pick(rng, 3, 12, 0.5)
            H = pick(rng, 6, 20, 0.5)
            dw = pick(rng, 2, ds, 0.5)
            g_dry, g_sat, g_clay, gw = pick(rng, 105, 120, 1), pick(rng, 120, 132, 1), pick(rng, 105, 120, 1), 62.4
            p_settle = p_service * 1000
        cc = pick(rng, 0.15, 0.45, 0.01)
        e0 = pick(rng, 0.6, 1.1, 0.01)
        z = ds + H / 2 - Df
        s0 = effective_stress([(dw, g_dry, False), (ds - dw, g_sat, True), (H / 2, g_clay, True)], gw)
        dsig = stress_2to1(p_settle, B, z)
        sc = consolidation(cc, H, e0, s0, dsig) * (1000 if si else 12)
        if not (8 <= sc <= 100 if si else 0.3 <= sc <= 4):
            return None
        rules.append(["settlement", "primary consolidation of the normally consolidated clay at mid-layer: Sc = Cc H / "
                                    "(1 + e0) log10((s0' + ds) / s0'); ds = (D + L) / (B + z)^2 by 2:1 spread (gross load, no relief "
                                    "for the excavated soil), z from "
                                    f"the footing base to mid-layer; gamma_w = {fmt(gw)} {gu}"])
        soil = [["Sand", f"0 to {fmt(ds)} {u['len']}", f"{fmt(g_dry)} {gu} above the water table, {fmt(g_sat)} below", "-"],
                ["Clay, normally consolidated", f"{fmt(ds)} to {fmt(ds + H)} {u['len']}", f"{fmt(g_clay)} {gu} saturated",
                 f"Cc = {fmt(cc)}, e0 = {fmt(e0)}"],
                ["Dense gravel", f"below {fmt(ds + H)} {u['len']}", "-", "incompressible, no settlement"]]
        tables.append(table("Table 2: soil profile", ["layer", "depth", "unit weight", "notes"], soil))
        eq = pick(rng, 10, 40, 1) if not si else pick(rng, 40, 180, 5)
        tables.append(table("Table 1: column loads", ["load", "value", "use"], [
            ["D", f"{fmt(D)} {u['p']}", "service and factored"], ["L", f"{fmt(L)} {u['p']}", "service and factored"],
            ["E (frame)", f"±{fmt(eq)} {u['p']}", "not part of these gravity checks"]]))
        memo = memo.replace(f"Service column loads D = {fmt(D)} {u['p']}, L = {fmt(L)} {u['p']}. ", "Loads in Table 1. ")
        memo += f" Water table {fmt(dw)} {u['len']} below grade."
        deliverables.append(f"the primary consolidation settlement of the clay, in {'mm' if si else 'in'}")
        parts.append(num_part("settlement", sc, "mm" if si else "in"))
        work.update({"s0": s0, "dsig": dsig, "z": z})
        tables.sort(key=lambda t: t.split(":")[0])

    tables.insert(0, basis(rules))
    return {"question": packet("column footing F-1", memo, tables, deliverables), "parts": parts, "work": work}


# --- steel column, AISC 360-22 E3

STEEL_COLUMN_SOURCE = (
    "AISC 360-22 E3 flexural buckling, Commentary Table C-A-7.1 K values; ASCE 7-22 2.3.1 combinations and 4.7 live "
    "load reduction: https://cloud.aisc.org/biggie_bin/first-semester-design-examples-v160_compressed.pdf (Examples "
    "E.1A, E.1D), https://webstructural.com/steel-column-design-examples.html"
)
# AISC Manual Table 1-1: designation, lb/ft, A in^2, rx in, ry in
W_US = [
    ("W8x31", 31, 9.13, 3.47, 2.02), ("W8x40", 40, 11.7, 3.53, 2.04), ("W8x48", 48, 14.1, 3.61, 2.08),
    ("W10x33", 33, 9.71, 4.19, 1.94), ("W10x39", 39, 11.5, 4.27, 1.98), ("W10x45", 45, 13.3, 4.32, 2.01),
    ("W10x49", 49, 14.4, 4.35, 2.54), ("W10x54", 54, 15.8, 4.37, 2.56), ("W10x60", 60, 17.6, 4.39, 2.57),
    ("W10x68", 68, 20.0, 4.44, 2.59), ("W10x77", 77, 22.6, 4.49, 2.60), ("W10x88", 88, 26.0, 4.54, 2.63),
    ("W12x40", 40, 11.7, 5.13, 1.94), ("W12x50", 50, 14.6, 5.18, 1.96), ("W12x53", 53, 15.6, 5.23, 2.48),
    ("W12x58", 58, 17.0, 5.28, 2.51), ("W12x65", 65, 19.1, 5.28, 3.02), ("W12x72", 72, 21.1, 5.31, 3.04),
    ("W12x79", 79, 23.2, 5.34, 3.05), ("W12x87", 87, 25.6, 5.38, 3.07), ("W12x96", 96, 28.2, 5.44, 3.09),
    ("W12x106", 106, 31.2, 5.47, 3.11), ("W14x48", 48, 14.1, 5.85, 1.91), ("W14x61", 61, 17.9, 5.98, 2.45),
    ("W14x68", 68, 20.0, 6.01, 2.46), ("W14x74", 74, 21.8, 6.04, 2.48), ("W14x82", 82, 24.0, 6.05, 2.48),
    ("W14x90", 90, 26.5, 6.14, 3.70), ("W14x99", 99, 29.1, 6.17, 3.71), ("W14x109", 109, 32.0, 6.22, 3.73),
    ("W14x120", 120, 35.3, 6.24, 3.74), ("W14x132", 132, 38.8, 6.28, 3.76),
]
METRIC = {
    "W8x31": "W200x46", "W8x40": "W200x59", "W8x48": "W200x71", "W10x33": "W250x49", "W10x39": "W250x58",
    "W10x45": "W250x67", "W10x49": "W250x73", "W10x54": "W250x80", "W10x60": "W250x89", "W10x68": "W250x101",
    "W10x77": "W250x115", "W10x88": "W250x131", "W12x40": "W310x60", "W12x50": "W310x74", "W12x53": "W310x79",
    "W12x58": "W310x86", "W12x65": "W310x97", "W12x72": "W310x107", "W12x79": "W310x117", "W12x87": "W310x129",
    "W12x96": "W310x143", "W12x106": "W310x158", "W14x48": "W360x72", "W14x61": "W360x91", "W14x68": "W360x101",
    "W14x74": "W360x110", "W14x82": "W360x122", "W14x90": "W360x134", "W14x99": "W360x147", "W14x109": "W360x162",
    "W14x120": "W360x179", "W14x132": "W360x196",
}
# the same shapes in SI: kg/m, A mm^2, rx mm, ry mm
W_SI = [(METRIC[n], int(METRIC[n].split("x")[1]), round(a * 645.16, -1), round(rx * 25.4, 1), round(ry * 25.4, 1))
        for n, _, a, rx, ry in W_US]
# AISC 360-22 Commentary Table C-A-7.1, recommended design values
K_TABLE = [
    ("a", "fixed base, fixed top", 0.65), ("b", "fixed base, pinned top", 0.80),
    ("c", "fixed base, top fixed in rotation but free to sway", 1.2), ("d", "pinned base, pinned top", 1.0),
    ("e", "fixed base, free top", 2.1), ("f", "pinned base, top fixed in rotation but free to sway", 2.0),
]


def fcr(fy, e, slender):
    """AISC 360-22 E3-2 / E3-3 (Fn, called Fcr before 360-22), any consistent stress unit."""
    fe = math.pi**2 * e / slender**2
    if slender <= 4.71 * math.sqrt(e / fy):
        return 0.658 ** (fy / fe) * fy
    return 0.877 * fe


def column_phi_pn(area, rx, ry, klx, kly, fy, e):
    """phi Pn = 0.9 Fcr Ag on the larger slenderness; returns (phi Pn, governing KL/r)."""
    sl = max(klx / rx, kly / ry)
    return 0.9 * fcr(fy, e, sl) * area, sl


def reduced_live(l0, kll, at, si):
    """ASCE 7-22 4.7.2-4.7.3 for a member on two or more floors (floor 0.4 L0)."""
    lim_kat, lim_l0, k = (37.16, 4.79, 4.57) if si else (400, 100, 15)
    if l0 > lim_l0 or kll * at < lim_kat:
        return l0
    return max(l0 * (0.25 + k / math.sqrt(kll * at)), 0.4 * l0)


@task("steel_column_packet", "structural", STEEL_COLUMN_SOURCE, DIFFICULTIES)
def steel_column_packet(rng, diff):
    while True:
        out = _steel_column(rng, diff)
        if out:
            return out


def _steel_column(rng, diff):
    si = rng.random() < 0.5
    # a tall storey (lobby, plant hall) with a girt or strut bracing the weak axis at mid-height
    braced = diff in ("hard", "expert")
    if si:
        bay = (pick(rng, 6, 10, 0.5), pick(rng, 6, 10, 0.5))
        height = pick(rng, 6, 9.5, 0.1) if braced else pick(rng, 3.6, 5.0, 0.1)
        dead, live, roof_d, roof_l = pick(rng, 4, 6, 0.1), rng.choice([1.9, 2.4, 3.0, 3.8, 6.0]), pick(rng, 3, 4.5, 0.1), 1.0
        fy, e = 345, 200000
        shapes = W_SI
        u = {"len": "m", "area": "m^2", "q": "kPa", "p": "kN", "a": "mm^2", "r": "mm", "w": "kg/m"}
    else:
        bay = (pick(rng, 20, 34, 1), pick(rng, 20, 34, 1))
        height = pick(rng, 20, 32, 0.5) if braced else pick(rng, 12, 16, 0.5)
        dead, live, roof_d, roof_l = pick(rng, 80, 120, 5), rng.choice([40, 50, 65, 80, 125]), pick(rng, 60, 90, 5), 20
        fy, e = 50, 29000
        shapes = W_US
        u = {"len": "ft", "area": "ft^2", "q": "psf", "p": "kip", "a": "in^2", "r": "in", "w": "lb/ft"}
    trib = bay[0] * bay[1]
    floors = rng.randint(2, 6) if diff != "easy" else rng.randint(1, 4)
    roof = diff in ("hard", "expert")
    kq = 1 if si else 1 / 1000  # psf to ksf
    l_used = reduced_live(live, 4, trib * floors, si) if diff == "expert" else live
    D = (dead * floors + (roof_d if roof else 0)) * trib * kq
    L = l_used * floors * trib * kq
    Lr = roof_l * trib * kq if roof else 0.0
    pu = max(1.4 * D, 1.2 * D + 1.6 * L + 0.5 * Lr, 1.2 * D + 1.6 * Lr + 0.5 * L)

    if diff == "easy":
        cond = K_TABLE[3]
    else:
        cond = rng.choice([K_TABLE[1], K_TABLE[3], K_TABLE[3]])
    k = cond[2]
    span = height * (1000 if si else 12)
    klx = k * span
    kly = span / 2 if braced else klx
    limit = 4.71 * math.sqrt(e / fy)

    def strength(s):
        cap, sl = column_phi_pn(s[2], s[3], s[4], klx, kly, fy, e)
        return cap / 1000 if si else cap, sl  # N to kN; ksi times in^2 is already kip

    work = {"D": D, "L": L, "Lr": Lr, "live": l_used}
    if diff == "easy":
        s = rng.choice(shapes)
        cap, sl = strength(s)
        if sl > 200 or not clear_of(sl, [limit], 0.02):
            return None
        shown = [s]
    else:
        shown = sorted(rng.sample(shapes, 8), key=lambda x: x[1])
        if len({x[1] for x in shown}) < len(shown):
            return None
        caps = [strength(x) for x in shown]
        if any(sl > 200 for _, sl in caps):
            return None
        if not clear_of(pu, [c for c, _ in caps], 0.02) or not clear_of(limit, [sl for _, sl in caps], 0.02):
            return None
        ok = [x for x, (c, _) in zip(shown, caps) if c >= pu]
        if not ok:
            return None
        s = ok[0]
        cap, sl = strength(s)
        # a pick that is always the heaviest or lightest row teaches nothing
        if s is shown[0] and rng.random() < 0.6:
            return None
        work["pick"] = s[0]

    rules = [["loads", ("ASCE 7-22 2.3.1: the largest of 1.4D, 1.2D + 1.6L + 0.5Lr and 1.2D + 1.6Lr + 0.5L" if roof
                        else "ASCE 7-22 2.3.1: the larger of 1.4D and 1.2D + 1.6L") + "; column self-weight neglected"]]
    if diff == "expert":
        rules.append(["live load reduction", "ASCE 7-22 4.7: L = L0 (0.25 + " + ("4.57" if si else "15") + " / sqrt(KLL "
                      "AT)), KLL = 4 (interior column), AT = total tributary floor area supported, not below 0.4 L0; no "
                      "reduction when KLL AT < " + ("37.16 m^2" if si else "400 ft^2") + "; project rule: no reduction "
                      "either when L0 > " + ("4.79 kPa" if si else "100 psf") + " (4.7.3 would permit 20% for a "
                      "member carrying two or more floors); roof live not reduced"])
    rules.append(["effective length", "L = one storey height (the ground-storey column, braced at every floor); "
                  "K from Table 2 for the end condition" + (
        "; the weak axis is braced at mid-height, each half pinned-pinned (K = 1)" if braced else ", both axes")])
    rules.append(["strength", "AISC 360-22 E3: Fe = pi^2 E / (KL/r)^2 at the larger KL/r; Fcr = 0.658^(Fy/Fe) Fy when "
                              "KL/r <= 4.71 sqrt(E/Fy), else 0.877 Fe; phi Pn = 0.9 Fcr Ag; "
                              f"E = {fmt(e)} {'MPa' if si else 'ksi'}, Fy = {fmt(fy)} {'MPa' if si else 'ksi'}; "
                              "sections nonslender"])
    tables = [basis(rules),
              table("Table 2: effective length factors", ["case", "end conditions", "K"],
                    [[a, b, fmt(c)] for a, b, c in K_TABLE])]

    load_rows = [["Floor dead", f"{fmt(dead)} {u['q']}", f"each of {floors} floor{'s' if floors > 1 else ''}"],
                 ["Floor live", f"{fmt(live)} {u['q']}", "unreduced" + (", each floor" if floors > 1 else "")]]
    if roof:
        load_rows += [["Roof dead", f"{fmt(roof_d)} {u['q']}", "roof"], ["Roof live Lr", f"{fmt(roof_l)} {u['q']}", "roof"]]
    if diff == "expert":
        load_rows.append(["Elevator machine room", f"{fmt(pick(rng, 100, 150, 5) if not si else pick(rng, 5, 7, 0.5))} "
                          f"{u['q']}", "on columns C-4 and C-5, not this column"])
        load_rows.append(["Snow drift", f"{fmt(pick(rng, 30, 60, 1) if not si else pick(rng, 1.5, 3, 0.1))} {u['q']}",
                          "on the low roof, not over this column"])
        rng.shuffle(load_rows)
    tables.insert(1, table("Table 1: loads", ["load", "value", "where"], load_rows))
    tables.append(table("Table 3: W shapes", ["section", f"mass {u['w']}", f"A {u['a']}", f"rx {u['r']}", f"ry {u['r']}"],
                        [[x[0], fmt(x[1]), fmt(x[2]), fmt(x[3]), fmt(x[4])] for x in shown]))

    memo = (f"Interior column C-2 on a {fmt(bay[0])} × {fmt(bay[1])} {u['len']} grid, so its tributary area is one "
            f"bay. It carries {floors} floor{'s' if floors > 1 else ''}" + (" and the roof" if roof else "") +
            f". Storey height {fmt(height)} {u['len']}" + (" (double-height lobby)" if braced else "") +
            f", end condition case {cond[0]} of Table 2.")
    deliverables = [f"the factored axial load Pu, in {u['p']}"]
    parts = [num_part("Pu", pu, u["p"])]
    if diff == "easy":
        memo += f" Check a {s[0]} (Table 3), unbraced over the full storey height about both axes."
        deliverables.append(f"phi Pn of the {s[0]}, in {u['p']}")
        parts.append(num_part("phi Pn", cap, u["p"]))
    else:
        memo += " Pick the lightest section in Table 3 with phi Pn >= Pu."
        if diff == "expert":
            deliverables.insert(0, f"the design floor live load after reduction, in {u['q']}")
            parts.insert(0, num_part("reduced live", l_used, u["q"]))
        deliverables.append("the lightest adequate section (give its designation)")
        parts.append(pick_part("section", s[0]))
        if diff in ("hard", "expert"):
            deliverables.append("the governing KL/r of that section")
            parts.append(num_part("KL/r", sl, "-"))
        deliverables.append(f"phi Pn of that section, in {u['p']}")
        parts.append(num_part("phi Pn", cap, u["p"]))
    work.update({"klr": sl, "phi_pn": cap})
    return {"question": packet("steel column C-2", memo, tables, deliverables), "parts": parts, "work": work}
