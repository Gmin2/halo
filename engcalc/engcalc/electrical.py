"""DC resistive networks by nodal analysis, and three-phase power factor correction."""

import math
from fractions import Fraction

from .core import fmt, pick, task

CIRCUIT_SOURCE = (
    "Ohm's law and Kirchhoff's current law, nodal analysis: "
    "https://en.wikipedia.org/wiki/Nodal_analysis, "
    "OpenStax University Physics Vol. 2, ch. 10 (Kirchhoff's rules)"
)
PF_SOURCE = (
    "Three-phase power P = sqrt(3) V_L I_L cos(phi), capacitor sizing Qc = P (tan phi1 - tan phi2), "
    "per-phase capacitance from Q = V^2 omega C: https://en.wikipedia.org/wiki/Power_factor, "
    "Schneider Electric Electrical Installation Guide (public wiki), chapter Power factor correction"
)

E_SERIES = [100, 150, 220, 330, 470, 560, 680, 820, 1000, 1200, 1500, 2200, 2700, 3300, 4700, 5600, 6800, 8200, 10000]


def upper_first(s):
    return s[:1].upper() + s[1:]


def ohms(r):
    return f"{fmt(r / 1000)} kΩ" if r >= 1000 else f"{r} Ω"


def solve(a, b):
    """Gaussian elimination over Fractions; a is square and nonsingular."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def node_voltages(nodes, fixed, resistors, injections):
    """Exact node voltages. fixed: {node: volts}, resistors: [(p, q, ohms)], injections: {node: amps into node}."""
    free = [n for n in nodes if n not in fixed]
    ix = {n: i for i, n in enumerate(free)}
    g = [[Fraction(0)] * len(free) for _ in free]
    rhs = [Fraction(injections.get(n, 0)) for n in free]
    for p, q, r in resistors:
        y = Fraction(1, r)
        for u, v in ((p, q), (q, p)):
            if u in ix:
                g[ix[u]][ix[u]] += y
                if v in ix:
                    g[ix[u]][ix[v]] -= y
                else:
                    rhs[ix[u]] += y * fixed[v]
    sol = solve(g, rhs) if free else []
    volts = dict(fixed)
    volts.update({n: sol[ix[n]] for n in free})
    return volts


def random_network(rng, n_free, n_extra):
    names = ["A"] + [chr(ord("B") + i) for i in range(n_free)]
    nodes = names + ["G"]
    order = nodes[:]
    rng.shuffle(order)
    edges = set()
    for i in range(1, len(order)):
        u, v = order[i], rng.choice(order[:i])
        edges.add(frozenset((u, v)))
    pairs = [frozenset((u, v)) for i, u in enumerate(nodes) for v in nodes[i + 1 :]]
    pairs = [p for p in pairs if p not in edges and p != frozenset(("A", "G"))]
    rng.shuffle(pairs)
    edges.update(pairs[:n_extra])
    edges.discard(frozenset(("A", "G")))
    return nodes, sorted((tuple(sorted(e, key=nodes.index)) for e in edges), key=lambda e: (nodes.index(e[0]), nodes.index(e[1])))


@task("dc_circuit", "electrical", CIRCUIT_SOURCE)
def dc_circuit(rng, diff):
    n_free, n_extra = {"easy": (2, 2), "medium": (3, 2), "hard": (4, 2)}[diff]
    while True:
        nodes, edges = random_network(rng, n_free, n_extra)
        rng.shuffle(edges)
        resistors = [(p, q, rng.choice(E_SERIES)) for p, q in edges]
        v1 = pick(rng, 3, 48, 0.5)
        fixed = {"G": Fraction(0), "A": Fraction(v1)}
        inject = {}
        lines = [f"an ideal {fmt(v1)} V DC source holds node A at +{fmt(v1)} V with respect to G"]
        if diff == "hard":
            other = rng.choice([n for n in nodes if n not in ("A", "G")])
            if rng.random() < 0.5:
                v2 = rng.choice([-1, 1]) * pick(rng, 3, 15, 1)
                fixed[other] = Fraction(v2)
                lines.append(f"a second ideal source holds node {other} at {fmt(v2)} V with respect to G")
            else:
                i2 = pick(rng, 1, 20, 1)
                inject[other] = Fraction(i2, 1000)
                lines.append(f"an ideal {fmt(i2)} mA current source drives current from G into node {other}")
        resistors = [r for r in resistors if not (r[0] in fixed and r[1] in fixed)]
        if not resistors:
            continue
        # every source node must feed at least one resistor, or the source is just decoration
        if any(n != "G" and not any(n in (r[0], r[1]) for r in resistors) for n in fixed):
            continue
        try:
            volts = node_voltages(nodes, fixed, resistors, inject)
        except StopIteration:
            continue
        # a current source pushing a node far past every supply makes a silly circuit
        vmax = max(abs(v) for v in fixed.values())
        if any(abs(v) > 2 * vmax for v in volts.values()):
            continue
        cands = [k for k, (p, q, _) in enumerate(resistors) if p not in fixed or q not in fixed]
        if not cands:
            continue
        k = rng.choice(cands)
        p, q, r = resistors[k]
        cur = (volts[p] - volts[q]) / r
        # the asked resistor needs a real voltage across it (at least 2% of the supply) and at least 0.1 mA, or the
        # answer hangs on the fifth figure of two nearly equal node voltages
        if abs(cur) < Fraction(1, 10000) or abs(volts[p] - volts[q]) < vmax / 50:
            continue
        desc = "; ".join(f"R{i + 1} = {ohms(rr)} between {pp} and {qq}" for i, (pp, qq, rr) in enumerate(resistors))
        free_nodes = [n for n in nodes if n not in fixed]
        q_text = (
            f"A DC resistive circuit has nodes {', '.join(n for n in nodes if n != 'G')} and a ground reference "
            f"node G at 0 V. {upper_first('; '.join(lines))}. The resistors are: {desc}. "
            "There are no other connections."
        )
        kind = rng.choice(["current", "voltage", "power"])
        if kind == "voltage" and free_nodes:
            n = rng.choice(free_nodes)
            ans = float(volts[n])
            if abs(ans) < 0.1:
                continue
            return {"question": q_text + f" What is the voltage at node {n} with respect to G?", "answer": ans, "unit": "V"}
        if kind == "power":
            ans = float(cur * cur * r * 1000)
            if ans < 0.1:
                continue
            return {"question": q_text + f" How much power is dissipated in R{k + 1}?", "answer": ans, "unit": "mW"}
        ans = float(cur * 1000)
        return {
            "question": q_text + f" What is the current through R{k + 1}, taken as positive when it flows from "
            f"{p} to {q} (negative if it flows from {q} to {p})?",
            "answer": ans,
            "unit": "mA",
        }


@task("pf_correction", "electrical", PF_SOURCE)
def pf_correction(rng, diff):
    vl, f = rng.choice([(400, 50), (415, 50), (380, 50), (480, 60), (208, 60), (690, 50)])
    pf1 = pick(rng, 0.6, 0.88, 0.005)
    pf2 = pick(rng, 0.92, 0.98, 0.01)
    pmax = {208: 75, 380: 500, 400: 500, 415: 500, 480: 600, 690: 1200}[vl]
    p = pick(rng, 15, pmax, 0.5)
    if diff == "easy":
        i = p * 1e3 / (math.sqrt(3) * vl * pf1)
        q = (
            f"A balanced three-phase load draws {fmt(p)} kW from a {vl} V (line-to-line), {f} Hz supply at a "
            f"power factor of {fmt(pf1)} lagging. What is the line current?"
        )
        return {"question": q, "answer": i, "unit": "A"}
    qc = p * (math.tan(math.acos(pf1)) - math.tan(math.acos(pf2)))
    if diff == "medium":
        if rng.random() < 0.7:
            q = (
                f"A plant has a balanced three-phase load of {fmt(p)} kW at a power factor of {fmt(pf1)} lagging, "
                f"supplied at {vl} V, {f} Hz. What reactive power rating of capacitor bank is needed to raise the "
                f"power factor to {fmt(pf2)} lagging, with the real power unchanged?"
            )
            return {"question": q, "answer": qc, "unit": "kvar"}
        i1 = p * 1e3 / (math.sqrt(3) * vl * pf1)
        i2 = p * 1e3 / (math.sqrt(3) * vl * pf2)
        q = (
            f"A balanced three-phase load of {fmt(p)} kW runs at {fmt(pf1)} lagging power factor from a {vl} V "
            f"(line-to-line) supply. Capacitors raise the power factor to {fmt(pf2)} lagging with the real power "
            "unchanged. By how much does the line current fall?"
        )
        return {"question": q, "answer": i1 - i2, "unit": "A"}
    # low voltage motors stop at a few hundred hp; bigger ones go to medium voltage
    hp = pick(rng, 20, {208: 60, 380: 350, 400: 350, 415: 350, 480: 450, 690: 700}[vl], 5)
    # full-load efficiency and pf rise with size (about 91% / 0.80 at 20 hp, 95.5% / 0.88 at 300 hp and up)
    size = min(1.0, math.log(hp / 20) / math.log(15))
    eff = round(0.91 + 0.045 * size + rng.uniform(-0.008, 0.008), 3)
    pf1 = round(0.80 + 0.08 * size + rng.uniform(-0.03, 0.03), 3)
    # NEC 460.7: capacitors at the motor terminals must not push it past its no-load magnetizing kvar, so the
    # target stays at or under 0.95
    pf2 = pick(rng, 0.90, 0.95, 0.01)
    p = hp * 0.7457 / eff
    qc = p * (math.tan(math.acos(pf1)) - math.tan(math.acos(pf2)))
    w = 2 * math.pi * f
    conn = rng.choice(["delta", "star"])
    c = qc * 1e3 / (3 * w * vl * vl) if conn == "delta" else qc * 1e3 / (w * vl * vl)
    q = (
        f"A three-phase induction motor delivers {fmt(hp)} hp (1 hp = 745.7 W) at the shaft with an efficiency of "
        f"{fmt(round(eff * 100, 1))}% and a power factor of {fmt(pf1)} lagging, from a {vl} V (line-to-line), {f} Hz supply. "
        f"A {conn}-connected bank of three equal capacitors is added at the motor terminals to raise the power "
        f"factor to {fmt(pf2)} lagging. What capacitance is needed in each phase of the bank?"
    )
    return {"question": q, "answer": c * 1e6, "unit": "μF", "work": {"P_in_kW": p, "Qc_kvar": qc}}
