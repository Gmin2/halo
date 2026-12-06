"""Open channel flow by Manning's equation and Rankine active earth pressure on retaining walls."""

import math

from .core import fmt, pick, task

MANNING_SOURCE = (
    "Manning's equation Q = (k/n) A R^(2/3) S^(1/2), k = 1 (SI) or 1.486 (US): "
    "https://en.wikipedia.org/wiki/Manning_formula, FHWA HDS-4 Introduction to Highway Hydraulics"
)
RANKINE_SOURCE = (
    "Rankine active earth pressure Ka = (1 - sin phi)/(1 + sin phi) on a smooth vertical wall, effective stress "
    "below the water table plus hydrostatic water pressure: https://en.wikipedia.org/wiki/Lateral_earth_pressure, "
    "Craig's Soil Mechanics, lateral earth pressure chapter"
)
GAMMA_W = 9.81


def trap_flow(b, y, z, n, s, k=1.0):
    a = (b + z * y) * y
    p = b + 2 * y * math.sqrt(1 + z * z)
    return k / n * a * (a / p) ** (2 / 3) * math.sqrt(s)


def normal_depth(q, b, z, n, s):
    lo, hi = 1e-6, 1.0
    while trap_flow(b, hi, z, n, s) < q:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if trap_flow(b, mid, z, n, s) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def slope_text(rng, s):
    # a decimal only when it is short (1 in 250 is 0.004, 1 in 300 would print 0.003333333333)
    if rng.random() < 0.5 and len(fmt(s)) <= 7:
        return fmt(s)
    return f"1 in {fmt(round(1 / s))}"


@task("manning", "civil", MANNING_SOURCE)
def manning(rng, diff):
    n = rng.choice([0.011, 0.012, 0.013, 0.014, 0.015, 0.017, 0.020, 0.022, 0.025, 0.030, 0.035])
    inv = rng.choice([200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 2500])
    s = 1 / inv
    st = slope_text(rng, s)
    if diff == "easy":
        b = pick(rng, 0.5, 5, 0.05)
        y = pick(rng, 0.2, 2, 0.01)
        q = (
            f"A long rectangular channel {fmt(b)} m wide carries uniform flow at a depth of {fmt(y)} m. "
            f"Manning's n = {fmt(n)} and the bed slope is {st}. Using Manning's equation in SI units, "
            "what is the discharge?"
        )
        return {"question": q, "answer": trap_flow(b, y, 0, n, s), "unit": "m^3/s"}
    if diff == "medium":
        b = pick(rng, 0.5, 6, 0.1)
        y = pick(rng, 0.3, 2.5, 0.05)
        z = rng.choice([0.5, 1, 1.5, 2, 2.5, 3])
        base = (
            f"A trapezoidal channel has a bottom width of {fmt(b)} m and side slopes of {fmt(z)} horizontal to 1 "
            f"vertical. It carries uniform flow at a depth of {fmt(y)} m. Manning's n = {fmt(n)}, bed slope {st}."
        )
        qq = trap_flow(b, y, z, n, s)
        if rng.random() < 0.6:
            return {"question": base + " Using Manning's equation (SI), what is the discharge?", "answer": qq, "unit": "m^3/s"}
        v = qq / ((b + z * y) * y)
        return {"question": base + " Using Manning's equation (SI), what is the mean flow velocity?", "answer": v, "unit": "m/s"}
    if rng.random() < 0.7:
        b = pick(rng, 0.5, 6, 0.1)
        z = rng.choice([0, 0, 1, 1.5, 2, 3])
        y_true = pick(rng, 0.3, 2.5, 0.01)
        qq = round(trap_flow(b, y_true, z, n, s), 2)
        if qq <= 0.05:
            qq = 0.05
        shape = (
            f"a rectangular channel {fmt(b)} m wide"
            if z == 0
            else f"a trapezoidal channel with a {fmt(b)} m bottom width and side slopes of {fmt(z)} H : 1 V"
        )
        q = (
            f"A discharge of {fmt(qq)} m^3/s flows uniformly in {shape}. Manning's n = {fmt(n)} and the bed slope "
            f"is {st}. What is the normal depth of flow?"
        )
        return {"question": q, "answer": normal_depth(qq, b, z, n, s), "unit": "m"}
    b = pick(rng, 2, 20, 0.5)
    y = pick(rng, 0.5, 6, 0.1)
    z = rng.choice([0, 1, 1.5, 2])
    shape = "rectangular" if z == 0 else f"trapezoidal (side slopes {fmt(z)} H : 1 V)"
    lining = "concrete" if n <= 0.017 else "earth" if n <= 0.025 else "grass-lined"
    q = (
        f"A {shape} {lining} channel with a bottom width of {fmt(b)} ft carries uniform flow {fmt(y)} ft deep. "
        f"Manning's n = {fmt(n)}, bed slope {st}. Using Manning's equation in US customary units, "
        "what is the discharge?"
    )
    return {"question": q, "answer": trap_flow(b, y, z, n, s, 1.486), "unit": "ft^3/s"}


def ka(phi_deg):
    s = math.sin(math.radians(phi_deg))
    return (1 - s) / (1 + s)


def wall_profile(h, gamma, phi, q=0.0, d=None, gamma_sat=None):
    """Horizontal pressure (kPa) at depth z: Rankine active on effective stress plus water below depth d."""
    k = ka(phi)

    def p(z):
        if d is None or z <= d:
            return k * (q + gamma * z)
        return k * (q + gamma * d + (gamma_sat - GAMMA_W) * (z - d)) + GAMMA_W * (z - d)

    return p


def force_and_moment(h, p, breaks):
    """Resultant (kN/m) and moment about the base (kN m/m). Simpson is exact on each linear piece."""
    pts = sorted({0.0, h, *[x for x in breaks if 0 < x < h]})
    f = m = 0.0
    for z0, z1 in zip(pts, pts[1:]):
        zm = (z0 + z1) / 2
        dz = z1 - z0
        f += dz / 6 * (p(z0) + 4 * p(zm) + p(z1))
        m += dz / 6 * (p(z0) * (h - z0) + 4 * p(zm) * (h - zm) + p(z1) * (h - z1))
    return f, m


@task("retaining_wall", "civil", RANKINE_SOURCE)
def retaining_wall(rng, diff):
    h = pick(rng, 2, 8, 0.1)
    gamma = pick(rng, 15.5, 21, 0.1)
    phi = pick(rng, 25, 40, 0.5)
    wall = (
        f"A vertical retaining wall with a smooth back retains {fmt(h)} m of level, cohesionless backfill "
        f"(unit weight {fmt(gamma)} kN/m^3, friction angle {fmt(phi)}°). Use Rankine active earth pressure"
    )
    if diff == "easy":
        p = wall_profile(h, gamma, phi)
        if rng.random() < 0.3:
            q = wall + ". The backfill is dry. What is the active earth pressure acting on the wall at its base?"
            return {"question": q, "answer": p(h), "unit": "kPa", "work": {"Ka": ka(phi)}}
        f, _ = force_and_moment(h, p, [])
        q = wall + ". The backfill is dry. What is the total active thrust per metre run of wall?"
        return {"question": q, "answer": f, "unit": "kN/m", "work": {"Ka": ka(phi)}}
    if diff == "medium":
        sur = pick(rng, 5, 30, 1)
        p = wall_profile(h, gamma, phi, sur)
        f, m = force_and_moment(h, p, [])
        base = wall + f". The backfill is dry and carries a uniform surcharge of {fmt(sur)} kPa on its surface."
        kind = rng.choice(["force", "height", "moment"])
        if kind == "force":
            return {"question": base + " What is the total active thrust per metre run?", "answer": f, "unit": "kN/m"}
        if kind == "height":
            return {
                "question": base + " At what height above the base of the wall does the resultant active thrust act?",
                "answer": m / f,
                "unit": "m",
            }
        return {
            "question": base + " What is the overturning moment of the active thrust about the base of the wall, per metre run?",
            "answer": m,
            "unit": "kN·m/m",
        }
    d = pick(rng, 0.5, h - 1, 0.5)
    # dry soil 15.5 to 19 kN/m^3; filling a porosity of 0.25 to 0.45 with water gives the saturated weight
    gamma = pick(rng, 15.5, 19, 0.1)
    gsat = round(gamma + pick(rng, 0.25, 0.45, 0.01) * GAMMA_W, 1)
    wall = (
        f"A vertical retaining wall with a smooth back retains {fmt(h)} m of level, cohesionless backfill "
        f"(dry unit weight {fmt(gamma)} kN/m^3, friction angle {fmt(phi)}°). Use Rankine active earth pressure"
    )
    sur = rng.choice([0, 0, pick(rng, 5, 25, 1)])
    p = wall_profile(h, gamma, phi, sur, d, gsat)
    f, m = force_and_moment(h, p, [d])
    extra = f" The surface carries a uniform surcharge of {fmt(sur)} kPa." if sur else ""
    base = wall + (
        f". The water table is {fmt(d)} m below the top of the backfill; below it the saturated unit weight is "
        f"{fmt(gsat)} kN/m^3, and above it the soil is dry.{extra} Take the unit weight of water as 9.81 kN/m^3 "
        "and include the water pressure. No drainage."
    )
    if rng.random() < 0.6:
        return {
            "question": base + " What is the total horizontal force (soil plus water) on the wall per metre run?",
            "answer": f,
            "unit": "kN/m",
        }
    return {
        "question": base + " What is the total overturning moment about the base of the wall from soil and water pressure, per metre run?",
        "answer": m,
        "unit": "kN·m/m",
    }
