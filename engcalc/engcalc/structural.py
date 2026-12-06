"""Simply supported beams and Euler column buckling."""

import math

from .core import fmt, pick, task

BEAM_SOURCE = (
    "Euler-Bernoulli beam theory, standard simply supported and cantilever beam cases: "
    "https://en.wikipedia.org/wiki/Deflection_(engineering), "
    "MIT OCW 2.001 / Gere & Goodno beam deflection tables"
)
COLUMN_SOURCE = (
    "Euler critical load P = pi^2 E I / (K L)^2 with ideal effective length factors: "
    "https://en.wikipedia.org/wiki/Euler%27s_critical_load, "
    "https://en.wikipedia.org/wiki/Buckling"
)


def beam_moment_max(L, w, P, a):
    """Max sagging moment (kN m) of a simply supported span L (m), udl w (kN/m), point load P (kN) at a (m)."""
    ra = w * L / 2 + P * (L - a) / L

    def m(x):
        return ra * x - w * x * x / 2 - (P * (x - a) if x > a else 0.0)

    xs = [a]
    if w > 0:
        for x in (ra / w, (ra - P) / w):
            if 0 <= x <= L:
                xs.append(x)
    return max(m(x) for x in xs)


def point_load_mid_deflection(P, a, L, E, I):
    a = min(a, L - a)
    return P * a * (3 * L * L - 4 * a * a) / (48 * E * I)


@task("beam", "structural", BEAM_SOURCE)
def beam(rng, diff):
    L = pick(rng, 3, 9, 0.1)
    if diff == "easy":
        cant = rng.random() < 0.4
        if cant:
            L = pick(rng, 1, 4, 0.05)
        w = pick(rng, 2, 40, 0.5)
        load = f"a uniformly distributed load of {fmt(w)} kN/m over its full length (self weight included)"
        kind = "a cantilever" if cant else "a simply supported beam"
        where = "at the free end" if cant else "at midspan"
        if rng.random() < 0.5:
            M = w * L * L / (2 if cant else 8)
            q = f"{kind.capitalize()} of span {fmt(L)} m carries {load}. What is the maximum bending moment?"
            return {"question": q, "answer": M, "unit": "kN·m", "work": {"M_max": M}}
        E = rng.choice([200, 205, 210])
        while True:
            I = pick(rng, 20, 600, 1)
            d = (w * L**4 / (8 * E * I) if cant else 5 * w * L**4 / (384 * E * I)) * 1e3
            # a real beam sits between about span/2000 and span/180 (cantilevers count twice the span)
            span = 2 * L if cant else L
            if span * 1e3 / 2000 <= d <= span * 1e3 / 180:
                break
            w = pick(rng, 2, 40, 0.5)
        load = f"a uniformly distributed load of {fmt(w)} kN/m over its full length (self weight included)"
        q = (
            f"{kind.capitalize()} in steel, of span {fmt(L)} m, carries {load}. "
            f"E = {E} GPa and the second moment of area is I = {fmt(I)} × 10^6 mm^4. "
            f"What is the deflection {where}?"
        )
        return {"question": q, "answer": d, "unit": "mm", "work": {"delta": d}}

    if diff == "medium":
        P = pick(rng, 10, 150, 1)
        a = pick(rng, 0.5, L - 0.5, 0.05)
        while abs(a - L / 2) < 0.2:
            a = pick(rng, 0.5, L - 0.5, 0.05)
        b = L - a
        kind = rng.choice(["moment", "reaction", "deflection"])
        base = (
            f"A simply supported beam of span {fmt(L)} m carries a single point load of {fmt(P)} kN "
            f"located {fmt(a)} m from the left support. Ignore self weight."
        )
        if kind == "moment":
            M = P * a * b / L
            return {"question": base + " What is the maximum bending moment?", "answer": M, "unit": "kN·m"}
        if kind == "reaction":
            R = P * a / L
            return {"question": base + " What is the vertical reaction at the right support?", "answer": R, "unit": "kN"}
        while True:
            bw = rng.choice([150, 200, 250, 300])
            h = pick(rng, 300, 700, 25)
            # glulam bending stress stays under about 24 MPa
            if P * a * b / L * 1e6 / (bw * h * h / 6) <= 24:
                break
        E = pick(rng, 10, 14, 0.5)
        I = bw * h**3 / 12
        d = P * 1e3 * (a * 1e3) ** 2 * (b * 1e3) ** 2 / (3 * E * 1e3 * I * L * 1e3)
        q = base.replace("simply supported beam", "simply supported glulam timber beam") + (
            f" The section is a solid rectangle {bw} mm wide and {fmt(h)} mm deep, E = {fmt(E)} GPa. "
            "Use simple bending theory and ignore shear deformation. What is the deflection directly under the load?"
        )
        return {"question": q, "answer": d, "unit": "mm", "work": {"I_mm4": I}}

    a = pick(rng, 0.5, L - 0.5, 0.05)
    E = rng.choice([200, 205, 210])
    while True:
        w = pick(rng, 5, 30, 1)
        P = pick(rng, 20, 120, 5)
        I_cm4 = pick(rng, 5000, 60000, 100)
        I = I_cm4 * 1e4
        d_mid = 5 * w * (L * 1e3) ** 4 / (384 * E * 1e3 * I) + point_load_mid_deflection(
            P * 1e3, a * 1e3, L * 1e3, E * 1e3, I
        )
        # in service a steel floor beam deflects between about span/1500 and span/250
        if L * 1e3 / 1500 <= d_mid <= L * 1e3 / 250:
            break
    base = (
        f"A simply supported steel beam spans {fmt(L)} m. It carries a uniformly distributed load of {fmt(w)} kN/m "
        f"over the whole span (self weight included) plus a point load of {fmt(P)} kN located {fmt(a)} m from the left support. "
        f"E = {E} GPa, I = {fmt(I_cm4)} cm^4."
    )
    kind = rng.choice(["moment", "deflection", "max_deflection_point"])
    if kind == "moment":
        M = beam_moment_max(L, w, P, a)
        return {"question": base + " What is the maximum bending moment in the beam?", "answer": M, "unit": "kN·m"}
    if kind == "deflection":
        d = (5 * w * (L * 1e3) ** 4 / (384 * E * 1e3 * I)) + point_load_mid_deflection(
            P * 1e3, a * 1e3, L * 1e3, E * 1e3, I
        )
        return {
            "question": base + " What is the deflection at midspan?",
            "answer": d,
            "unit": "mm",
            "work": {"I_mm4": I},
        }
    # point load only, max deflection anywhere along the span
    b = min(a, L - a)
    if abs(b - L / 2) < 1e-9:
        b = L / 2
    q = (
        f"A simply supported steel beam spans {fmt(L)} m and carries only a point load of {fmt(P)} kN located "
        f"{fmt(a)} m from the left support (ignore self weight). E = {E} GPa, I = {fmt(I_cm4)} cm^4. "
        "What is the maximum deflection anywhere along the beam?"
    )
    Lm, bm = L * 1e3, b * 1e3
    d = P * 1e3 * bm * (Lm * Lm - bm * bm) ** 1.5 / (9 * math.sqrt(3) * E * 1e3 * I * Lm)
    return {"question": q, "answer": d, "unit": "mm"}


ENDS = {
    "pinned at both ends": 1.0,
    "fixed at the base and free at the top": 2.0,
    "fixed at both ends": 0.5,
}


@task("column", "structural", COLUMN_SOURCE)
def column(rng, diff):
    note = "Assume elastic (Euler) buckling and use the ideal theoretical effective length factor."
    while True:
        E, fy, mat = rng.choice([(200, 250, "steel"), (210, 355, "steel"), (70, 240, "aluminium")])
        L = pick(rng, 1.5, 8, 0.05)
        if diff == "easy":
            d = pick(rng, 20, 80, 1)
            K = 1.0
            A = math.pi * d * d / 4
            I = math.pi * d**4 / 64
            P = math.pi**2 * E * 1e3 * I / (L * 1e3) ** 2 / 1e3
            q = (
                f"A solid circular {mat} rod of diameter {fmt(d)} mm and length {fmt(L)} m is used as a column "
                f"pinned at both ends. E = {E} GPa. {note} What is the critical buckling load?"
            )
            out = {"question": q, "answer": P, "unit": "kN", "work": {"I_mm4": I}}
        elif diff == "medium":
            b = pick(rng, 30, 150, 1)
            h = pick(rng, b + 10, 2.5 * b, 1)
            end = rng.choice(list(ENDS))
            K = ENDS[end]
            A = b * h
            I = h * b**3 / 12
            P = math.pi**2 * E * 1e3 * I / (K * L * 1e3) ** 2 / 1e3
            q = (
                f"{'An' if mat[0] in 'aeiou' else 'A'} {mat} column has a solid rectangular cross-section {fmt(b)} mm × {fmt(h)} mm and a length of "
                f"{fmt(L)} m. It is {end}, with the same end conditions about both axes. E = {E} GPa. {note} "
                "What is the critical buckling load?"
            )
            out = {"question": q, "answer": P, "unit": "kN", "work": {"K": K, "I_min_mm4": I}}
        else:
            do = pick(rng, 60, 300, 5)
            t = pick(rng, max(3, do / 50), min(16, do / 8), 0.5)
            di = do - 2 * t
            end = rng.choice(list(ENDS))
            K = ENDS[end]
            A = math.pi * (do * do - di * di) / 4
            I = math.pi * (do**4 - di**4) / 64
            P = math.pi**2 * E * 1e3 * I / (K * L * 1e3) ** 2 / 1e3
            fs = rng.choice([2, 2.5, 3])
            tube = (
                f"{'An' if mat[0] in 'aeiou' else 'A'} {mat} circular hollow tube with outside diameter {fmt(do)} mm and wall thickness {fmt(t)} mm "
                f"is used as a column, {end}. E = {E} GPa. {note}"
            )
            kind = rng.choice(["allowable", "stress", "length"])
            if kind == "allowable":
                q = tube + (
                    f" The column is {fmt(L)} m long. With a factor of safety of {fmt(fs)} against buckling, "
                    "what is the allowable axial load?"
                )
                out = {"question": q, "answer": P / fs, "unit": "kN", "work": {"P_cr": P}}
            elif kind == "stress":
                q = tube + f" The column is {fmt(L)} m long. What is the axial stress in the tube at the critical buckling load?"
                out = {"question": q, "answer": P * 1e3 / A, "unit": "MPa", "work": {"P_cr": P}}
            else:
                load = pick(rng, 0.15, 0.6, 0.01) * P / fs
                load = round(load, 0) if load > 20 else round(load, 1)
                if load <= 0:
                    continue
                Lmax = math.pi * math.sqrt(E * 1e3 * I / (fs * load * 1e3)) / K / 1e3
                L = Lmax
                q = tube + (
                    f" It must carry an axial load of {fmt(load)} kN with a factor of safety of {fmt(fs)} against "
                    "buckling. What is the greatest length the column can have?"
                )
                out = {"question": q, "answer": Lmax, "unit": "m"}
                P = fs * load
        # keep only real elastic buckling: critical stress under half of yield (past the Johnson transition) and
        # slenderness KL/r at most 200, the usual limit for compression members
        slender = K * L * 1e3 / math.sqrt(I / A)
        if P * 1e3 / A < 0.5 * fy and slender <= 200 and 1 <= L <= 15:
            return out
