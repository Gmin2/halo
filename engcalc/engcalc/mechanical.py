"""Power transmission shafts in torsion and steady conduction through composite walls."""

import math

from .core import fmt, pick, task

SHAFT_SOURCE = (
    "Torsion of circular shafts: T = P / omega, tau = T r / J, theta = T L / (G J): "
    "https://en.wikipedia.org/wiki/Torsion_(mechanics), MIT OCW 2.001 Mechanics and Materials I"
)
WALL_SOURCE = (
    "1-D steady conduction with series thermal resistances L/k and 1/h: "
    "https://en.wikipedia.org/wiki/Thermal_resistance, Lienhard & Lienhard, A Heat Transfer Textbook "
    "(free, ahtt.mit.edu), ch. 2"
)

# name, k (W/m K), thickness range and step (mm)
MATERIALS = [
    ("common brick", 0.72, 100, 230, 5),
    ("dense concrete", 1.4, 100, 300, 10),
    ("lightweight concrete block", 0.35, 100, 250, 10),
    ("mineral wool insulation", 0.04, 25, 200, 5),
    ("expanded polystyrene", 0.035, 25, 150, 5),
    ("polyurethane foam", 0.025, 20, 120, 5),
    ("gypsum plasterboard", 0.17, 10, 25, 0.5),
    ("plywood", 0.12, 9, 25, 1),
    ("cement plaster", 0.72, 10, 25, 1),
    ("engineering brick", 1.0, 100, 230, 5),
    ("cork board", 0.043, 20, 100, 5),
]


def torque_nm(p_kw, rpm):
    return p_kw * 1e3 / (2 * math.pi * rpm / 60)


@task("shaft", "mechanical", SHAFT_SOURCE)
def shaft(rng, diff):
    p = pick(rng, 2, 300, 0.5)
    rpm = pick(rng, 200, 3600, 10)
    t = torque_nm(p, rpm)
    drive = f"A solid steel shaft transmits {fmt(p)} kW at {fmt(rpm)} rev/min"
    if diff == "easy":
        d = max(10, 5 * round((16 * t * 1e3 / (math.pi * pick(rng, 15, 90, 1))) ** (1 / 3) / 5))
        tau = 16 * t * 1e3 / (math.pi * d**3)
        q = drive + f". Its diameter is {fmt(d)} mm. What is the maximum shear stress in the shaft due to torsion?"
        return {"question": q, "answer": tau, "unit": "MPa", "work": {"T_Nm": t}}
    if diff == "medium":
        if rng.random() < 0.5:
            ta = pick(rng, 30, 90, 5)
            d = (16 * t * 1e3 / (math.pi * ta)) ** (1 / 3)
            q = drive + (
                f". The allowable shear stress is {fmt(ta)} MPa. What is the minimum shaft diameter? "
                "Do not round up to a standard size."
            )
            return {"question": q, "answer": d, "unit": "mm"}
        d = max(10, 5 * round((16 * t * 1e3 / (math.pi * pick(rng, 15, 70, 1))) ** (1 / 3) / 5))
        length = pick(rng, 0.5, 4, 0.1)
        g = rng.choice([77, 79, 80, 81])
        j = math.pi * d**4 / 32
        theta = t * 1e3 * length * 1e3 / (g * 1e3 * j)
        q = drive + (
            f". It is {fmt(d)} mm in diameter and {fmt(length)} m long between the driving and driven ends, with "
            f"G = {g} GPa. What is the angle of twist over that length?"
        )
        return {"question": q, "answer": math.degrees(theta), "unit": "degrees"}
    hp_input = rng.random() < 0.4
    if hp_input:
        hp = pick(rng, 5, 400, 5)
        p = hp * 0.7457
        t = torque_nm(p, rpm)
        power = f"{fmt(hp)} hp (1 hp = 745.7 W)"
    else:
        power = f"{fmt(p)} kW"
    k = rng.choice([0.5, 0.6, 0.65, 0.7, 0.75, 0.8])
    ta = pick(rng, 30, 90, 5)
    tw = rng.choice([0.25, 0.3, 0.5, 0.75, 1.0])
    g = rng.choice([77, 79, 80, 81])
    d_stress = (16 * t * 1e3 / (math.pi * ta * (1 - k**4))) ** (1 / 3)
    rate = math.radians(tw) / 1e3
    d_twist = (32 * t * 1e3 / (math.pi * g * 1e3 * (1 - k**4) * rate)) ** 0.25
    q = (
        f"A hollow steel shaft is to transmit {power} at {fmt(rpm)} rev/min. The inside diameter is to be "
        f"{fmt(k)} times the outside diameter. The shear stress must not exceed {fmt(ta)} MPa and the angle of "
        f"twist must not exceed {fmt(tw)}° per metre of length. G = {g} GPa. What is the minimum outside "
        "diameter? Do not round up to a standard size."
    )
    return {
        "question": q,
        "answer": max(d_stress, d_twist),
        "unit": "mm",
        "work": {"d_stress": d_stress, "d_twist": d_twist},
    }


def layers_text(layers):
    return ", ".join(f"{fmt(t)} mm of {name} (k = {fmt(k)} W/m·K)" for name, k, t in layers)


def pick_layers(rng, n):
    return [(name, k, pick(rng, lo, hi, st)) for name, k, lo, hi, st in rng.sample(MATERIALS, n)]


@task("wall_heat", "mechanical", WALL_SOURCE)
def wall_heat(rng, diff):
    if diff == "easy":
        layers = pick_layers(rng, 2)
        t1 = pick(rng, 15, 60, 1)
        t2 = pick(rng, -20, 10, 1)
        r = sum(t / 1e3 / k for _, k, t in layers)
        q = (
            f"A plane wall is made of {layers_text(layers)}, in that order from the inside. The inner surface is at "
            f"{fmt(t1)} °C and the outer surface at {fmt(t2)} °C. Assuming steady one-dimensional conduction, what is "
            "the heat flux through the wall?"
        )
        return {"question": q, "answer": (t1 - t2) / r, "unit": "W/m^2", "work": {"R": r}}
    layers = pick_layers(rng, 3)
    hi = pick(rng, 6, 10, 0.5)
    ho = pick(rng, 15, 35, 1)
    ti = pick(rng, 18, 26, 1)
    to = pick(rng, -25, 5, 1)
    conv = (
        f"The inside air is at {fmt(ti)} °C with a surface coefficient of {fmt(hi)} W/m^2·K, and the outside air is "
        f"at {fmt(to)} °C with a surface coefficient of {fmt(ho)} W/m^2·K."
    )
    rs = [1 / hi] + [t / 1e3 / k for _, k, t in layers] + [1 / ho]
    flux = (ti - to) / sum(rs)
    if diff == "medium":
        area = pick(rng, 5, 80, 0.5)
        q = (
            f"An external wall of area {fmt(area)} m^2 consists of {layers_text(layers)}, listed from inside to "
            f"outside. {conv} Assuming steady one-dimensional heat flow, what is the rate of heat loss through the wall?"
        )
        return {"question": q, "answer": flux * area, "unit": "W", "work": {"R_total": sum(rs)}}
    j = rng.choice([1, 2])
    t_int = ti - flux * sum(rs[: j + 1])
    # a 1% tolerance on an interface near 0 °C would ask for thousandths of a kelvin, so those ask for thickness
    if rng.random() < 0.5 and abs(t_int) >= 2:
        q = (
            f"An external wall consists of {layers_text(layers)}, listed from inside to outside. {conv} Assuming "
            f"steady one-dimensional heat flow, what is the temperature at the interface between the "
            f"{layers[j - 1][0]} and the {layers[j][0]}?"
        )
        return {"question": q, "answer": t_int, "unit": "°C"}
    ins_name, ins_k = rng.choice([m[:2] for m in MATERIALS if m[1] < 0.1])
    solid = [m for m in MATERIALS if m[1] >= 0.1]
    others = [(name, k, pick(rng, lo, hi_t, st)) for name, k, lo, hi_t, st in rng.sample(solid, 2)]
    r_other = 1 / hi + 1 / ho + sum(t / 1e3 / k for _, k, t in others)
    t_pick = pick(rng, 20, 200, 5)
    target = round((ti - to) / (r_other + t_pick / 1e3 / ins_k), 1)
    t_ins = ins_k * ((ti - to) / target - r_other) * 1e3
    q = (
        f"An external wall consists of {layers_text(others)}, listed from inside to outside, plus a layer of "
        f"{ins_name} (k = {fmt(ins_k)} W/m·K) to be added. {conv} What thickness of {ins_name} is needed so that "
        f"the steady heat flux through the wall is exactly {fmt(target)} W/m^2?"
    )
    return {"question": q, "answer": t_ins, "unit": "mm"}
