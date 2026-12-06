"""Task registry, seeded item construction and small number helpers."""

import random

DIFFICULTIES = ("easy", "medium", "hard", "expert")
BASE_DIFFICULTIES = DIFFICULTIES[:3]
RTOL = 0.01

TASKS = {}


def task(name, domain, source, difficulties=BASE_DIFFICULTIES):
    def wrap(fn):
        TASKS[name] = {"fn": fn, "domain": domain, "source": source, "difficulties": tuple(difficulties)}
        return fn

    return wrap


def pick(rng, lo, hi, step):
    """Uniform multiple of step in [lo, hi]."""
    n = int(round((hi - lo) / step))
    return round(lo + step * rng.randint(0, n), 10)


def fmt(x):
    """Plain decimal text with no float noise and no trailing zeros."""
    s = f"{x:.10g}"
    if "e" in s:
        s = f"{x:.10f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def rng_for(split, name, difficulty, idx):
    # str seeds hash through sha512, so the stream is stable across runs and python builds
    return random.Random(f"engcalc|{split}|{name}|{difficulty}|{idx}")


def instruction(unit):
    return (
        "\n\nShow your working. Give the final answer as a single number in "
        f"{unit} to at least 3 significant figures, inside \\boxed{{}}, with no units in the box."
    )


PACKET_INSTRUCTION = (
    "\n\nShow your working. Give each deliverable in its own \\boxed{}, in the order listed: a number in the unit "
    "asked to at least 3 significant figures, or the designation from the table where one is asked for, with no "
    "units in the boxes."
)


def make_item(name, split, difficulty, idx):
    spec = TASKS[name]
    out = spec["fn"](rng_for(split, name, difficulty, idx), difficulty)
    if "parts" in out:
        return {
            "id": f"{name}/{split}/{difficulty}/{idx}",
            "task": name,
            "domain": spec["domain"],
            "split": split,
            "difficulty": difficulty,
            "idx": idx,
            "prompt": out["question"] + PACKET_INSTRUCTION,
            "question": out["question"],
            "answer": [p["answer"] for p in out["parts"]],
            "unit": [p["unit"] for p in out["parts"]],
            "parts": out["parts"],
            "rtol": RTOL,
            "work": out.get("work", {}),
            "source": spec["source"],
        }
    return {
        "id": f"{name}/{split}/{difficulty}/{idx}",
        "task": name,
        "domain": spec["domain"],
        "split": split,
        "difficulty": difficulty,
        "idx": idx,
        "prompt": out["question"] + instruction(out["unit"]),
        "question": out["question"],
        "answer": out["answer"],
        "unit": out["unit"],
        "rtol": out.get("rtol", RTOL),
        "work": out.get("work", {}),
        "source": spec["source"],
    }


def make_split(split, n_per_cell, tasks=None, difficulties=DIFFICULTIES, exclude=()):
    """n_per_cell items for every (task, difficulty) pair, in a fixed order. n_per_cell may be a dict by difficulty.

    Repeated questions and any question in exclude are skipped, and the index runs on until the cell is full,
    so a train split built with exclude=eval questions never shares an exact item with the eval.
    """
    names = tasks or sorted(TASKS)
    seen = set(exclude)
    items = []
    for name in names:
        for d in difficulties:
            if d not in TASKS[name]["difficulties"]:
                continue
            want = n_per_cell[d] if isinstance(n_per_cell, dict) else n_per_cell
            got, i = 0, 0
            while got < want:
                it = make_item(name, split, d, i)
                i += 1
                if it["question"] in seen:
                    continue
                seen.add(it["question"])
                items.append(it)
                got += 1
                if i > 50 * want + 1000:
                    raise RuntimeError(f"{name}/{d}: parameter space too small for {want} unique items")
    return items
