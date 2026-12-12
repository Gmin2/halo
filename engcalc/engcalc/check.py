"""Pull the final number out of a completion and grade it against the gold value."""

import math
import re

NUM = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:[eE][-+−]?\d+)?"
SCI = re.compile(
    r"^\s*(" + NUM + r")\s*(?:\\times|×|x|\*|\\cdot|·)\s*10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?"
)
PLAIN = re.compile(r"^\s*(" + NUM + r")")


def boxed_all(text):
    """Contents of every \\boxed{...} in text, in order."""
    out, start = [], 0
    while (start := text.find("\\boxed", start)) >= 0:
        i = text.find("{", start)
        if i < 0:
            break
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    out.append(text[i + 1 : j])
                    break
        else:
            break
        start = j + 1
    return out


def last_boxed(text):
    """Contents of the last \\boxed{...} in text, braces matched by depth, or None."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def parse_number(s):
    if s is None:
        return None
    s = s.replace("\\,", "").replace("\\!", "").replace("{,}", ",").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "").strip()
    s = re.sub(r"^\\?\(|\\?\)$", "", s).strip()
    s = s.replace("−", "-")
    m = SCI.match(s)
    if m and m.group(1) not in ("", "+", "-"):
        try:
            return float(m.group(1).replace(",", "")) * 10 ** int(m.group(2))
        except ValueError:
            pass
    m = PLAIN.match(s)
    if not m or m.group(1) in ("", "+", "-", "."):
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


# a box often restates the quantity before its value ("R_B \\approx 49.9 kN", "Q = 3.5 \\approx 3.53"): the value
# graded is the one after the last of these
FINAL_SEP = re.compile(r"\\approx|\\simeq|\\sim\b|≈|=|\\text\s*\{\s*about\s*\}|\babout\b")
RANGE = re.compile(
    r"^\s*(" + NUM + r")\s*(?:-|–|—|\\text\s*\{\s*[-–—]\s*\}|to)\s*(" + NUM + r")"
    r"(?:\s*(?:\\times|×)\s*10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?)?"
)


def clean_box(s):
    # a thin space as thousands separator: 388\,150 is 388150, but 592\,kBtu stays 592
    s = re.sub(r"(?<=\d)\\[,!]\s*(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\(?:mathrm|rm)\b", " ", s)
    s = re.sub(r"\\[,;:! ]|\\quad|\\qquad|~", " ", s)
    return s.replace("{", " ").replace("}", " ") if s.count("{") != s.count("}") else s


def parse_answer(box):
    """Values a box commits to: [x], or [lo, hi] for a range, or None.

    The last value after =, ~ or "about" wins, units after it are ignored; a box with no such separator is read as a
    plain number, as before.
    """
    if box is None:
        return None
    s = clean_box(box)
    parts = FINAL_SEP.split(s)
    for seg in ([parts[-1]] if len(parts) > 1 else []) + [s]:
        seg = re.sub(r"\{\s*\}", "", seg).replace("−", "-")
        m = RANGE.match(seg.replace("\\!", ""))
        if m and m.group(1) not in ("", "+", "-") and m.group(2) not in ("", "+", "-"):
            try:
                scale = 10 ** int(m.group(3).replace("−", "-")) if m.group(3) else 1
                return [float(m.group(1).replace(",", "")) * scale, float(m.group(2).replace(",", "")) * scale]
            except ValueError:
                pass
        x = parse_number(seg)
        if x is not None:
            return [x]
    return None


def extract(completion):
    """The value of the last box; for a range, its midpoint (scoring checks both ends)."""
    vals = parse_answer(last_boxed(completion))
    return None if vals is None else sum(vals) / len(vals)


def is_close(pred, gold, rtol):
    if pred is None or not math.isfinite(pred):
        return False
    return abs(pred - gold) <= rtol * abs(gold)


def all_close(vals, gold, rtol):
    """A range is right only when both ends are, so hedging across the tolerance does not pay."""
    return vals is not None and all(is_close(v, gold, rtol) for v in vals)


def norm_label(s):
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\s*\{([^}]*)\}", r"\1", s or "")
    s = s.replace("\\times", "x").replace("×", "x").replace("$", "")
    s = re.sub(r"\\[;,:! ]|~", "", s)  # latex spacing, as in PZC\;17
    return re.sub(r"[\s\"'`.]", "", s).upper()


def grade_parts(item, completion):
    """One bool per deliverable. The last len(parts) boxes are read in order; missing boxes count as wrong."""
    parts = item["parts"]
    boxes = boxed_all(completion or "")[-len(parts):]
    boxes += [None] * (len(parts) - len(boxes))
    out = []
    for p, b in zip(parts, boxes):
        if b is None:
            out.append(False)
        elif p["kind"] == "pick":
            out.append(norm_label(b) == norm_label(p["answer"]))
        else:
            out.append(all_close(parse_answer(b), p["answer"], p["rtol"]))
    return out


def score(item, completion):
    """1.0 when the answer is right, else 0.0. For a packet every deliverable must be right."""
    if "parts" not in item and item.get("answer") is None:  # an ungraded prompt (general chat): nothing to check
        return 0.0
    if "parts" in item:
        return 1.0 if all(grade_parts(item, completion)) else 0.0
    return 1.0 if all_close(parse_answer(last_boxed(completion)), item["answer"], item["rtol"]) else 0.0


def part_score(item, completion):
    """Share of deliverables right; same as score for single-answer items."""
    if "parts" in item:
        g = grade_parts(item, completion)
        return sum(g) / len(g)
    return score(item, completion)
