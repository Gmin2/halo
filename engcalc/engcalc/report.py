"""Per-level report over seeds: accuracy on fixed slices of the eval, and per task x level.

python -m engcalc.report --items data/eval.jsonl --runs runs/base-v1 --prefix full

Run dirs are <prefix>-<level>-s<seed> with preds.jsonl. Every item counts; a missing one is wrong.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .check import last_boxed
from .evaluate import summarize

SLICES = {
    "all": lambda it: True,
    "hard+expert": lambda it: it["difficulty"] in ("hard", "expert"),
    "expert": lambda it: it["difficulty"] == "expert",
    "single-answer": lambda it: "parts" not in it,
    "packets": lambda it: "parts" in it,
    "building hard+expert": lambda it: "parts" in it and it["difficulty"] in ("hard", "expert"),
    "building, no pump expert": lambda it: ("parts" in it and it["difficulty"] in ("hard", "expert")
                                            and not (it["task"] == "pump_packet" and it["difficulty"] == "expert")),
}


def load(run_dir):
    rows = [json.loads(line) for line in open(run_dir / "preds.jsonl")]
    return [r for r in rows if "error" not in r]


def mean_sd(xs):
    if not xs:
        return "-"
    m = statistics.fmean(xs)
    return f"{m:.3f} ± {statistics.stdev(xs):.3f}" if len(xs) > 1 else f"{m:.3f}"


def main():
    ap = argparse.ArgumentParser(prog="engcalc.report")
    ap.add_argument("--items", required=True)
    ap.add_argument("--runs", required=True, help="dir holding the run dirs")
    ap.add_argument("--prefix", default="full")
    ap.add_argument("--levels", nargs="*", default=["low", "medium", "high"])
    args = ap.parse_args()
    items = [json.loads(line) for line in open(args.items)]
    root = Path(args.runs)

    by_level = defaultdict(list)  # level -> [(seed, rows)]
    for d in sorted(root.glob(f"{args.prefix}-*-s*")):
        level, seed = d.name[len(args.prefix) + 1:].rsplit("-s", 1)
        if level in args.levels and (d / "preds.jsonl").exists():
            by_level[level].append((int(seed), load(d)))

    print(f"## slices (all-parts acc, mean ± sd over seeds; part acc; mean output tokens)\n")
    print("| slice | n | " + " | ".join(f"{lv} acc | {lv} tok" for lv in args.levels) + " |")
    print("|---|---|" + "---|---|" * len(args.levels))
    for name, keep in SLICES.items():
        sub = [it for it in items if keep(it)]
        cells = []
        for lv in args.levels:
            accs, toks = [], []
            for _, rows in by_level[lv]:
                ids = {it["id"] for it in sub}
                s = summarize(sub, [r for r in rows if r["id"] in ids])["ALL/all"]
                accs.append(s["acc"])
                toks.append(s["completion_tokens_mean"] or 0)
            cells += [mean_sd(accs), f"{statistics.fmean(toks):.0f}" if toks else "-"]
        print(f"| {name} | {len(sub)} | " + " | ".join(cells) + " |")

    print("\n## task x level (all-parts acc mean over seeds / part acc / truncated)\n")
    diffs = ["easy", "medium", "hard", "expert"]
    for lv in args.levels:
        per = defaultdict(list)
        for _, rows in by_level[lv]:
            s = summarize(items, rows)
            for key, v in s.items():
                per[key].append(v)
        print(f"\n### {lv} effort ({len(by_level[lv])} seeds)\n")
        print("| task | " + " | ".join(diffs) + " | all |")
        print("|---|" + "---|" * (len(diffs) + 1))
        tasks = sorted({it["task"] for it in items})
        for t in tasks:
            row = []
            for d in diffs + ["all"]:
                vs = per.get(f"{t}/{d}")
                if not vs:
                    row.append("")
                    continue
                acc = statistics.fmean(v["acc"] for v in vs)
                pa = statistics.fmean(v["part_acc"] for v in vs)
                tr = statistics.fmean(v["truncated"] for v in vs)
                row.append(f"{acc:.2f}" + (f" / {pa:.2f}" if abs(pa - acc) > 1e-9 else "") + (f" t{tr:.2f}" if tr else ""))
            print(f"| {t} | " + " | ".join(row) + " |")
        missing = [sum(len(items) - len({r["id"] for r in rows}) for _ in [0]) for _, rows in by_level[lv]]
        print(f"\nmissing per seed: {missing}")
        unparsed = [sum(1 for r in rows if last_boxed(r.get("completion") or "") is None) for _, rows in by_level[lv]]
        print(f"no box per seed: {unparsed}")


if __name__ == "__main__":
    main()
