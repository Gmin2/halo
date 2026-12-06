"""python -m engcalc gen|score|show"""

import argparse
import json
import sys
from collections import defaultdict

from . import DIFFICULTIES, TASKS, make_split, score
from .overlap import near_dups


def gen(args):
    excluded = [json.loads(line) for path in args.exclude or [] for line in open(path)]
    exclude = {it["question"] for it in excluded}
    n = args.n
    if args.n_by_diff:
        n = {k: int(v) for k, v in (x.split("=") for x in args.n_by_diff)}
        n = {d: n.get(d, 0) for d in DIFFICULTIES}
    items = make_split(args.split, n, args.tasks, args.difficulties, exclude)
    if excluded:
        # also drop items that share most of their own numbers with an excluded one
        near = {it["id"] for it in near_dups(items, excluded)}
        items = [it for it in items if it["id"] not in near]
        print(f"dropped {len(near)} near-duplicates of excluded items", file=sys.stderr)
    out = open(args.out, "w") if args.out else sys.stdout
    for it in items:
        if args.halo:
            row = {k: it[k] for k in ("prompt", "answer", "rtol", "task", "difficulty", "id")}
            if "parts" in it:
                # halo reads answer as one expected value; the env grades packets from the parts column
                row["answer"] = json.dumps(it["answer"])
                row["parts"] = json.dumps(it["parts"])
            it = row
        out.write(json.dumps(it, ensure_ascii=False) + "\n")


def grade(args):
    items = {}
    for line in open(args.items):
        it = json.loads(line)
        items[it["id"]] = it
    cells = defaultdict(list)
    for line in open(args.preds):
        row = json.loads(line)
        it = items[row["id"]]
        s = score(it, row["completion"])
        cells[(it["task"], it["difficulty"])].append(s)
        cells[("ALL", it["difficulty"])].append(s)
        cells[("ALL", "all")].append(s)
    for key in sorted(cells):
        v = cells[key]
        print(f"{key[0]:16s} {key[1]:7s} n={len(v):4d} acc={sum(v) / len(v):.3f}")


def show(args):
    for it in make_split(args.split, args.n, args.tasks, args.difficulties):
        if "parts" in it:
            ans = "; ".join(f"{p['label']} {p['answer']:.6g} {p['unit']}" if p["kind"] == "num" else f"{p['label']} {p['answer']}"
                            for p in it["parts"])
        else:
            ans = f"{it['answer']:.6g} {it['unit']}"
        print(f"--- {it['id']}  {ans}")
        print(it["question"])


def main():
    ap = argparse.ArgumentParser(prog="engcalc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("gen", gen), ("show", show)):
        p = sub.add_parser(name)
        p.add_argument("--split", required=True, help="seed namespace, e.g. eval, train, fresh-xyz")
        p.add_argument("--n", type=int, default=10, help="items per task and difficulty")
        p.add_argument("--tasks", nargs="*", choices=sorted(TASKS))
        p.add_argument("--difficulties", nargs="*", default=list(DIFFICULTIES), choices=DIFFICULTIES)
        if name == "gen":
            p.add_argument("--out")
            p.add_argument("--halo", action="store_true", help="only the columns the Halo environment reads")
            p.add_argument("--exclude", nargs="*", help="jsonl files whose questions must not appear")
            p.add_argument("--n-by-diff", nargs="*", metavar="LEVEL=N", help="items per cell by level, e.g. hard=150")
        p.set_defaults(fn=fn)
    p = sub.add_parser("score", help="preds jsonl rows: {id, completion}")
    p.add_argument("items")
    p.add_argument("preds")
    p.set_defaults(fn=grade)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
