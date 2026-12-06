"""Append runs to runs/LOG.md: date, commit, model, effort, seed, accuracy, tokens and dollars per completed item.

python -m engcalc.runlog --result ../../tmp/claude/ft-modal/base-v1-full.json --usd 14.2 --commit e97ba85 \
    --items "eval (1000)" --gpu B200

--result is the json modal_eval.py writes (timings and summaries per run). --usd is the app's total from
`modal billing report`; it is split over the runs by their seconds, with the server startup shared equally. A
completed item is one with every deliverable right, so $/completed = run cost / (acc x n).
"""

import argparse
import json
import time
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "runs" / "LOG.md"
HEADER = (
    "| date | commit | run | items | gpu | model | effort | seed | acc | part acc | out tok | reas tok | trunc | missing "
    "| min | $ | $/completed |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)


def rows(result, usd, commit, items, gpu, date):
    timings = result["timings"]
    runs = {k: v for k, v in result["summaries"].items()}
    run_secs = {name: timings.get(name.split("-", 1)[1], 0.0) for name in runs}
    startup = timings.get("startup_s", 0.0)
    total = sum(run_secs.values()) + startup
    out = []
    for name, s in sorted(runs.items()):
        a, meta = s["ALL/all"], s["_meta"]
        secs = run_secs[name] + startup / len(runs)
        cost = usd * secs / total if total else 0.0
        done = a["acc"] * a["n"]
        per = f"{cost / done:.4f}" if done else "-"
        out.append(
            f"| {date} | {commit} | {name} | {items} | {gpu} | {meta['model']} | {meta['effort']} | {meta['seed']} "
            f"| {a['acc']:.3f} | {a['part_acc']:.3f} | {a['completion_tokens_mean']:.0f} | "
            f"{a['reasoning_tokens_mean']:.0f} | {a['truncated']:.3f} | {a['missing']} | {secs / 60:.1f} | "
            f"{cost:.2f} | {per} |"
        )
    return out


def main():
    ap = argparse.ArgumentParser(prog="engcalc.runlog")
    ap.add_argument("--result", required=True)
    ap.add_argument("--usd", type=float, required=True, help="the app's total from modal billing report")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--items", required=True, help="what was run, e.g. 'eval (1000)' or 'dev expert (100)'")
    ap.add_argument("--gpu", default="B200")
    ap.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    args = ap.parse_args()
    result = json.loads(Path(args.result).read_text())
    LOG.parent.mkdir(exist_ok=True)
    if not LOG.exists():
        LOG.write_text("# engcalc runs\n\nevery model run, newest last. $ is the modal bill split by run time; "
                       "$/completed divides it by items with every deliverable right.\n\n" + HEADER)
    with open(LOG, "a") as fh:
        for line in rows(result, args.usd, args.commit, args.items, args.gpu, args.date):
            fh.write(line + "\n")
    print(LOG.read_text())


if __name__ == "__main__":
    main()
