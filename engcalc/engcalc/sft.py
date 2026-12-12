"""Turn sampled runs on training items into Halo SFT rows (rejection sampling: keep only graded-correct replies).

python -m engcalc.sft --items data/train.jsonl --runs runs/rs-s0 runs/rs-s1 --exclude data/eval.jsonl --out sft.jsonl

Row shape, for scripts/training/sft.py with conversation_field: messages and reasoning_effort_field: reasoning_effort:
{"messages": [{"role": "user", ...}, {"role": "assistant", "reasoning_content": ..., "content": ...}],
 "reasoning_effort": "high", "id", "task", "difficulty", "data_source", "sampled_by"}
The Glimmer template writes reasoning_content as the assistant's to=self segment, so the trace trains as reasoning,
not as answer text.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .check import boxed_all
from .check import score as grade
from .rs import CAREFUL, gold_too_early, leans_on_hint


def load_runs(run_dirs):
    """(config, rows) per run dir; a run's effort and model come from its config.json."""
    out = []
    for d in run_dirs:
        d = Path(d)
        cfg = json.loads((d / "config.json").read_text())
        rows = [json.loads(line) for line in open(d / "preds.jsonl")]
        # gold-hint retries live in rs-hint-* run dirs
        cfg["hinted"] = d.name.startswith("rs-hint")
        out.append((cfg, [r for r in rows if "error" not in r]))
    return out


def candidates(items, runs, max_completion_tokens=None):
    """Correct, untruncated replies per item id, each with the effort it was sampled at."""
    by_id = {it["id"]: it for it in items}
    got = defaultdict(list)
    for cfg, rows in runs:
        for r in rows:
            it = by_id.get(r["id"])
            if it is None or r.get("finish_reason") == "length":
                continue
            text = r.get("completion") or ""
            if "parts" not in it and it.get("answer") is None:
                # ungraded chat prompt: keep any finished, non-empty reply
                if not text.strip():
                    continue
            elif not boxed_all(text) or grade(it, text) != 1.0:
                continue
            # a gold-hint retry is trained against the plain prompt, so its reply must not lean on the hint (only
            # there: a chat reply about "type hints" is fine)
            if cfg.get("hinted") and (leans_on_hint(text) or leans_on_hint(r.get("reasoning"))
                                      or gold_too_early(it, r.get("reasoning"))):
                continue
            if max_completion_tokens and (r.get("completion_tokens") or 0) > max_completion_tokens:
                continue
            got[r["id"]].append(dict(r, effort=cfg.get("effort"), model=cfg.get("model"), seed=cfg.get("seed"),
                                     hinted=cfg.get("hinted", False)))
    return got


def pick(cands, how, k):
    """shortest: the k shortest correct replies (by completion tokens, then reasoning length); all: every one.
    A reply sampled without the hint always beats a hinted one."""
    plain = [r for r in cands if not r.get("hinted")]
    cands = plain or cands
    if how == "all":
        return cands
    key = lambda r: (r.get("completion_tokens") or 10**9, len(r.get("reasoning") or ""))  # noqa: E731
    return sorted(cands, key=key)[:k]


def to_row(item, r, label_effort=None):
    # the prompt is always the item's own, never the hinted one the reply was sampled with
    source = item.get("data_source", "engcalc generator (public formulas), question and gold answer")
    if r.get("hinted"):
        source = "hint: medium-effort retry with the gold answer shown, trained on the plain prompt; " + source
    assistant = {"role": "assistant", "content": r["completion"]}
    if r.get("reasoning"):
        assistant = {"role": "assistant", "reasoning_content": r["reasoning"], "content": r["completion"]}
    return {
        "messages": [{"role": "user", "content": item["prompt"]}, assistant],
        "reasoning_effort": label_effort or r["effort"] or "high",
        "id": item["id"],
        "task": item["task"],
        "difficulty": item["difficulty"],
        "data_source": source,
        "sampled_by": f"{r['model']} effort={r['effort']} seed={r['seed']}, kept when graded correct",
    }


def _sub_all(subs, text):
    for rx, new in subs:
        text = rx.sub(new, text or "")
    return text


def build(items, runs, how="shortest", k=1, exclude=(), label_effort=None, max_completion_tokens=None,
          max_hint_frac=0.1, careful=False, careful_max_tokens=None, drop_traces=(), trace_subs=()):
    banned = set(exclude)
    clash = [it["id"] for it in items if it["question"] in banned]
    if clash:
        raise ValueError(f"{len(clash)} training items share a question with the excluded set, e.g. {clash[0]}; "
                         "rebuild the train split with --exclude")
    by_id = {it["id"]: it for it in items}
    rows = []
    for item_id, cands in sorted(candidates(items, runs, max_completion_tokens).items()):
        it = by_id[item_id]
        # a trace sampled on an older wording of the prompt that argues over what that wording meant
        stale = [re.compile(rx, re.I) for task, rx in drop_traces if task == it["task"]]
        cands = [r for r in cands if not any(rx.search(r.get("reasoning") or "") for rx in stale)]
        if not cands:
            continue
        # a prompt reworded after sampling: the trace quotes the old rule text, so it gets the new text
        subs = [(re.compile(rx), new) for task, rx, new in trace_subs if task == it["task"]]
        if subs:
            cands = [dict(r, reasoning=_sub_all(subs, r.get("reasoning")), completion=_sub_all(subs, r["completion"]))
                     for r in cands]
        if it["task"] == "general":
            # general rows keep the level they were sampled at; chat alternates low / medium by item
            want = "low" if it["idx"] % 2 == 0 else "medium"
            same = [r for r in cands if r["effort"] == want] if it["difficulty"] == "chat" else cands
            rows += [to_row(it, r) for r in pick(same or cands, "shortest", 1)]
        else:
            if careful and it["difficulty"] in CAREFUL and "parts" in it:
                # hard and expert packets learn from a high-effort trace when one was right
                high = [r for r in cands if r["effort"] == "high"
                        and (r.get("completion_tokens") or 0) <= (careful_max_tokens or 10**9)]
                cands = high or cands
            rows += [to_row(it, r, label_effort) for r in pick(cands, how, k)]
    # hinted rows stay a small slice, so the writeup can compare with and without them
    hinted = [r for r in rows if r["data_source"].startswith("hint")]
    room = int(max_hint_frac * (len(rows) - len(hinted)) / (1 - max_hint_frac)) if max_hint_frac < 1 else len(hinted)
    if len(hinted) > room:
        keep = {r["id"] for r in sorted(hinted, key=lambda r: r["id"])[:room]}
        rows = [r for r in rows if not r["data_source"].startswith("hint") or r["id"] in keep]
    return rows


def replay_sample(rows, n, seed=0):
    """About n rows from an earlier SFT set, the same share of each task as there, picked by a seeded shuffle."""
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    rng = random.Random(seed)
    out = []
    for task in sorted(by):
        group = sorted(by[task], key=lambda r: r["id"])
        rng.shuffle(group)
        out += group[:round(n * len(group) / len(rows))]
    return out


def main():
    ap = argparse.ArgumentParser(prog="engcalc.sft")
    ap.add_argument("--items", required=True, help="the training items the runs answered (python -m engcalc gen)")
    ap.add_argument("--runs", nargs="+", required=True, help="evaluate run dirs over those items")
    ap.add_argument("--exclude", nargs="*", default=[], help="jsonl item files no training question may match")
    ap.add_argument("--pick", choices=["shortest", "all"], default="shortest")
    ap.add_argument("--k", type=int, default=1, help="replies kept per item with --pick shortest")
    ap.add_argument("--label-effort", choices=["low", "medium", "high"],
                    help="write every row under this level instead of the level it was sampled at")
    ap.add_argument("--max-completion-tokens", type=int, help="drop longer replies (they would pass max_length)")
    ap.add_argument("--max-hint-frac", type=float, default=0.1,
                    help="most of the rows that may come from gold-hint retries; 0 builds the set without them")
    ap.add_argument("--careful", action="store_true",
                    help="hard and expert packet items keep a correct high-effort reply over shorter low ones")
    ap.add_argument("--careful-max-tokens", type=int,
                    help="with --careful, a longer high reply loses to the shortest correct one (keeps low cheap)")
    ap.add_argument("--drop-trace", nargs="*", default=[], metavar="TASK=REGEX",
                    help="drop that task's replies whose reasoning matches (traces from a reworded prompt)")
    ap.add_argument("--trace-sub", nargs="*", default=[], metavar="TASK=REGEX=>NEW",
                    help="rewrite old rule text quoted in that task's traces after a prompt was reworded")
    ap.add_argument("--replay", help="an earlier SFT rows file to mix back in (for a continuation round)")
    ap.add_argument("--replay-n", type=int, default=4000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.items)]
    exclude = [json.loads(line)["question"] for p in args.exclude for line in open(p)]
    rows = build(items, load_runs(args.runs), args.pick, args.k, exclude, args.label_effort, args.max_completion_tokens,
                 args.max_hint_frac, args.careful, args.careful_max_tokens,
                 [x.split("=", 1) for x in args.drop_trace],
                 [(x.split("=", 1)[0], *x.split("=", 1)[1].split("=>", 1)) for x in args.trace_sub])
    if args.replay:
        have = {r["id"] for r in rows}
        old = [json.loads(line) for line in open(args.replay)]
        rows += [r for r in replay_sample(old, args.replay_n) if r["id"] not in have]
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    kept = Counter((r["task"], r["difficulty"]) for r in rows)
    total = Counter((it["task"], it["difficulty"]) for it in items)
    print(f"{sum(r['data_source'].startswith('hint') for r in rows)} rows from gold-hint retries", file=sys.stderr)
    print(f"{len(rows)} rows from {len({r['id'] for r in rows})}/{len(items)} items", file=sys.stderr)
    for key in sorted(total):
        print(f"  {key[0]:18s} {key[1]:7s} {kept[key]:5d} rows / {total[key]} items", file=sys.stderr)


if __name__ == "__main__":
    main()
