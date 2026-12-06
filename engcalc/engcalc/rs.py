"""Rejection-sampling helpers: which training items no sample has solved yet, and gold-hint retries for them.

A hint retry (STaR rationalization) shows the expected answer and asks for a full working that reaches it. The kept
reply is trained against the plain prompt, so a reply that leans on the hint ("as given", "the stated answer") is
dropped by `leans_on_hint`.
"""

import json
import re
from pathlib import Path

from .check import score

HINT = (
    "\n\nFor checking: a reviewer's calculation gives {answer}. Work the problem out yourself from the data above "
    "and show the full working; do not refer to this note in your answer."
)
LEAK = re.compile(r"reviewer|the (?:given|stated|provided|expected) (?:answer|value|result)|as (?:given|stated) in|"
                  r"note says|hint", re.I)


def solved_ids(items, run_dirs):
    by_id = {it["id"]: it for it in items}
    done = set()
    for d in run_dirs:
        for line in open(Path(d) / "preds.jsonl"):
            r = json.loads(line)
            it = by_id.get(r["id"])
            if it and "error" not in r and r.get("finish_reason") != "length" and score(it, r.get("completion") or ""):
                done.add(r["id"])
    return done


def unsolved(items, run_dirs):
    done = solved_ids(items, run_dirs)
    return [it for it in items if it["id"] not in done]


def answer_text(it):
    if "parts" not in it:
        return f"{it['answer']:.4g} {it['unit']}"
    return "; ".join(f"{p['label']} = " + (p["answer"] if p["kind"] == "pick" else f"{p['answer']:.4g} {p['unit']}")
                     for p in it["parts"])


def hint_item(it):
    """The same item with the expected answer appended to its prompt; id and grading unchanged."""
    return dict(it, prompt=it["prompt"] + HINT.format(answer=answer_text(it)), hinted=True)


def leans_on_hint(reply):
    return bool(LEAK.search(reply or ""))


STAGES = ("low", "medium", "high", "hint", "general")


def run_stages(items_path, root, run, stages=STAGES, log=print, general_path=None):
    """Staged rejection sampling into run dirs under root, resumable.

    low: 4 seeds on every item. medium: 2 seeds on hard and expert items. high: 2 seeds on items no sample has
    solved. hint: one medium-effort gold-hint retry on items still unsolved. run(items_path, effort, seed, out,
    extra_args) runs one engcalc.evaluate pass and returns its seconds.
    """
    items = [json.loads(line) for line in open(items_path)]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    done_dirs = lambda: sorted(p for p in root.glob("rs-*") if (p / "preds.jsonl").exists())  # noqa: E731
    timings = {}
    for stage in stages:
        if stage == "general":
            # general prompts once at low and once at medium; the row builder picks per item
            if general_path:
                for effort in ("low", "medium"):
                    timings[f"general-{effort}"] = run(general_path, effort, 0, root / f"general-{effort}-s0", [])
            continue
        if stage == "low":
            for seed in range(4):
                timings[f"low-s{seed}"] = run(items_path, "low", seed, root / f"rs-low-s{seed}", [])
        elif stage == "medium":
            for seed in range(2):
                timings[f"medium-s{seed}"] = run(items_path, "medium", seed, root / f"rs-medium-s{seed}",
                                                 ["--difficulties", "hard", "expert"])
        else:
            left = unsolved(items, done_dirs())
            timings[f"{stage}-todo"] = len(left)
            log(f"{stage}: {len(left)} items unsolved so far")
            if not left:
                continue
            path = root / f"todo-{stage}.jsonl"
            with open(path, "w") as fh:
                for it in left:
                    fh.write(json.dumps(hint_item(it) if stage == "hint" else it) + "\n")
            effort, seeds = ("high", range(2)) if stage == "high" else ("medium", range(1))
            for seed in seeds:
                timings[f"{stage}-s{seed}"] = run(str(path), effort, seed, root / f"rs-{stage}-s{seed}", [])
    timings["items"] = len(items)
    timings["solved"] = len(items) - len(unsolved(items, done_dirs()))
    return timings
