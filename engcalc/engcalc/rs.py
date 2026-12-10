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
LEAK = re.compile(r"reviewer|the (?:given|stated|provided|expected|target) (?:answer|value|result)|"
                  r"as (?:given|stated) in|note says|hint|work(?:ing)? backwards?|(?:expected|given) answer", re.I)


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


def gold_too_early(it, reasoning, head=0.2):
    """A hinted trace that writes a gold number (as the hint printed it) in its first fifth reached for the answer
    before working it out."""
    text = reasoning or ""
    lead = text[: max(200, int(len(text) * head))]
    nums = [p["answer"] for p in it.get("parts", [])] if "parts" in it else [it["answer"]]
    return any(f"{v:.4g}" in lead for v in nums if not isinstance(v, str))


STAGES = ("low", "medium", "high", "hint", "general")
CAREFUL = ("hard", "expert")


def careful_items(items):
    """Packet items at hard or expert: these get a high-effort reply even when low already solved them, so the
    row builder can teach low effort the careful working instead of the base model's own low-effort trace."""
    return [it for it in items if it["difficulty"] in CAREFUL and "parts" in it]
# easy and medium items finish at low in about 1-1.5k tokens and expert at high in about 15k; a capped reply counts
# as unsolved and moves on to the next stage
MAX_TOKENS = {"low": 8192, "medium": 16384, "high": 32768}


def run_stages(items_path, root, run, stages=STAGES, log=print, general_path=None):
    """Staged rejection sampling into run dirs under root, resumable. An item leaves at its first checked pass.

    low: one seed on every item. medium: one seed on items low missed. high: one seed on what is left, then a second
    seed on what that missed. hint: one medium-effort gold-hint retry on items still unsolved. general: the general
    prompts once at low and once at medium. careful: one high seed (seed 10) on every hard or expert packet item,
    solved or not; not in the default stages. run(items_path, effort, seed, out, extra_args) runs one
    engcalc.evaluate pass and returns its seconds.
    """
    items = [json.loads(line) for line in open(items_path)]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    done_dirs = lambda: sorted(p for p in root.glob("rs-*") if (p / "preds.jsonl").exists())  # noqa: E731
    cap = lambda effort: ["--max-tokens", str(MAX_TOKENS[effort])]  # noqa: E731
    timings = {}
    for stage in stages:
        if stage == "general":
            # the row builder picks per item: chat alternates low / medium, checkable ones keep the right reply
            if general_path:
                for effort in ("low", "medium"):
                    timings[f"general-{effort}"] = run(general_path, effort, 0, root / f"general-{effort}-s0",
                                                       cap(effort))
            continue
        if stage == "careful":
            path = root / "todo-careful.jsonl"
            todo = careful_items(items)
            with open(path, "w") as fh:
                for it in todo:
                    fh.write(json.dumps(it) + "\n")
            timings["careful-todo"] = len(todo)
            log(f"careful: {len(todo)} hard and expert packet items at high")
            timings["careful-s10"] = run(str(path), "high", 10, root / "rs-careful-s10", cap("high"))
            continue
        if stage == "low":
            timings["low-s0"] = run(items_path, "low", 0, root / "rs-low-s0", cap("low"))
            continue
        effort, seeds = {"medium": ("medium", 1), "high": ("high", 2), "hint": ("medium", 1)}[stage]
        for seed in range(seeds):
            left = unsolved(items, done_dirs())
            timings[f"{stage}-s{seed}-todo"] = len(left)
            log(f"{stage} s{seed}: {len(left)} items unsolved so far")
            if not left:
                break
            path = root / f"todo-{stage}-s{seed}.jsonl"
            with open(path, "w") as fh:
                for it in left:
                    fh.write(json.dumps(hint_item(it) if stage == "hint" else it) + "\n")
            timings[f"{stage}-s{seed}"] = run(str(path), effort, seed, root / f"rs-{stage}-s{seed}", cap(effort))
    timings["items"] = len(items)
    timings["solved"] = len(items) - len(unsolved(items, done_dirs()))
    return timings
