"""Parameter-level overlap between two item files: same task and the same input numbers, in order.

python -m engcalc.overlap data/train.jsonl data/eval.jsonl

Items are templated, so text similarity (minhash) calls two items of one task near-duplicates even when every
number differs. This counts what matters: items whose numbers all match an item of the same task in the other file,
and near-duplicates, where 80% or more of an item's own numbers (the ones not printed in most items of its task, such
as fixed cable or pipe tables) match an item of the same task.
"""

import json
import re
import sys
from collections import Counter

NUMS = re.compile(r"-?\d+(?:\.\d+)?")


def key(it):
    # the instruction tail and table headers carry fixed numbers; the question text holds the item's own inputs
    return it["task"], tuple(NUMS.findall(it["question"]))


def layout(it):
    """The table header rows of an item: a task that prints its tables in si or us units has one layout per system."""
    return tuple(line for line in it["question"].splitlines() if line.startswith("| ") and "---" not in line
                 and not any(c.isdigit() for c in line))


def own_numbers(items):
    """Per item, the multiset of numbers that are not boilerplate for its task and table layout."""
    groups = {}
    for it in items:
        groups.setdefault((it["task"], layout(it)), []).append(it)
    out = {}
    for group in groups.values():
        seen = Counter(n for it in group for n in set(NUMS.findall(it["question"])))
        common = {n for n, c in seen.items() if c > len(group) / 2}
        for it in group:
            out[it["id"]] = Counter(n for n in NUMS.findall(it["question"]) if n not in common)
    return out


def near_dups(a, b, cut=0.8):
    nums = own_numbers(a + b)
    by_task = {}
    for it in b:
        by_task.setdefault(it["task"], []).append(nums[it["id"]])
    hits = []
    for it in a:
        mine = nums[it["id"]]
        if not mine:
            continue
        for other in by_task.get(it["task"], []):
            shared = sum((mine & other).values())
            if shared / max(sum(mine.values()), sum(other.values())) >= cut:
                hits.append(it)
                break
    return hits


def main():
    a = [json.loads(line) for line in open(sys.argv[1])]
    b = [json.loads(line) for line in open(sys.argv[2])]
    keys_b = {key(it) for it in b}
    hits = [it for it in a if key(it) in keys_b]
    same_text = {it["question"] for it in b}
    print(f"{len(a)} items in {sys.argv[1]}, {len(b)} in {sys.argv[2]}")
    print(f"same task and same input numbers: {len(hits)}")
    print(f"same question text: {sum(it['question'] in same_text for it in a)}")
    near = near_dups(a, b)
    print(f"near-duplicates (80% of the item's own numbers shared with one item): {len(near)}")
    if near:
        print(Counter(it["task"] for it in near).most_common())
    if hits:
        print(Counter(it["task"] for it in hits).most_common())


if __name__ == "__main__":
    main()
