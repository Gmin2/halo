"""General prompts for the training mix, so engineering training does not wear down everything else.

python -m engcalc.general --oasst2 oasst2_train.parquet --gsm8k gsm8k_train.parquet --out data/general.jsonl

oasst2 (OpenAssistant/oasst2 @ 179dd21, apache-2.0): first-turn English prompts written by people (synthetic=false,
not deleted, passed review). gsm8k (openai/gsm8k main train @ 740312a, MIT): math word problems with their numeric
answer, so replies can be graded. Glimmer writes every reply; only the prompts come from these sets. Needs pyarrow.
Writes the prompt file (not committed) and data/general_ids.json (committed) next to it.
"""

import argparse
import json
import random
import re
from pathlib import Path

OASST_REV = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
MATH_TAIL = "\n\nGive the final answer as a single number inside \\boxed{}."


def oasst_prompts(path, n, seed):
    import pyarrow.parquet as pq  # noqa: PLC0415  only needed to build the file

    rows = pq.read_table(path).to_pylist()
    seen, keep = set(), []
    for r in rows:
        text = (r["text"] or "").strip()
        tox = (r.get("detoxify") or {}).get("toxicity")
        if (r["parent_id"] is None and r["role"] == "prompter" and r["lang"] == "en" and not r["synthetic"]
                and not r["deleted"] and r["review_result"] and 20 <= len(text) <= 2000
                and (tox is None or tox < 0.1) and text.lower() not in seen):
            seen.add(text.lower())
            keep.append(r)
    keep.sort(key=lambda r: r["message_id"])
    pick = random.Random(seed).sample(keep, n)
    return [{
        "id": f"general/oasst2/{r['message_id']}", "task": "general", "domain": "general", "split": "general",
        "difficulty": "chat", "idx": i, "prompt": r["text"].strip(), "question": r["text"].strip(),
        "answer": None, "unit": "", "rtol": 0.0,
        "data_source": f"OpenAssistant/oasst2@{OASST_REV[:7]} message {r['message_id']} (apache-2.0)",
    } for i, r in enumerate(sorted(pick, key=lambda r: r["message_id"]))], len(keep)


def gsm8k_prompts(path, n, seed):
    import pyarrow.parquet as pq  # noqa: PLC0415

    rows = pq.read_table(path).to_pylist()
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    out = []
    for i, k in enumerate(idx):
        r = rows[k]
        gold = float(re.search(r"####\s*(-?[\d,\.]+)", r["answer"]).group(1).replace(",", ""))
        out.append({
            "id": f"general/gsm8k/{k}", "task": "general", "domain": "general", "split": "general",
            "difficulty": "math", "idx": i, "prompt": r["question"].strip() + MATH_TAIL,
            "question": r["question"].strip(), "answer": gold, "unit": "", "rtol": 1e-6,
            "data_source": f"openai/gsm8k main train@{GSM8K_REV[:7]} row {k} (MIT)",
        })
    return out


def main():
    ap = argparse.ArgumentParser(prog="engcalc.general")
    ap.add_argument("--oasst2", required=True)
    ap.add_argument("--gsm8k", required=True)
    ap.add_argument("--n-chat", type=int, default=600)
    ap.add_argument("--n-math", type=int, default=200)
    ap.add_argument("--seed", default="general-v1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    chat, pool = oasst_prompts(args.oasst2, args.n_chat, args.seed)
    math_ = gsm8k_prompts(args.gsm8k, args.n_math, args.seed)
    rows = chat + math_
    out = Path(args.out)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    ids = {"oasst2_revision": OASST_REV, "gsm8k_revision": GSM8K_REV, "seed": args.seed,
           "oasst2_pool_after_filters": pool, "ids": [r["id"] for r in rows]}
    (out.parent / "general_ids.json").write_text(json.dumps(ids, indent=1) + "\n")
    print(f"{len(chat)} chat prompts from a pool of {pool}, {len(math_)} gsm8k prompts -> {out}")


if __name__ == "__main__":
    main()
