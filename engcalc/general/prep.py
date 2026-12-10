# build the general-skill sets as jsonl: gsm8k first 250, mmlu-pro 300 stratified (seed 0), ifeval first 200
import json, random, collections
from datasets import load_dataset
out = "/scratch/general/data"
g = load_dataset("openai/gsm8k", "main", split="test").select(range(250))
with open(f"{out}/gsm8k.jsonl", "w") as f:
    for i, r in enumerate(g):
        f.write(json.dumps({"id": f"gsm8k-{i}", "question": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")}) + "\n")
m = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
by = collections.defaultdict(list)
for r in m:
    by[r["category"]].append(r)
cats = sorted(by); rng = random.Random(0); n = 300
quota = {c: n // len(cats) + (1 if i < n % len(cats) else 0) for i, c in enumerate(cats)}
with open(f"{out}/mmlupro.jsonl", "w") as f:
    for c in cats:
        for r in rng.sample(by[c], quota[c]):
            f.write(json.dumps({"id": f"mmlupro-{r['question_id']}", "category": c, "question": r["question"], "options": r["options"], "gold": r["answer"]}) + "\n")
e = load_dataset("google/IFEval", split="train").select(range(200))
with open(f"{out}/ifeval.jsonl", "w") as f:
    for r in e:
        f.write(json.dumps({"id": f"ifeval-{r['key']}", "key": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}) + "\n")
print({k: v for k, v in quota.items()})
