# general-skill check against a vllm openai endpoint: gsm8k, mmlu-pro, ifeval (strict prompt-level)
import json, re, sys, time, argparse, urllib.request, concurrent.futures as cf
sys.path.insert(0, "/scratch/general")
ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:8000"); ap.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
ap.add_argument("--effort", default="low"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/scratch/general/data"); ap.add_argument("--concurrency", type=int, default=128)
a = ap.parse_args()

def chat(prompt, i):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.6, "top_p": 0.95,
            "max_tokens": 32768, "seed": a.seed * 100003 + i, "chat_template_kwargs": {"reasoning_effort": a.effort}}
    req = urllib.request.Request(a.server + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for t in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.load(r)
            return d["choices"][0]["message"].get("content") or "", d["usage"]["completion_tokens"]
        except Exception as e:
            err = str(e)
    return None, 0

def load(n): return [json.loads(l) for l in open(f"{a.data}/{n}.jsonl")]
LET = "ABCDEFGHIJ"
def p_gsm(r): return r["question"] + "\n\nSolve the problem. End with a final line of the form 'Answer: <number>'."
def p_mmlu(r): return (r["question"] + "\n\n" + "\n".join(f"{LET[k]}. {o}" for k, o in enumerate(r["options"]))
                       + "\n\nChoose the correct option. End with a final line of the form 'Answer: <letter>'.")
def num(s):
    m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", s) or re.findall(r"-?[\d,]*\.?\d+", s)
    return m[-1].replace(",", "").rstrip(".") if m else None
def same(x, g):
    try: return x is not None and abs(float(x) - float(g)) < 1e-6
    except ValueError: return False
def letter(s):
    m = re.findall(r"Answer:\s*\(?([A-J])\b", s) or re.findall(r"\b([A-J])\b", s)
    return m[-1] if m else None

from ifeval import utils as ifu
res = {"effort": a.effort, "seed": a.seed, "temperature": 0.6, "top_p": 0.95, "max_tokens": 32768, "cmd": " ".join(sys.argv), "sets": {}}
for name, rows, prompt, score in [
    ("gsm8k", load("gsm8k"), p_gsm, lambda r, c: same(num(c), r["gold"])),
    ("mmlu_pro", load("mmlupro"), p_mmlu, lambda r, c: letter(c) == r["gold"]),
    ("ifeval", load("ifeval"), lambda r: r["prompt"],
     lambda r, c: bool(ifu.process_results({"key": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                                            "kwargs": r["kwargs"]}, [c])["prompt_level_strict_acc"]))]:
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        outs = list(ex.map(lambda ir: chat(prompt(ir[1]), ir[0]), enumerate(rows)))
    ok = [score(r, c) if c is not None else False for r, (c, _) in zip(rows, outs)]
    toks = [n for _, n in outs if n]
    s = {"n": len(rows), "acc": sum(ok) / len(rows), "failed": sum(c is None for c, _ in outs),
         "completion_tokens_mean": sum(toks) / max(len(toks), 1), "wall_s": round(time.time() - t0)}
    if name == "mmlu_pro":
        cat = {}
        for r, o in zip(rows, ok): cat.setdefault(r["category"], []).append(o)
        s["by_category"] = {k: round(sum(v) / len(v), 3) for k, v in sorted(cat.items())}
    res["sets"][name] = s
    with open(a.out.replace(".json", f"-{name}-preds.jsonl"), "w") as f:
        for r, (c, n), o in zip(rows, outs, ok): f.write(json.dumps({"id": r["id"], "ok": o, "tokens": n, "content": c}) + "\n")
    print(name, json.dumps(s), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
