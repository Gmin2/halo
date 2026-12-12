# EngiBench (AI4Engi, ACL 2026) level 1 and 2, the items whose answer is one number, against a vllm endpoint.
# graded without a judge: the reply's final number within 2% of the answer, the tolerance EngiBench's own judge
# prompt allows for calculations. the csv is fetched from github at run time and not redistributed.
import argparse
import concurrent.futures as cf
import csv
import io
import json
import re
import time
import urllib.request
from collections import defaultdict

CSV = "https://raw.githubusercontent.com/AI4Engi/EngiBench/main/Level1_2/Level1%262_dataset.csv"
GOLD = re.compile(r"^\s*\$?\s*(-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|-?\.\d+)\s*(?:\\?%|[A-Za-z°/^·*()0-9\s.$\\{}_-]*)$")
PROMPT = ("Please solve this engineering problem.\n\nProblem:\n{p}\n\nShow your working, then end with a final line of "
          "the form 'Final answer: <number>' (no units in that line).")


def gold(a):
    m = GOLD.match(a.strip().replace("×10^", "e").replace("x10^", "e"))
    try:
        return float(m.group(1).replace(",", "")) if m else None
    except ValueError:
        return None


def final_number(text):
    m = re.findall(r"Final answer:\s*\$?\s*(-?[\d,]*\.?\d+(?:[eE][-+]?\d+)?)", text or "")
    m = m or re.findall(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?", text or "")
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default=CSV, help="url or local path of Level1&2_dataset.csv")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    raw = (urllib.request.urlopen(a.csv).read().decode() if a.csv.startswith("http") else open(a.csv).read())
    rows = [r for r in csv.DictReader(io.StringIO(raw)) if gold(r["answer"]) is not None]

    def ask(i):
        body = {"model": a.model, "messages": [{"role": "user", "content": PROMPT.format(p=rows[i]["problem"])}],
                "temperature": 0.6, "top_p": 0.95, "max_tokens": 32768, "seed": a.seed * 100003 + i,
                "chat_template_kwargs": {"reasoning_effort": a.effort}}
        req = urllib.request.Request(a.server + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    d = json.load(r)
                return d["choices"][0]["message"].get("content") or "", d["usage"]["completion_tokens"]
            except Exception:
                time.sleep(5)
        return None, 0

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        outs = list(ex.map(ask, range(len(rows))))
    by = defaultdict(list)
    with open(a.out.replace(".json", "-preds.jsonl"), "w") as f:
        for r, (text, toks) in zip(rows, outs):
            g, x = gold(r["answer"]), final_number(text)
            ok = x is not None and abs(x - g) <= 0.02 * max(abs(g), 1e-9)
            for k in ("all", r["difficulty"], r["subfield"]):
                by[k].append(ok)
            f.write(json.dumps({"answer": r["answer"], "got": x, "ok": ok, "tokens": toks, "content": text}) + "\n")
    res = {"set": "EngiBench L1+L2, single-number answers", "n": len(rows), "effort": a.effort, "seed": a.seed,
           "failed": sum(t is None for t, _ in outs), "wall_s": round(time.time() - t0),
           "acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(by.items())},
           "n_by": {k: len(v) for k, v in sorted(by.items())}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
