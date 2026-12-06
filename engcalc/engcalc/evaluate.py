"""Score a model served behind an OpenAI-compatible endpoint (vLLM) on engcalc items.

python -m engcalc.evaluate --model meta-models/Muse-Glimmer-30B --seed 0 --effort high --out runs/base-high-s0

The server should run with the recipe chat template and the reasoning parser, so the reasoning comes back apart
from the answer. Only the answer text is graded.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import DIFFICULTIES, TASKS, extract, make_split, part_score, score
from .check import boxed_all, last_boxed


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def request_seed(seed, item_id):
    return int.from_bytes(hashlib.sha256(f"{seed}|{item_id}".encode()).digest()[:4], "big") >> 1


def count_tokens(server, model, text, timeout):
    if not text:
        return 0
    try:
        out = post(f"{server}/tokenize", {"model": model, "prompt": text, "add_special_tokens": False}, timeout)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    return out.get("count", len(out.get("tokens", [])))


def time_left(args):
    """Seconds a request may still wait: the timeout, capped so in-flight work ends by deadline + grace."""
    if not args.deadline:
        return args.timeout
    return min(args.timeout, args.deadline + args.grace * 60 - time.time())


def ask(args, item):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": request_seed(args.seed, item["id"]),
    }
    if args.effort != "none":
        body["chat_template_kwargs"] = {"reasoning_effort": args.effort}
    t0 = time.time()
    if args.deadline and t0 > args.deadline:
        return {"id": item["id"], "error": "time budget used up"}
    for attempt in range(args.retries + 1):
        timeout = time_left(args)
        if timeout <= 0:
            return {"id": item["id"], "error": "time budget used up"}
        try:
            out = post(f"{args.server}/v1/chat/completions", body, timeout)
            break
        except (urllib.error.URLError, TimeoutError) as e:
            # past the deadline a retry would only run into the grace period
            if attempt == args.retries or (args.deadline and time.time() > args.deadline):
                return {"id": item["id"], "error": str(e)}
            time.sleep(min(2**attempt, max(0, time_left(args))))
    choice = out["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    usage = out.get("usage") or {}
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    # vllm 0.32 reports reasoning_tokens 0 even when the parser split off a reasoning text, so count it then
    if not rt and reasoning:
        t = time_left(args)
        rt = count_tokens(args.server, args.model, reasoning, t) if t > 0 else None
    return {
        "id": item["id"],
        "completion": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": rt,
        "latency_s": round(time.time() - t0, 3),
    }


def summarize(items, rows):
    """Every item counts: one with no row (failed, or cut by the time budget) is scored as wrong."""
    by_id = {it["id"]: it for it in items}
    have = {r["id"] for r in rows}
    rows = list(rows) + [{"id": it["id"], "missing": True} for it in items if it["id"] not in have]
    cells = defaultdict(list)
    for r in rows:
        it = by_id[r["id"]]
        text = r.get("completion") or ""
        r = dict(r, correct=score(it, text), part=part_score(it, text), n_parts=len(it.get("parts") or [1]))
        for key in ((it["task"], it["difficulty"]), (it["task"], "all"), ("ALL", it["difficulty"]), ("ALL", "all")):
            cells[key].append(r)

    def stats(rs):
        toks = [r["reasoning_tokens"] for r in rs if r.get("reasoning_tokens") is not None]
        comp = [r["completion_tokens"] for r in rs if r.get("completion_tokens") is not None]
        return {
            "n": len(rs),
            "acc": sum(r["correct"] for r in rs) / len(rs),
            # share of deliverables right, counted per deliverable; equals acc when every item has one answer
            "part_acc": sum(r["part"] * r["n_parts"] for r in rs) / sum(r["n_parts"] for r in rs),
            "reasoning_tokens_mean": statistics.fmean(toks) if toks else None,
            "reasoning_tokens_p90": sorted(toks)[int(0.9 * (len(toks) - 1))] if toks else None,
            "completion_tokens_mean": statistics.fmean(comp) if comp else None,
            "truncated": sum(r.get("finish_reason") == "length" for r in rs) / len(rs),
            "no_box": sum(not boxed_all(r.get("completion") or "") for r in rs) / len(rs),
            "box_unparsed": sum(
                last_boxed(r.get("completion") or "") is not None and extract(r.get("completion") or "") is None
                for r in rs
            )
            / len(rs),
            "errors": sum("error" in r for r in rs),
            "missing": sum(bool(r.get("missing")) for r in rs),
        }

    return {f"{t}/{d}": stats(v) for (t, d), v in sorted(cells.items())}


def print_table(summary):
    print(f"{'cell':28s} {'n':>5s} {'acc':>6s} {'parts':>6s} {'reas_tok':>9s} {'p90':>7s} {'out_tok':>8s} {'trunc':>6s} {'nobox':>6s} {'miss':>5s}")
    for k, s in summary.items():
        f = lambda x, w, p=0: f"{x:{w}.{p}f}" if x is not None else f"{'-':>{w}s}"  # noqa: E731
        print(
            f"{k:28s} {s['n']:5d} {s['acc']:6.3f} {s['part_acc']:6.3f} {f(s['reasoning_tokens_mean'], 9)} {f(s['reasoning_tokens_p90'], 7)} "
            f"{f(s['completion_tokens_mean'], 8)} {s['truncated']:6.3f} {s['no_box']:6.3f} {s['missing']:5d}"
        )


def main():
    ap = argparse.ArgumentParser(prog="engcalc.evaluate")
    ap.add_argument("--server", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    ap.add_argument("--model", help="served model name, default the first one /v1/models lists")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed; each request gets one derived from it and the item id")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "none"])
    ap.add_argument("--items", help="jsonl from `python -m engcalc gen`; default builds --split/--n on the fly")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--n", type=int, default=25, help="items per task and difficulty when building on the fly")
    ap.add_argument("--tasks", nargs="*", choices=sorted(TASKS))
    ap.add_argument("--difficulties", nargs="*", choices=DIFFICULTIES,
                    help="default: every level when building items, no filter on an --items file")
    ap.add_argument("--limit", type=int, help="N items spread evenly over the set, for a smoke run")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--time-budget", type=float, help="minutes; after this no new request starts, unfinished items count "
                    "as wrong and the summary is still written. keeps a run inside a hard wall-clock limit")
    ap.add_argument("--grace", type=float, default=5, help="minutes past --time-budget that in-flight requests may "
                    "still finish; after that they are cut and the run ends")
    ap.add_argument("--out", required=True, help="run dir: preds.jsonl (resumable), summary.json, config.json")
    args = ap.parse_args()
    args.server = args.server.rstrip("/")
    if args.server.endswith("/v1"):
        args.server = args.server[:-3]
    if not args.model:
        args.model = get(f"{args.server}/v1/models")["data"][0]["id"]

    if args.items:
        items = [json.loads(line) for line in open(args.items)]
        # --tasks / --difficulties narrow a file too, so one eval file serves a per-tier run
        items = [it for it in items if (not args.tasks or it["task"] in args.tasks)
                 and (not args.difficulties or it["difficulty"] in args.difficulties)]
    else:
        items = make_split(args.split, args.n, args.tasks, args.difficulties or DIFFICULTIES)
    if args.limit and args.limit < len(items):
        # an even stride, so a smoke run sees every task and difficulty rather than the first cell only
        items = [items[i * len(items) // args.limit] for i in range(args.limit)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    preds_path = out / "preds.jsonl"
    done = {}
    if preds_path.exists():
        for line in open(preds_path):
            r = json.loads(line)
            if "error" not in r:
                done[r["id"]] = r
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} items, {len(done)} already done, {len(todo)} to run on {args.server} ({args.model})", file=sys.stderr)

    t0 = time.time()
    args.deadline = t0 + args.time_budget * 60 if args.time_budget else None
    with open(preds_path, "a") as fh, ThreadPoolExecutor(args.concurrency) as pool:
        futs = [pool.submit(ask, args, it) for it in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if "error" not in r:
                done[r["id"]] = r
            if k % 50 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)}  {time.time() - t0:.0f}s", file=sys.stderr)

    ids = {it["id"] for it in items}
    rows = [r for i, r in done.items() if i in ids]
    summary = summarize(items, rows)
    summary["_meta"] = {"model": args.model, "effort": args.effort, "seed": args.seed, "missing": len(items) - len(rows),
                        "minutes": round((time.time() - t0) / 60, 2)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print_table({k: v for k, v in summary.items() if not k.startswith("_")})
    if len(rows) < len(items):
        print(f"{len(items) - len(rows)} items failed, rerun the same command to retry them", file=sys.stderr)


if __name__ == "__main__":
    main()
