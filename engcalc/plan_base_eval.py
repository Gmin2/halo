"""Dry run for the base Glimmer eval: prints the serve and runner commands for one GPU, and a rough time and cost.

python ft/engcalc/plan_base_eval.py --gpu h200
python ft/engcalc/plan_base_eval.py --gpu all --seeds 3

Nothing is launched. The estimate is a decode roofline (weights plus kv cache read once per step at a fixed share
of peak bandwidth), so treat it as a planning number and replace the token guesses with measured ones after the
first smoke run.
"""

import argparse

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"

WEIGHTS_GB = 59.6  # 55.5 GiB bf16, as loaded on the B300 baseline
FULL_LAYERS, SLIDING_LAYERS, WINDOW = 13, 39, 2048
KV_BYTES_PER_LAYER_TOKEN = 2 * 2 * 128 * 2  # k and v, 2 kv heads, head_dim 128, bf16

# name: memory GB, HBM TB/s, $/h, where
GPUS = {
    "h100": (80, 3.35, 3.95, "modal (about 10 GB kv room, long tails will cut the batch)"),
    "h200": (141, 4.8, 5.00, "hf jobs"),
    "b200": (180, 8.0, 6.25, "modal"),
    "b300": (288, 8.0, 7.10, "modal"),
    "rtx6000": (96, 1.8, 3.36, "aws g7e.2xlarge us-east-1 on demand (third party listing, check the console)"),
}

# mean output tokens per item (reasoning + answer) by effort; guesses until the smoke run measures them.
# packets carry 2-3 linked deliverables and a longer prompt, so they get their own guess.
DEFAULT_TOKENS = {"low": 800, "medium": 2000, "high": 4500}
PACKET_TOKENS = {"low": 1800, "medium": 4000, "high": 8000}
PROMPT_TOKENS = 350
LIMIT_MIN = 120  # organizers: one run of our eval on our model, one seed, grading included, engine start not counted


def kv_bytes(ctx):
    return KV_BYTES_PER_LAYER_TOKEN * (FULL_LAYERS * ctx + SLIDING_LAYERS * min(ctx, WINDOW))


def estimate(gpu, items, tokens, max_tokens, concurrency, bw_eff, overhead_min):
    mem, bw, price, _ = GPUS[gpu]
    free = mem * 0.92 - WEIGHTS_GB - 4  # gpu-memory-utilization 0.92, ~4 GB activations and graphs
    if free <= 0:
        return None
    out = {}
    for level, mean_out in tokens.items():
        ctx = PROMPT_TOKENS + mean_out / 2  # mean live context over a sequence's life
        fit = int(free * 1e9 / kv_bytes(PROMPT_TOKENS + mean_out))
        batch = max(1, min(concurrency, fit, items))
        step = (WEIGHTS_GB * 1e9 + batch * kv_bytes(ctx)) / (bw * 1e12 * bw_eff)
        tput = batch / step
        bulk = items * mean_out / tput
        # the longest answers finish alone at the end, near single-stream speed
        tail = min(max_tokens, 4 * mean_out) * (WEIGHTS_GB * 1e9 / (bw * 1e12 * bw_eff))
        secs = bulk + tail
        out[level] = {"batch": batch, "fit": fit, "tok_s": tput, "minutes": secs / 60}
    total_min = sum(v["minutes"] for v in out.values()) + overhead_min
    return out, total_min, total_min / 60 * price, free


def commands(gpu, halo_dir, out_root, seeds, max_len):
    mem = GPUS[gpu][0]
    serve = f"""docker run -d --rm --name glimmer-eval --gpus all --ipc=host -p 8000:8000 \\
  -e HF_TOKEN -v $HF_HOME:/root/.cache/huggingface -v {halo_dir}/jinja-templates:/jinja-templates:ro \\
  {IMAGE} \\
  {MODEL} --revision {REVISION} \\
  --max-model-len {max_len} --gpu-memory-utilization 0.92 --enable-prefix-caching \\
  --chat-template /{TEMPLATE} --reasoning-parser muse_glimmer \\
  --enable-auto-tool-choice --tool-call-parser muse_glimmer
# wait for: curl -s localhost:8000/health"""
    if mem < 100:
        serve += "\n# 96 GB card: if the server reports too little kv room, lower --max-model-len to 16384 first"
    runs = []
    runs.append(
        "python -m engcalc.evaluate --items data/eval.jsonl --effort high --seed 0 --limit 36 "
        f"--out {out_root}/smoke-high   # smoke: 36 items over every cell, measure tokens, check the box rate"
    )
    for s in range(seeds):
        for level in ("low", "medium", "high"):
            runs.append(
                f"python -m engcalc.evaluate --items data/eval.jsonl --effort {level} --seed {s} "
                f"--out {out_root}/base-{level}-s{s}"
            )
    return serve, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="h200", choices=[*GPUS, "all"])
    ap.add_argument("--items", type=int, default=600, help="single-answer items")
    ap.add_argument("--packet-items", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--bw-eff", type=float, default=0.6, help="share of peak HBM bandwidth decode reaches")
    ap.add_argument("--overhead-min", type=float, default=15, help="pull image, download 60 GB, load, warm up")
    ap.add_argument("--tokens", nargs=3, type=int, metavar=("LOW", "MED", "HIGH"),
                    default=list(DEFAULT_TOKENS.values()), help="mean output tokens per item per effort level")
    ap.add_argument("--packet-tokens", nargs=3, type=int, metavar=("LOW", "MED", "HIGH"),
                    default=list(PACKET_TOKENS.values()))
    ap.add_argument("--halo-dir", default="$HALO_DIR", help="halo checkout holding jinja-templates/")
    ap.add_argument("--out-root", default="runs")
    args = ap.parse_args()
    n_items = args.items + args.packet_items
    tokens = {
        level: round((args.items * a + args.packet_items * b) / n_items)
        for level, a, b in zip(DEFAULT_TOKENS, args.tokens, args.packet_tokens)
    }
    max_len = args.max_tokens + 1024

    gpus = list(GPUS) if args.gpu == "all" else [args.gpu]
    print(f"{args.items} items + {args.packet_items} packets x {args.seeds} seed(s) x 3 levels, "
          f"mean output tokens {tokens}, max_tokens {args.max_tokens}\n")
    print(f"{'gpu':8s} {'kv GB':>6s} {'level':7s} {'batch':>5s} {'tok/s':>7s} {'min':>6s}")
    for g in gpus:
        est = estimate(g, n_items, tokens, args.max_tokens, args.concurrency, args.bw_eff, 0)
        if est is None:
            print(f"{g:8s}  does not fit: {GPUS[g][0]} GB for {WEIGHTS_GB} GB of weights plus kv cache")
            continue
        per_level, eval_min, _, free = est
        for level, v in per_level.items():
            print(f"{g:8s} {free:6.0f} {level:7s} {v['batch']:5d} {v['tok_s']:7.0f} {v['minutes']:6.1f}")
        total = eval_min * args.seeds + args.overhead_min
        cost = total / 60 * GPUS[g][2]
        lo = (eval_min * 0.5 * args.seeds + args.overhead_min) / 60 * GPUS[g][2]
        hi = (eval_min * 2 * args.seeds + args.overhead_min) / 60 * GPUS[g][2]
        one = per_level["high"]["minutes"]
        fits = "fits" if one * 2 < LIMIT_MIN * 0.8 else "tight" if one < LIMIT_MIN * 0.8 else "too slow"
        print(f"{g:8s} submitted run (high, 1 seed, grading included): ~{one:.0f} min, ~{one * 2:.0f} if tokens double, "
              f"{fits} for the {LIMIT_MIN} min limit")
        print(f"{g:8s} total {total:.0f} min incl. {args.overhead_min:.0f} min setup, ~${cost:.0f} "
              f"(${lo:.0f}-${hi:.0f} if tokens are half or double) at ${GPUS[g][2]}/h, {GPUS[g][3]}\n")

    serve, runs = commands(gpus[0] if len(gpus) == 1 else "h200", args.halo_dir, args.out_root, args.seeds, max_len)
    print("# serve" + ("" if len(gpus) == 1 else " (shown for h200)"))
    print(serve)
    print("\n# run from ft/engcalc, with VLLM_SERVER_URL=http://<host>:8000")
    print("\n".join(runs))
    print("\n# stop the server when done: docker stop glimmer-eval")


if __name__ == "__main__":
    main()
