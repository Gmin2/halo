"""Base eval of Muse Glimmer 30B on Modal: vLLM and engcalc.evaluate in one B200 container.

MODAL_CONFIG_PATH=... modal run ft/engcalc/modal_eval.py --plan smoke
MODAL_CONFIG_PATH=... modal run ft/engcalc/modal_eval.py --plan full

Weights stay in the glimmer-weights volume, run dirs in engcalc-runs (preds.jsonl resumes, so a rerun of the same
plan only asks what is missing). The function timeout and each run's --time-budget bound the spend; the app stops
when the local entrypoint returns or is interrupted.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# the module is imported again inside the container as /root/modal_eval.py, where the repo paths do not exist
REPO = HERE.parents[1] if modal.is_local() else HERE
HALO_DIR = REPO / "reference" / "halo"
VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"  # Dockerfile.vllm's ENV PYTHONPATH
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MAX_TOKENS = 32768

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    # the image ships python3 only; modal looks for python to find the interpreter version
    .run_commands('command -v python || ln -s "$(command -v python3)" /usr/local/bin/python')
    # the image's PYTHONPATH (its vllm patches) hides modal's client deps, so clear it here and give it back to
    # the vllm process alone
    .env({"PYTHONPATH": "", "HF_HOME": "/weights/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_file(HALO_DIR / TEMPLATE, "/opt/template.jinja")
    .add_local_dir(HERE / "engcalc", "/opt/engcalc/engcalc")
    .add_local_file(HERE / "data" / "eval.jsonl", "/opt/engcalc/data/eval.jsonl")
    .add_local_file(HERE / "data" / "real.jsonl", "/opt/engcalc/data/real.jsonl")
    # built locally first: python -m engcalc gen --split train --n-by-diff easy=40 medium=60 hard=150 expert=300
    #   --exclude data/eval.jsonl data/real.jsonl --out data/train.jsonl (deterministic, not committed)
    .add_local_file(HERE / "data" / "train.jsonl", "/opt/engcalc/data/train.jsonl")
    # built locally with python -m engcalc.general (pinned oasst2 + gsm8k revisions), not committed
    .add_local_file(HERE / "data" / "general.jsonl", "/opt/engcalc/data/general.jsonl")
)
weights = modal.Volume.from_name("glimmer-weights", create_if_missing=True, version=2)
runs = modal.Volume.from_name("engcalc-runs", create_if_missing=True, version=2)
app = modal.App("engcalc-base-eval", image=image)

PLANS = {
    # effort levels x seeds; smoke spreads 36 items over every cell
    # timeout_min is the function's hard stop, the spend cap at B200 rates (~$6.25/h): smoke ~$3, full ~$21
    "smoke": {"limit": 36, "levels": ["low", "medium", "high"], "seeds": [0], "budget_min": 12, "timeout_min": 30},
    # the expert tier on fresh dev items (not the eval), every level, to tune difficulty without looking at the eval
    "expert": {"limit": None, "levels": ["low", "medium", "high"], "seeds": [0], "budget_min": 12, "timeout_min": 30,
               "source": ["--split", "dev", "--n", "25", "--difficulties", "expert"]},
    # worked examples from public manuals, its own column
    "real": {"limit": None, "levels": ["low", "medium", "high"], "seeds": [0], "budget_min": 12, "timeout_min": 30,
             "source": ["--items", "/opt/engcalc/data/real.jsonl"]},
    "full": {"limit": None, "levels": ["low", "medium", "high"], "seeds": [0, 1, 2], "budget_min": 40,
             "timeout_min": 200},
    # a trained checkpoint: the submitted low-effort eval over 3 seeds, then one high run (~1h, ~$8)
    "trained": {"limit": None, "runs": [("low", 0), ("low", 1), ("low", 2), ("high", 0)], "budget_min": 40,
                "timeout_min": 100},
}


def wait_healthy(proc, timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with {proc.returncode} before it was healthy")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError(f"vllm not healthy after {timeout_s}s")


@app.function(gpu="B200", timeout=3 * 3600, volumes={"/weights": weights, "/runs": runs})
def evaluate(plan: str, tag: str, concurrency: int = 128, model_path: str = ""):
    spec = PLANS[plan]
    t0 = time.time()
    # a merged checkpoint on the runs volume, served under the base name so the run configs read alike
    source = [model_path, "--served-model-name", MODEL] if model_path else [MODEL, "--revision", REVISION]
    serve = [
        "vllm", "serve", *source,
        "--max-model-len", str(MAX_TOKENS + 1024), "--gpu-memory-utilization", "0.92", "--enable-prefix-caching",
        "--chat-template", "/opt/template.jinja", "--reasoning-parser", "muse_glimmer",
        "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--max-num-seqs", str(concurrency),
    ]
    log = open("/tmp/vllm.log", "w")
    proc = subprocess.Popen(serve, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": VLLM_PYTHONPATH})
    timings = {}
    try:
        timings["startup_s"] = round(wait_healthy(proc, 40 * 60), 1)
        weights.commit()
        cells = spec.get("runs") or [(level, seed) for seed in spec["seeds"] for level in spec["levels"]]
        for level, seed in cells:
            out = f"/runs/{tag}/{plan}-{level}-s{seed}"
            cmd = [
                sys.executable, "-m", "engcalc.evaluate", "--server", "http://127.0.0.1:8000",
                *spec.get("source", ["--items", "/opt/engcalc/data/eval.jsonl"]), "--effort", level, "--seed", str(seed),
                "--max-tokens", str(MAX_TOKENS), "--concurrency", str(concurrency),
                "--time-budget", str(spec["budget_min"]), "--grace", "3", "--out", out,
            ]
            if spec["limit"]:
                cmd += ["--limit", str(spec["limit"])]
            t1 = time.time()
            subprocess.run(cmd, cwd="/opt/engcalc", check=True)
            timings[f"{level}-s{seed}"] = round(time.time() - t1, 1)
            runs.commit()
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print(Path("/tmp/vllm.log").read_text()[-3000:])
    timings["total_s"] = round(time.time() - t0, 1)
    summaries = {}
    for d in sorted(Path(f"/runs/{tag}").glob(f"{plan}-*")):
        summaries[d.name] = json.loads((d / "summary.json").read_text())
    return {"timings": timings, "summaries": summaries}


def start_vllm(concurrency):
    serve = [
        "vllm", "serve", MODEL, "--revision", REVISION,
        "--max-model-len", str(MAX_TOKENS + 1024), "--gpu-memory-utilization", "0.92", "--enable-prefix-caching",
        "--chat-template", "/opt/template.jinja", "--reasoning-parser", "muse_glimmer",
        "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--max-num-seqs", str(concurrency),
    ]
    log = open("/tmp/vllm.log", "w")
    proc = subprocess.Popen(serve, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": VLLM_PYTHONPATH})
    return proc, log


def run_eval(items_path, effort, seed, out, concurrency, extra=()):
    cmd = [sys.executable, "-m", "engcalc.evaluate", "--server", "http://127.0.0.1:8000", "--items", items_path,
           "--effort", effort, "--seed", str(seed), "--max-tokens", str(MAX_TOKENS), "--concurrency", str(concurrency),
           "--out", out, *extra]
    t0 = time.time()
    subprocess.run(cmd, cwd="/opt/engcalc", check=True)
    return round(time.time() - t0, 1)


# rejection sampling over data/train.jsonl: engcalc.rs.run_stages, the same code the local dry run tests
@app.function(gpu="B200", timeout=4 * 3600, volumes={"/weights": weights, "/runs": runs})
def sample(tag: str, concurrency: int = 256):
    sys.path.insert(0, "/opt/engcalc")
    from engcalc.rs import run_stages  # noqa: PLC0415  only importable inside the image

    proc, log = start_vllm(concurrency)

    def run(items_path, effort, seed, out, extra):
        secs = run_eval(str(items_path), effort, seed, str(out), concurrency, extra)
        runs.commit()
        return secs

    try:
        startup = round(wait_healthy(proc, 40 * 60), 1)
        weights.commit()
        timings = run_stages("/opt/engcalc/data/train.jsonl", f"/runs/{tag}", run,
                             general_path="/opt/engcalc/data/general.jsonl")
        timings["startup_s"] = startup
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print(Path("/tmp/vllm.log").read_text()[-3000:])
    return timings


@app.function(timeout=600)
def probe():
    """CPU-only check of the image: which python runs modal, and does vllm still start with its own."""
    out = {}
    env = {**os.environ, "PYTHONPATH": VLLM_PYTHONPATH}
    for cmd in ("which python python3 vllm", "ls /opt/vllm_patches /opt/nccl_compat", "python --version",
                "vllm --version", "python -c 'import sitecustomize, sys; print(sitecustomize.__file__)'"):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
        out[cmd] = (r.stdout + r.stderr).strip()[-500:]
    return out


@app.local_entrypoint()
def main(plan: str = "smoke", tag: str = "", concurrency: int = 128, model_path: str = ""):
    if plan == "probe":
        print(json.dumps(probe.remote(), indent=2))
        return
    if plan == "rs":
        # hard stop ~$19 at B200 rates (base-v2 billed $7.6/h); stages resume from the run dirs, so a cut run can be
        # continued
        res = sample.with_options(timeout=int(2.5 * 3600)).remote(tag or "rs-v1", 256)
        print(json.dumps(res, indent=2))
        return
    tag = tag or time.strftime("%Y%m%d-%H%M")
    res = evaluate.with_options(timeout=PLANS[plan]["timeout_min"] * 60).remote(plan, tag, concurrency, model_path)
    out = REPO / "tmp" / "claude" / "ft-modal" / f"{tag}-{plan}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["timings"], indent=2))
    for name, s in res["summaries"].items():
        a = s["ALL/all"]
        print(f"{name:22s} acc {a['acc']:.3f} parts {a['part_acc']:.3f} reas_tok {a['reasoning_tokens_mean']} "
              f"out_tok {a['completion_tokens_mean']} trunc {a['truncated']:.3f} nobox {a['no_box']:.3f} "
              f"miss {a['missing']}")
    print(f"saved {out}")
