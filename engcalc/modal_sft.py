"""LoRA SFT of Muse Glimmer 30B on the engcalc rows, one Modal B300, halo's own scripts/training/sft.py.

MODAL_CONFIG_PATH=... modal run ft/engcalc/modal_sft.py --rows ft/engcalc/data/sft-v1.jsonl --tag sft-v1 --max-steps 3
MODAL_CONFIG_PATH=... modal run ft/engcalc/modal_sft.py --rows ft/engcalc/data/sft-v1.jsonl --tag sft-v1

The rows go up with the call (they are not in the image), the config is configs/sft-glimmer-engcalc-lora.yaml with
the dataset pointed at that local file, and the adapter lands in the engcalc-runs volume under /runs/<tag>/adapter
where the eval container can serve it. Weights come from the halo-glimmer-cache volume the B300 baseline filled.
"""

import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if modal.is_local() else HERE
HALO_SRC = REPO / "reference" / "halo"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .add_local_dir(HALO_SRC, "/workspace/halo", ignore=[".git", "**/__pycache__", "checkpoints"])
    .add_local_file(HERE / "configs" / "sft-glimmer-engcalc-lora.yaml", "/workspace/engcalc-lora.yaml")
)
cache = modal.Volume.from_name("halo-glimmer-cache", create_if_missing=True)
runs = modal.Volume.from_name("engcalc-runs", create_if_missing=True, version=2)
app = modal.App("engcalc-sft", image=image)


# one epoch of ~8M tokens at the measured ~4.3k tokens/s is about 35 min; the timeout is the spend cap
@app.function(gpu="B300", cpu=16, memory=128 * 1024, timeout=90 * 60, volumes={"/cache": cache, "/runs": runs})
def train(rows: bytes, tag: str, max_steps: int = -1):
    import os
    import subprocess
    import time

    import yaml

    out = Path(f"/runs/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    data = out / "rows.jsonl"
    data.write_bytes(rows)
    cfg = yaml.safe_load(open("/workspace/engcalc-lora.yaml"))
    cfg["dataset"] = [str(data)]
    cfg["output_dir"] = str(out / "train")
    if max_steps > 0:
        cfg.update(max_steps=max_steps, eval_strategy="no", save_strategy="no")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # the mounted source, not the halo the image was built with
    env = dict(os.environ, PYTHONPATH="/workspace/halo", HF_HOME="/cache/hf", HF_HUB_ENABLE_HF_TRANSFER="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TMPDIR="/tmp")
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        proc = subprocess.Popen(["python", "scripts/training/sft.py", str(out / "config.yaml")], cwd="/workspace/halo",
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            if "loss" in line or "Error" in line or "error" in line:
                print(line.rstrip()[:400], flush=True)
        code = proc.wait()
    secs = round(time.time() - t0, 1)
    runs.commit()
    if code:
        tail = (out / "train.log").read_text()[-4000:]
        raise RuntimeError(f"sft exited {code} after {secs}s\n{tail}")
    files = sorted(str(p.relative_to(out)) for p in (out / "train").rglob("*") if p.is_file())
    return {"seconds": secs, "files": files[:40]}


# vLLM has not served Glimmer adapters (halo refuses adapter sync there), so the eval serves a merged checkpoint;
# --streaming folds shard by shard on the CPU with no model loaded
@app.function(cpu=8, memory=64 * 1024, timeout=60 * 60, volumes={"/cache": cache, "/runs": runs})
def merge(tag: str, checkpoint: str = ""):
    import os
    import subprocess

    train_dir = Path(f"/runs/{tag}/train")
    ckpts = sorted(train_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    adapter = train_dir / checkpoint if checkpoint else ckpts[-1]
    out = Path(f"/runs/{tag}/merged")
    env = dict(os.environ, PYTHONPATH="/workspace/halo", HF_HOME="/cache/hf", TMPDIR="/tmp")
    subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter),
                    "--output_dir", str(out), "--streaming"], cwd="/workspace/halo", env=env, check=True)
    runs.commit()
    return {"adapter": str(adapter), "files": sorted(p.name for p in out.iterdir())}


# merged weights at the repo root so `vllm serve <repo>` works, the adapter and the train config beside them
@app.function(cpu=8, memory=32 * 1024, timeout=120 * 60, volumes={"/runs": runs})
def upload(tag: str, repo: str, checkpoint: str):
    from huggingface_hub import HfApi

    api = HfApi()
    base = Path(f"/runs/{tag}")
    api.upload_folder(repo_id=repo, folder_path=str(base / "merged"), commit_message=f"{tag} merged")
    api.upload_folder(repo_id=repo, folder_path=str(base / "train" / checkpoint), path_in_repo="adapter",
                      ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth", "trainer_state.json"],
                      commit_message=f"{tag} lora adapter {checkpoint}")
    api.upload_file(repo_id=repo, path_or_fileobj=str(base / "config.yaml"), path_in_repo="adapter/train-config.yaml")
    return sorted(api.list_repo_files(repo))


@app.local_entrypoint()
def main(rows: str = "", tag: str = "", max_steps: int = -1, merge_only: bool = False, checkpoint: str = "",
         hf_repo: str = ""):
    if hf_repo:
        token = (Path.home() / ".cache" / "huggingface" / "token").read_text().strip()
        fn = upload.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": token})])
        print(json.dumps(fn.remote(tag, hf_repo, checkpoint or "checkpoint-153"), indent=1))
        return
    if merge_only:
        print(json.dumps(merge.remote(tag, checkpoint), indent=1))
        return
    blob = Path(rows).read_bytes()
    n = blob.count(b"\n")
    print(f"{rows}: {n} rows, sha256 {hashlib.sha256(blob).hexdigest()[:12]}")
    print(json.dumps(train.remote(blob, tag, max_steps), indent=1))
