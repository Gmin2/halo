#!/bin/bash
# in the vllm image: serve $MODEL, install the ifeval checker deps, run general.py
set -u
export HF_HOME=/hf HF_HUB_OFFLINE=1
pip install -q --no-deps /scratch/general/whl/langdetect-1.0.9.tar.gz /scratch/general/whl/immutabledict-4.3.1-py3-none-any.whl > /out/pip-$TAG.log 2>&1
pip install -q nltk >> /out/pip-$TAG.log 2>&1
python3 -c "import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)" >> /out/pip-$TAG.log 2>&1
PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat vllm serve $MODEL $REV \
  --served-model-name meta-models/Muse-Glimmer-30B --max-model-len 33792 --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --chat-template /opt/template.jinja --reasoning-parser muse_glimmer \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --max-num-seqs 128 > /out/vllm-$TAG.log 2>&1 &
until python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2>/dev/null; do
  kill -0 %1 2>/dev/null || { echo "vllm died" > /out/FAILED-$TAG; exit 1; }
  sleep 10
done
python3 /scratch/general/general.py --out /out/$TAG.json > /out/$TAG.out 2>&1 && touch /out/DONE-$TAG || touch /out/FAILED-$TAG
