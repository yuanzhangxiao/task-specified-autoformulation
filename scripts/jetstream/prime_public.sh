#!/bin/bash
# Prepare the public 20B files once on a fresh, dedicated Jetstream2 GPU.
# This command never creates or restarts an instance, and makes no LLM calls.
set -euo pipefail
af_id=${1:?Expected cloud instance UUID}
af_home="$HOME/af-construction"
af_image=vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967
af_revision=6cee5e81ee83917806bbde320786a8fb61efebee
[[ "$(cat /var/lib/cloud/data/instance-id)" == "$af_id" ]]
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader)" == *H100* ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
sudo -n docker info --format '{{json .Runtimes}}' |
    python3 -c 'import json, sys; sys.exit("nvidia" not in json.load(sys.stdin))'
mkdir -p "$af_home"/{hf,cache}
cd "$af_home"
exec 9>public-20b.lock
flock -n 9
if ! sudo -n docker image inspect "$af_image" >/dev/null 2>&1; then
    python3 -c 'import shutil, sys; sys.exit(shutil.disk_usage(".").free < 65 * 1024**3)'
    echo "Loading the pinned vLLM image"
    sudo -n docker pull --quiet "$af_image"
fi
echo "Checking GPU and runtime"
sudo -n docker run --pull=never --rm --runtime=nvidia --gpus all \
    --entrypoint python3 "$af_image" -c '
from importlib.metadata import version
import torch
if version("vllm") != "0.27.1" or torch.cuda.device_count() != 1:
    raise SystemExit("Unexpected vLLM or GPU count")
x = torch.ones((1024, 1024), device="cuda")
if not bool((x @ x == 1024).all()):
    raise SystemExit("CUDA test failed")
print(torch.cuda.get_device_name(0), version("vllm"))
'
echo "Fetching the pinned public model"
sudo -n docker run --pull=never --rm --user "$(id -u):$(id -g)" \
    -v "$af_home/hf:/af/hf" -e HF_HOME=/af/hf --entrypoint python3 "$af_image" -c '
from huggingface_hub import snapshot_download
import sys
snapshot_download(repo_id="openai/gpt-oss-20b", revision=sys.argv[1],
                  ignore_patterns=["original/*", "metal/*"])
' "$af_revision"
echo "Checking files against the published hashes"
python3 verify_weights.py --hf-home hf --repo openai/gpt-oss-20b \
    --revision "$af_revision" --manifest "weights.checked.json"
echo "88427074ed0a7b656a5a03413244d90a05bca73df24a187c29dd0436bca389e8  weights.checked.json" | sha256sum -c -
if [[ -e weights.json ]]; then
    cmp weights.checked.json weights.json
else
    mv weights.checked.json weights.json
fi
echo "Ready for the public batch"
