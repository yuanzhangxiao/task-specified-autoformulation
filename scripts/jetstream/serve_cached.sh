#!/bin/bash
# Run on a dedicated, already provisioned VM through the foreground SSH tunnel.
set -euo pipefail
af_id=$1
af_port=$2
af_image=$3
af_revision=$4
af_home="$HOME/af-construction"
[[ "$(cat /var/lib/cloud/data/instance-id)" == "$af_id" ]]
[[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c H100)" == 1 ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
exec 9>"$af_home/public-20b.lock"
flock -n 9
cd "$af_home"
# Pinned listing from the previously verified public Hugging Face snapshot.
echo "88427074ed0a7b656a5a03413244d90a05bca73df24a187c29dd0436bca389e8  weights.json" | sha256sum --quiet -c -
python3 - "$af_revision" <<'PY'
import hashlib, json, pathlib, sys
manifest = json.loads(pathlib.Path("weights.json").read_text())
snapshot = pathlib.Path("hf/hub/models--openai--gpt-oss-20b/snapshots") / sys.argv[1]
files = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
if manifest["revision"] != sys.argv[1] or files != set(manifest["files"]):
    sys.exit("Unexpected snapshot")
for name, expected in manifest["files"].items():
    path = snapshot / name
    if "sha256" in expected:
        kind, digest = "sha256", hashlib.sha256()
    else:
        kind = "git_blob"
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != expected[kind]:
        sys.exit("Modified snapshot")
PY
af_cid=$(sudo -n docker run --pull=never --rm -d --runtime=nvidia --gpus all \
    --ipc=host -p "127.0.0.1:$af_port:8000" \
    -v "$af_home/hf:/af/hf:ro" -v "$af_home/cache:/af/cache" \
    -e HF_HOME=/af/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e XDG_CACHE_HOME=/af/cache -e VLLM_CACHE_ROOT=/af/cache/vllm \
    -e TORCHINDUCTOR_CACHE_DIR=/af/cache/torch -e TRITON_CACHE_DIR=/af/cache/triton \
    "$af_image" --model openai/gpt-oss-20b --revision "$af_revision" \
    --host 0.0.0.0 --port 8000 --max-model-len 16384 \
    --max-num-seqs 1 --gpu-memory-utilization 0.90)
trap 'sudo -n docker stop -t 5 "$af_cid" >/dev/null || true' EXIT
for ((i=0; i<180; i++)); do
    [[ "$(sudo -n docker inspect -f '{{.State.Running}}' "$af_cid")" == true ]]
    if curl --noproxy '*' -fs --max-time 3 "http://127.0.0.1:$af_port/health" >/dev/null; then
        echo ready
        read -r -t 1800 _ || true
        exit 0
    fi
    sleep 2
done
exit 1
