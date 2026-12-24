#!/bin/bash
#SBATCH --account=156264627414
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:38:00
#SBATCH --exclude=ac042,ac096,ac098
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$1"
sha256sum --check SHA256SUMS
module load GCCcore/13.2.0 Python/3.11.5
group=/scratch/group/p.nairr260351.000/$USER
hf="$group/huggingface-cache"
assets="$group/phase-c-pointwise-repair-20b-v1/assets/harmony"
image="/scratch/user/$USER/containers/vllm-openai-v0.27.1.sif"
launcher=$(command -v apptainer || command -v singularity)
tempdir=$(mktemp -d "/tmp/af-latent-$SLURM_JOB_ID.XXXXXXXX")
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
url="http://127.0.0.1:$port"
name=$(python3 -c 'import json; print(json.load(open("plan.json"))["model"])')
rev=$(python3 -c 'import json; print(json.load(open("plan.json"))["revision"])')
extra=()
case "$name" in
 oss)
    model=openai/gpt-oss-20b
    test -f "$hf/hub/models--openai--gpt-oss-20b/snapshots/$rev/config.json"
    args=("$model" --revision "$rev")
    ;;
 qwen)
    model=Qwen/Qwen3.8-27B
    src="/scratch/user/$USER/af-public-models/qwen38-$(printf '%.12s' "$rev")"
    test "$(find "$src" -name '*.safetensors' -type f | wc -l)" -eq 18
    extra=(--bind "$src:$src:ro")
    args=("$src" --served-model-name "$model" --load-format safetensors
          --reasoning-parser qwen3 --language-model-only)
    ;;
 *) exit 2 ;;
esac
setsid "$launcher" exec --nv --bind "$hf:$hf:ro,$assets:$assets:ro,$tempdir:$tempdir" \
    "${extra[@]}" \
    --env "HF_HOME=$hf,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,TIKTOKEN_ENCODINGS_BASE=$assets" \
    --env "XDG_CACHE_HOME=$tempdir,TRITON_CACHE_DIR=$tempdir/triton,TORCHINDUCTOR_CACHE_DIR=$tempdir/torch,VLLM_CACHE_ROOT=$tempdir/vllm" \
    "$image" vllm serve "${args[@]}" --host 127.0.0.1 --port "$port" \
        --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.90 \
        --generation-config vllm > "$tempdir/server.log" 2>&1 &
pid=$!
trap 'kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" || true; rm -rf -- "$tempdir"' EXIT
for tick in $(seq 1 300); do
    if curl --noproxy '*' -sf "$url/v1/models" > "$tempdir/models.json"; then break; fi
    if ! kill -0 "$pid" 2>/dev/null; then tail -n 15 "$tempdir/server.log"; exit 1; fi
    sleep 2
done
python3 -c 'import json,sys; assert [v["id"] for v in json.load(open(sys.argv[1]))["data"]]==[sys.argv[2]]' "$tempdir/models.json" "$model"
python3 worker.py "$PWD" "$url"
