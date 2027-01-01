#!/bin/bash
# Run the external baselines on the expansion packets on this Jetstream2 VM, detached
# from the login.
#
#   run_expansion_baselines.sh NAME PLANS WORKERS...
#   run_expansion_baselines.sh --stop NAME
#
#   NAME     the run's directory under ~/af/runs
#   PLANS    a folder with one frozen plan per method, with one language model or none
#   WORKERS  which processors do what, for example
#            0-9:programs,short 10-13x4:expressions,short 14-15x3:short
#
# The staged inputs must be at ~/af/release/expansion-baselines-v1. Repeating the command
# continues a run that was interrupted: a finished search is never repeated. LLM-SR and
# LLM-ODE cannot resume a search that was stopped, so --stop loses what they are doing.
# The run belongs to one commit. Another run may work beside it on other processors, so
# two language models can share a machine: 0-7:programs,short and 8-15:programs,short.

set -euo pipefail

: "${AF_HOME:=${HOME}/af}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly repo
readonly py="${AF_HOME}/venv/bin/python"
readonly release="${AF_HOME}/release/expansion-baselines-v1"
readonly names='^[A-Za-z0-9._-]+$'

alive() {  # every process of a run, also searches whose supervisor is gone
  pgrep -f -- "${AF_HOME}/runs/$1([/ ]|\$)" || true
}

if [[ "${1:-}" == --stop && "${2:-}" =~ ${names} ]]; then
  for signal in TERM TERM KILL; do
    [[ -z "$(alive "$2")" ]] || { alive "$2" | xargs -r kill "-${signal}" 2>/dev/null || true; sleep 5; }
  done
  [[ -z "$(alive "$2")" ]] && echo "nothing of $2 is running" && exit 0
  echo "these processes of $2 did not stop: $(alive "$2" | tr '\n' ' ')" >&2
  exit 1
fi

name="${1:-}" plans="${2:-}"
[[ "${name}" =~ ${names} && -d "${plans}" && $# -ge 3 ]] || {
  sed -n '2,17p' "${BASH_SOURCE[0]}" >&2
  exit 2
}
shift 2
plans="$(cd "${plans}" && pwd)"
readonly root="${AF_HOME}/runs/${name}"

cd "${repo}"
export PYTHONPATH="${repo}/src" PYTHONHASHSEED=0 OMP_NUM_THREADS=1
model="$("${py}" -c 'import sys; from pathlib import Path
from autoformalism.expansion_baselines.plans import language_model
print(language_model(Path(sys.argv[1])) or "")' "${plans}")"
readonly model hosted="https://llm.jetstream-cloud.org/${model}"
[[ -z "$(git status --porcelain)" ]] || {
  echo "the checkout at ${repo} has local changes" >&2
  exit 2
}
[[ -f "${release}/summary.json" ]] || {
  echo "the staged inputs are not at ${release}" >&2
  exit 2
}
processors="$("${py}" -c 'import sys
from autoformalism.expansion_baselines.work import workers
print(*sorted({worker.processor for worker in workers(sys.argv[1:])}))' "$@")"
readonly processors
beside=0
for other in "${AF_HOME}"/runs/*/; do
  other="$(basename "${other}")"
  [[ -n "$(alive "${other}")" ]] || continue
  theirs="$(cat "${AF_HOME}/runs/${other}/processors" 2>/dev/null || true)"
  shared="$(comm -12 <(tr ' ' '\n' <<<"${processors}" | sort) <(tr ' ' '\n' <<<"${theirs}" | sort))"
  [[ "${other}" != "${name}" && -n "${theirs}" && -z "${shared}" ]] || {
    echo "${other} still has running processes: $(alive "${other}" | tr '\n' ' ')" >&2
    exit 2
  }
  beside=$((beside + 1))
done
free="$(df --output=avail -BG "${AF_HOME}" | tail -n 1 | tr -dc 0-9)"
need=7
[[ -n "${model}" ]] || need=1  # without a language model a run writes little
((free >= need + 7 * beside)) || {
  echo "only ${free} GB are free on the disk; a full run needs about 6 GB" >&2
  exit 2
}
[[ -z "${model}" ]] || curl -sf --max-time 30 -o /dev/null "${hosted}/v1/models" || {
  echo "the hosted service is not answering at ${hosted}; try again later" >&2
  exit 2
}

mkdir -p "${root}/logs"
commit="$(git rev-parse HEAD)"
if [[ -f "${root}/source_commit" && "$(cat "${root}/source_commit")" != "${commit}" ]]; then
  echo "${name} belongs to $(cat "${root}/source_commit"), not to ${commit}" >&2
  exit 2
fi
echo "${commit}" >"${root}/source_commit"
echo "${processors}" >"${root}/processors"
"${py}" scripts/expansion_baselines.py prepare \
  --plans "${plans}" --release "${release}" --run "${root}" >"${root}/prepare.json"
"${py}" scripts/expansion_baselines.py work --plan --release "${release}" \
  --run "${root}" --workers "$@"  # stops here if a kind of work has no worker
if [[ -d "${root}/pysr" && ! -f "${root}/pysr/runtime/pysr_runtime.json.sha256" ]]; then
  mkdir -p "${root}/pysr/runtime"
  JULIA_DEPOT_PATH="${AF_HOME}/julia-depot-pysr-1.5.9" \
    "${AF_HOME}/venv-classical/bin/python" scripts/check_pysr_runtime.py \
    --output "${root}/pysr/runtime/pysr_runtime.json" >/dev/null
  (cd "${root}/pysr/runtime" && sha256sum pysr_runtime.json >pysr_runtime.json.sha256)
fi
{
  echo "launch $(date -u +%FT%TZ) $*"
  echo "flavor $(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/instance-type || echo unknown)"
  echo "model $(lscpu | sed -n 's/^Model name: *//p' | head -n 1), $(getconf _NPROCESSORS_ONLN) processors"
  [[ -z "${model}" ]] || echo "service ${model} $(curl -s --max-time 60 -H 'Content-Type: application/json' \
    -d '{"model":"'"${model}"'","messages":[{"role":"user","content":"Say yes."}],"max_tokens":64,"cache":{"no-cache":true}}' \
    "${hosted}/v1/chat/completions" | "${py}" -c 'import json, sys
print(json.load(sys.stdin).get("system_fingerprint"))' 2>/dev/null || echo unknown)"
} >>"${root}/machine.txt"

touch "${root}/runner.log"
before="$(wc -l <"${root}/runner.log")"
nohup setsid "${py}" scripts/expansion_baselines.py work --release "${release}" \
  --run "${root}" --workers "$@" >>"${root}/runner.log" 2>&1 </dev/null &
echo "$!" >"${root}/pid"
for _ in $(seq 60); do  # it has begun when it says how many jobs there are
  sleep 2
  tail -n +"$((before + 1))" "${root}/runner.log" | grep -q ' jobs, .* workers' && break
  kill -0 "$(cat "${root}/pid")" 2>/dev/null || break
done
if ! tail -n +"$((before + 1))" "${root}/runner.log" | grep -q ' jobs, .* workers'; then
  tail -n 40 "${root}/runner.log"
  echo "the run did not begin (log: ${root}/runner.log)" >&2
  exit 1
fi
echo "running ${name} as process $(cat "${root}/pid"): $(cat "${root}/prepare.json")"
echo "log ${root}/runner.log; one log per search in ${root}/logs"
