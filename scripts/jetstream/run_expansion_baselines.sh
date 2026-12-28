#!/bin/bash
# Run the external baselines on the expansion packets on this Jetstream2 VM, detached
# from the login.
#
#   run_expansion_baselines.sh NAME PLANS WORKERS...
#
#   NAME     the run's directory under ~/af/runs
#   PLANS    a folder with one frozen plan per method
#   WORKERS  which processors do what, for example 0-11:programs,short 12-15x3:short
#
# The staged inputs must be at ~/af/release/expansion-baselines-v1. Repeating the command
# continues a run that was interrupted: a finished search is never repeated. The run
# belongs to one commit, and nothing else of ours may use the same processors.

set -euo pipefail

: "${AF_HOME:=${HOME}/af}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly repo
readonly py="${AF_HOME}/venv/bin/python"
readonly release="${AF_HOME}/release/expansion-baselines-v1"
readonly hosted="https://llm.jetstream-cloud.org/gpt-oss-120b"

name="${1:-}" plans="${2:-}"
[[ "${name}" =~ ^[A-Za-z0-9._-]+$ && -d "${plans}" && $# -ge 3 ]] || {
  sed -n '2,14p' "${BASH_SOURCE[0]}" >&2
  exit 2
}
shift 2
plans="$(cd "${plans}" && pwd)"
readonly root="${AF_HOME}/runs/${name}"

cd "${repo}"
export PYTHONPATH="${repo}/src" PYTHONHASHSEED=0 OMP_NUM_THREADS=1
[[ -z "$(git status --porcelain)" ]] || {
  echo "the checkout at ${repo} has local changes" >&2
  exit 2
}
[[ -f "${release}/summary.json" ]] || {
  echo "the staged inputs are not at ${release}" >&2
  exit 2
}
for other in "${AF_HOME}"/runs/*/pid; do
  [[ -f "${other}" ]] && kill -0 "$(cat "${other}")" 2>/dev/null || continue
  echo "$(basename "$(dirname "${other}")") is running as process $(cat "${other}")" >&2
  exit 2
done
curl -sf --max-time 30 -o /dev/null "${hosted}/v1/models" || {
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
"${py}" scripts/expansion_baselines.py prepare \
  --plans "${plans}" --release "${release}" --run "${root}" >"${root}/prepare.json"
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
  echo "service $(curl -s --max-time 60 -H 'Content-Type: application/json' \
    -d '{"model":"gpt-oss-120b","messages":[{"role":"user","content":"Say yes."}],"max_tokens":64,"cache":{"no-cache":true}}' \
    "${hosted}/v1/chat/completions" | "${py}" -c 'import json, sys
print(json.load(sys.stdin).get("system_fingerprint"))' 2>/dev/null || echo unknown)"
} >>"${root}/machine.txt"

nohup setsid "${py}" scripts/expansion_baselines.py work --release "${release}" \
  --run "${root}" --workers "$@" >>"${root}/runner.log" 2>&1 </dev/null &
echo "$!" >"${root}/pid"
sleep 5
if ! kill -0 "$(cat "${root}/pid")" 2>/dev/null && ! grep -q finished "${root}/runner.log"; then
  tail -n 40 "${root}/runner.log"
  echo "the run stopped at once" >&2
  exit 1
fi
echo "running ${name} as process $(cat "${root}/pid"): $(cat "${root}/prepare.json")"
echo "log ${root}/runner.log; one log per search in ${root}/logs"
