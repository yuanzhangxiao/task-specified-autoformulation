# Language models in equation discovery

The [frozen revision method](PHASE_C_VERIFICATION_REVISION_FREEZE.md) can revise a graph after fitting. Its verifier tells a deterministic editor which scientific checks failed. The editor fixes both batches of candidates before fitting either batch. The model supplies four initial graph proposals in the hybrid comparison. No further model request occurs there.

The optional `--llm-feedback` experiment lets the model revise its proposal after seeing training evidence, up to twice. Both versions can run on one machine or alternate between a model service and a fitting machine. Which computer runs a stage has no effect on what can trigger a revision.

The separate [functional revision](PHASE_C_FUNCTION_REVISION.md) adds
`--function-expansion` to either hosted mode. It can request a new analytic
operation once the ordinary graph search, coefficient refit and deterministic
function search leave evidence of a repeated error. Use both flags for both
kinds of feedback. The table below describes the original budgets before
that optional stage.

| Discovery fit mode | Initial language requests | Later language requests | Numerical work per task |
|---|---:|---:|---|
| Original command without `--model` | 0 live, 0 or 4 historical sketches in the request | 0 | Up to 40 initial starts, then 0 or 20 starts |
| `--model ID` | 4 | 0 | Same limits |
| `--model ID --llm-feedback` | 4 | 0, 1 or 2 | Same limits |

Every start has the original cap of 108 objective evaluations. The separate coefficient-only control, if requested with `--with-controls`, has its own budget. It is available for the fixed comparison. Hosted fits use the default `--order static`. The older `--order feedback` changes deterministic ordering and does not call an LLM.

## Matched settings

The shared [settings file](../configs/discovery_language_models_v1.json) supplies the exact model IDs, URLs, thinking requests and fresh-draw policy. Run `python scripts/run_experiment.py discover llm-settings` to print the configuration and its raw SHA-256. Match the service, model ID and thinking policy across methods. Preserve each method's prompt, API, number of answers, temperature, output cap and budget across model substitutions. Report any unsupported combination.

| Model ID | Requested thinking | Additional field for this model |
|---|---|---|
| `gpt-oss-120b` | Service default | None |
| `gemma-4-31b-it` | Service default | None |
| `qwen4-35b-a3b` | Off | `{"chat_template_kwargs":{"enable_thinking":false}}` |

Discovery sends Chat Completions with one answer per request, temperature 0.7, 1,760 output tokens, strict JSON schema, no explicit top-p and `"cache":{"no-cache":true}`. The four different [public instructions](../scripts/feedback_paths/questions.py) have slot IDs 617, 829, 1063 and 1237. A sampling seed is the slot ID plus 10,000 times the repetition index (0, 1 or 2). Initial prompts depend only on public text and formal roles. A supplied cited reading stays fixed across all conditions. The optional later slots use 5001 and 5002 with the same offset.

The planned nine-system comparison has 108 initial requests per model, 324 in total. Compare repetitions within each system and report failures and actual work. The feedback experiment changes the language budget and which candidates compete for fitting. Report it separately. For a paired test of the feedback effect, import the **same** initial reply bundle into both runs, in different directories. A sampling seed alone cannot guarantee identical service responses.

See the [Jetstream2 API](https://docs.jetstream-cloud.org/inference-service/api/), [service status and throttling](https://docs.jetstream-cloud.org/inference-service/status/) and [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B). These are requested settings. Confirm the endpoint accepts the schema, seeds and model options before a real run. The absence of a reasoning field cannot establish that thinking was off.

## Run one task

Use the [standard training packet and cited request](PHASE_C_DISCOVERY_INTERFACE.md). For the hosted interface set `sketches` to `[]` in the request. Leave a historical cached request intact. Use a fresh output directory per packet, profile, repetition and policy.

The examples below use one existing public training packet. Substitute a different public packet and its own request as needed. Use the project Python environment in the checkout root. The first command below starts offline.

```bash
set -euo pipefail
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
discover_task() { python scripts/run_experiment.py discover "$@"; }
entry=output/mechanism-integration-20261228/entry
key=packet_52ca5ef9cff2925b
packet="$entry/inputs/$key"
request="$entry/requests/algorithm/$key.json"
model=gpt-oss-120b
rep=0
run=output/hosted-discovery/"$key"/"$model"/r"$rep"/feedback
fit_args=(fit "$packet" "$request" "$run" --model "$model" --repetition "$rep" --llm-feedback)
discover_task "${fit_args[@]}"
```

For the matched fixed method, omit `--llm-feedback` and change `run` to its own directory before defining the array. With no local reply the command prints `status=awaiting_responses`, a turn number, `plan` and `plan_sha256`. This is a resumable pause. A plan for the four initial invitations can also be made in advance, using a directory with just `task.json` and `proposer_prompt.txt` or the complete training packet.

```bash
discover_task llm-plan "$packet" "$run-public.json" --model "$model" --repetition "$rep"
```

### Choose one delivery path

* **Direct access.** On a machine with access to the service and the numerical dependencies, `discover_task "${fit_args[@]}" --live` permits all necessary calls, fits and checks in one run. An already accepted reply is reused.
* **Two machines.** Copy only the pending plan to the worker. Pass its externally retained digest as `plan_pin`. For an advance plan use its returned `artifact_sha256`. The worker needs Python 3.11+, the same `scripts/discovery_llm/{__init__,protocol,collect}.py` and the same settings JSON under `configs/`. Keep these paths relative to its working directory. No solver installation, task files or training trajectories are needed there.

On the worker, set `plan_file` and `plan_pin` to the transferred file and the digest printed by the fitting machine. This command permits network requests. Keep the worker directory for audit.

```bash
python3 -m scripts.discovery_llm.collect "$plan_file" "$plan_pin" "cache/$plan_pin" --live
```

Copy the returned `responses.json` back to the fitting machine. Set `reply_file` to its local path and `reply_pin` to the worker's returned `artifact_sha256`. The digest covers the canonical payload. Record it separately from the file.

```bash
discover_task "${fit_args[@]}" --reply "$reply_file" "$reply_pin"
```

If another plan is returned, repeat the transfer with that plan and the **same fit directory**. The fitter reuses earlier receipts. A later plan binds the preceding numerical checkpoint. Repeating `--reply FILE PIN` also supports replaying several completed turns in one command.

Verify a complete run offline with `discover_task "${fit_args[@]}" --verify`. On the worker, repeat the collection command without `--live` to verify all reservations and attempts. Use the final fit's `artifact_sha256` and `interpretation` with the ordinary `discover review` and `discover forecast` commands. Forecasting has no language stage.

## What feedback can change

1. Fit the ordinary construction pool and check the numerical and scientific requirements. Missing measurements, unresolved proof obligations alone, unsupported readouts and lack of an eligible parent do not trigger an LLM repair.
2. When a graph edit is warranted, the first follow-up sees the public task, rounded normalized equations, binding checks and their disposition, training NMSE, worst event NMSE by output and signed and RMS errors at observed maxima, minima and ends. Errors use fitting-set standard deviations. No training event IDs, observation rows, withheld outcomes or extra sensor results enter the request. The summaries and equations are training-derived information, so transfer them only to an approved service.
3. Each batch has five pairs of starts. A legal, new, order-compatible proposal may replace the last deterministic pair. Invalid, truncated or duplicate proposals consume the invitation and leave that pair in place. A valid candidate can still fail fitting or admission.
4. Before batch two, inspect the protected interim winner. If it is the original parent or an eligible first-batch descendant and still has an actionable issue, ask again. This request also carries the first proposal's disposition, its validated structure when available and the ten first-batch outcomes. Free-form explanations from the model never enter a later prompt. The deterministic pairs remain in their original order.
5. Reuse the original fit checks, protection of binding findings, accuracy band and selection. A revision from a first-batch parent also has to preserve its immediate ancestor's findings. Keep every failed invitation in the accounting. Scientific support is conditional on the supplied reading. Naming a hidden state never establishes its material identity.

## Audit and failure behavior

Each turn has a plan, a reply bundle and an acceptance receipt under `language/<turn>/`. The worker logs each reservation before sending, then the status, elapsed time, final answer, finish reason, available token counts, response ID, model ID and fingerprint. Private reasoning fields are discarded. The worker is serial. Only explicit HTTP 429 refusals are retried, up to five attempts total per draw. An interrupted or ambiguous delivery stops for inspection. Do not restart it in another directory to obtain a replacement draw.

The client checks model identity, observed contradictions of the thinking setting, cache-hit headers, schema, request digests, response IDs and transfer ancestry. File hashes detect discrepancies against independently saved commitments. They do not authenticate a dishonest provider. Local attempt records remain necessary to audit a remote worker.

The `language` section of `result.json` and `discover review` identifies the actual profile, invitations, replacements and selected slots. Older internal labels `qwen` and `qwen_edit` refer to the historical source categories. Use the normalized `initial_sources` and provider record. A matching sketch can describe the same structure as a deterministic nomination. This match alone does not assign causal credit to the language model. Language suggestions are recorded separately from the scientific interpretation.

## Check the interface offline

Run `python -m pytest -q tests/test_discovery_llm_*.py` in the project environment. The [positive control](../tests/test_discovery_llm_loop.py) uses a synthetic instrument and a scripted responder that knows its equation. The responder gives the right graph only after seeing the unresolved check. The test requires the graph to be fitted, pass the normal guards and win selection within the 20 revision starts. It also checks that the resolved case uses no second follow-up. [Other controls](../tests/test_discovery_llm_runner.py) cover a second request that uses the first ten results, duplicate proposals, cases needing further evidence and unchanged nominations across identical answers from different producer profiles.

All provider answers in these tests are artificial. They exercise the exchange and optimizer, leaving endpoint compatibility and model performance for a live comparison.
