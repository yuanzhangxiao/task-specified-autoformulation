# Protected fitting from public training events

December 19, 2026. This is the fitting component for a frozen development comparison. The fitting API has no benchmark selector. The evaluation unit is a whole training event. No official validation or test outcomes enter this procedure.

## Calling the fitter

```python
from pathlib import Path
from scripts.orion_fitting import fit_public
from autoformalism.research.integrated_forecast import inputs, predict

def fit_and_forecast(out, prompt, training_rows, new_events):
    choice = fit_public(Path(out), prompt, training_rows)
    if choice["model"] is None:
        return choice, None
    signals = [inputs(row) for row in new_events]
    return choice, predict(choice["model"], signals)
```

Use a fresh directory per fit. Run from an importable Python module with a main guard. Set BLAS and OpenMP to one thread each. Confirmation can launch two child processes. Ordinary fitting and subsequent recovery run serially inside a call. Require at least two unique `train_*` events with the same channel layout, represented by `trajectory_id`, `time`, `inputs`, `covariates`, `auxiliaries` and `targets`. In the development release, the public adapter renames `external_inputs` and `fixed_covariates` to the corresponding runtime fields. A caller is responsible for passing only the current complement. Row IDs and schema cannot prove data provenance.

* The default uses the public common or role-based prose reader and the joint constructor. The constructor receives training-only response requests after interpretation and the evidence checks.
* An optional trusted Python callback `constructor(responses, train, limit)` can generate an unfitted roster. Include a stable `constructor_id` digest covering its implementation and policy. Return a dictionary with a `candidates` list of specifications and equally many `provenance` records, each with `spec_sha256=content_hash(spec)`. The fitter checks the formula grammar and binding, rejects obvious fitted inputs and mutation, and preserves its ordinary admission rules. A trusted callback must generate its own defaults from these public arguments. It is arbitrary Python and cannot be sandboxed by a digest. There is no interface for importing fitted models.
* Keep the route alongside the forecast. `original` denotes ordinary admission, including successful refits. `warning` allows the existing repeated signed feature error only after agreement, active required effects and other mandatory checks pass. `abstain` includes a reason and no model. Corrupt receipts and software faults raise errors. An abstention is never counted as a numerically accurate prediction.
* `choice.json` contains the protected baseline, the final model, work, comparisons and the initial joint disposition. The latter can precede a successful recovery. See `baseline.json` for the full response evidence and `joint/decision.json` for the ordinary menu. Rerunning with identical inputs verifies the sealed receipts. Reuse never supplies another fold's fitted values.

## Eligibility and selection

1. Preserve the existing interpretation, specification and initialization checks. Restrict the guarded procedure to supported shared preparations and positive or nonnegative targets. Missing evidence for required schedule changes blocks fitting before the roster. No downstream stage can turn that into a forecast.
2. Run guarded joint fitting, one revision round, one nominated restricted response where eligible, and its protected confirmation. Protect both the original and the corrected response, including intervention phases, local directions and effects. Preserve a confirmed intervention and all strict ordinary successes. The primary defaults are two parents and 1,500 evaluations per start plus up to 500 more. `calls` controls the ordinary stages. The existing restricted and protected solvers have separate budgets.
3. With recovery enabled, the only eligible refusal is `no_eligible_fit` with sufficient schedule evidence. Rank complete rare-input parents by jointly affine block size and stable ID. Require an informative mandatory contrast with a differential target and an admissible memory alternative. Try the original and the corresponding parallel lag alternatives with conditional gain solves, rate scans, two terminal starts and guarded margins. Recheck numerical agreement, domain, effects, contrasts and public obligations before choosing an admissible forecast.
4. A newly recovered warning can trigger a pulse check. Require at least three distinct positive heights, a common normalized waveform and zero control, unchanged auxiliaries and a measured departure from proportionality. Compare nested delayed linear and quadratic readouts with synthetic domain probes. An ordinary scalar warning can instead trigger a conditional refit and bounded state feedback with optional input interactions. Feedback excludes declared directions, balances, removals, shared transfer terms and existing feedback edits. A successful original protected confirmation stays intact. For replacements, require lower mean **and** worst training event loss plus the existing protection checks. Rank passing alternatives by three parts mean to one part worst loss, then complexity and name. The prior forecast remains available throughout.
5. `recovery=False` stops after the protected baseline. Both choices are already in the default run. These are nested searches with unequal total work. Additional search is part of the treatment. See [previous recovery study](PHASE_C_RECOVERY_PANEL.md) and [protected rehearsal](PHASE_C_PROTECTED_REHEARSAL.md) for the numerical methods and prior exposure.

## Frozen training-only comparison

Use the same directory list in all three commands. Replace the root for a new experiment. A scheduler may change the worker count without changing the registered policy. Neither the model code nor the score rule examines directory names.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
public=artifacts/phase-c-development-final-v2/public
dirs=(
  "$public/phase_c_detention_coupled_noise0_v1"
  "$public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_easy_reset_v1"
  "$public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1"
  "$public/phase_c_dalla_man_t2_canonical_named_easy_rates_v1"
  "$public/phase_c_dalla_man_t2_canonical_named_hard_rates_v1"
)
root=output/orion-freeze-20261219/study
python -m scripts.orion_complements --root "$root" --workers 4 "${dirs[@]}"
python -m scripts.orion_panel lock --root "$root" --workers 2 "${dirs[@]}"
python -m scripts.orion_panel score --root "$root" "${dirs[@]}"
```

Registration verifies the training release and binds the complement hashes. Order event IDs by the digest of `["orion-whole-event-2", id]`, break ties by ID and distribute round-robin over four omissions. A fifth job fits all events. Fitting workers decode only their assigned training objects. Audit the complete comparison lock before forecasting any omitted events. Forecasts use initial target values and the known public signals. The score is post-initial MSE normalized by the fitting complement's target variances and averaged over targets and events. Retain failed forecasts and abstentions. A numerical panel pass requires full coverage, an all-training export and mean NMSE at most 0.10. Warnings, per-target checks, independent mechanism review and transfer tests are separate.

Compare error on common events, coverage gains, lost forecasts and the largest errors. Report issued-only errors for incomplete panels. This split is prospective conditional on an already studied training set. It cannot substitute for independent data. No choice is adjusted after viewing a score.

The per-job timer records elapsed wall seconds in each stage, including verification. Parallel job times overlap. Separate the guarded search counts from sensitivity work and projection rollouts. A rejected numerical attempt can fail before returning a count, so the ledger explicitly counts unmetered attempts. Timers include that work on uninterrupted first executions. They do not reconstruct time spent in a process that crashed.

## Separate amplitude check

This secondary diagnostic asks how much the largest-pulse result depends on omitting other events at the same time. It uses the same policy. It cannot replace a primary result or change a release decision. The design was added after inspecting the registered inputs and before observing any new omitted outcomes.

Group nonnegative inputs that start at zero by channel, time grid, fixed covariates, other input schedules and normalized waveform. Require a zero control under that input context. Hold out the unique global maximum height only when three distinct smaller positive heights remain in its group. If multiple channels qualify, take the largest ratio to the next peak and break ties by channel and event identifiers. The design does not match measured auxiliaries or target readings. Recovery still applies its own stricter contrast tests. A missing family of waveforms is recorded as inapplicable.

```bash
python -m scripts.orion_amplitude --root output/orion-freeze-20261219/amplitude \
  --workers 2 "${dirs[@]}"
```
