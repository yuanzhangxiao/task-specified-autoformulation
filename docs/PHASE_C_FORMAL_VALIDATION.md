# Phase C official validation

23 December 2026 · Milestone 2 · `formal-open-loop-1`

**The frozen models forecast all 108 validation events. Mean NMSE was
0.00989615 across 28 variants and 0.00866815 across 16 numerical panels.**
Every event used the model selected on training data. No numerical
fallbacks, exclusions, refits or validation-based model choices were needed.

[Freeze](PHASE_C_FORMAL_FREEZE.md) · [Registration](../configs/phase_c_formal_evaluation_v1.json)
· [Validation receipts](../configs/phase_c_validation_receipts_v1.json)
· [Independent audit](../scripts/orion_validation_audit.py)
· [Report builder](../scripts/validation_review/)

This evaluation measures prediction conditional on a supplied formal task
and any auxiliary histories that the task permits. Earlier development work
examined some validation examples. This is the official evaluation of a fixed
method on development data. The separate test split remains closed.

## What the numbers mean

The primary score averages squared errors after the initial sample, divided
by each target's training population variance. The averages are taken over
times within a target, targets within an event, events within a variant and
finally variants. All training samples including starts determine the scales.
Validation outcomes never determine scales, coefficients, initialization
rules or model choices. The secondary score first averages presentations
within each numerical training panel and weights the panels equally.

| Registered quantity | Training | Validation |
|---|---:|---:|
| Variants / panels | 28 / 16 | 28 / 16 |
| Scored events / requested | 408 / 408 | 108 / 108 |
| Target histories | 600 | 156 |
| Scored samples | 193,440 | 48,720 |
| Mean NMSE across variants | 0.00891053 | **0.00989615** |
| Equal-panel mean | 0.00780390 | **0.00866815** |
| Equal-event mean | 0.009778 | 0.01026001 |
| Complete features | 1,679 / 2,103 | 471 / 574 |
| Individual criteria | 2,932 / 3,787 | 810 / 1,003 |
| Matched input responses | 2,165 / 2,308 | 98 / 108 |
| Designated rare responses | 5 / 8 | None eligible |
| Structural path checks passed | 28 / 28 | 28 / 28 |
| Scientific judgments unresolved | 28 / 28 | 28 / 28 |

The validation median was **0.002638 per variant** and **0.002103 per
event**. Four variants of the alien device accounted for **74.3%** of
the sum of variant NMSEs. The remaining variation is easier to see in
the full table than in the primary mean.

### All 28 validation scores

Each row groups the presentations of one numerical panel. Column A is
the named task, the functional description of the alien device, or the
single available basin description. Column B is the corresponding masked
or opaque description. A dash means the panel has only one presentation.
The final column gives the average within each panel.

| Numerical panel | Events per variant | A | B | Panel mean |
|---|---:|---:|---:|---:|
| T1 canonical easy | 4 | 0.00096754 | 0.00096754 | 0.00096754 |
| T1 canonical hard | 4 | 0.00092906 | 0.00092906 | 0.00092906 |
| T1 perturbed easy | 4 | 0.00383987 | 0.00383987 | 0.00383987 |
| T1 perturbed hard | 4 | 0.00234289 | 0.00234289 | 0.00234289 |
| T2 canonical easy | 4 | 0.00935172 | 0.00511475 | 0.00723324 |
| T2 canonical hard | 4 | 0.00847828 | 0.00847828 | 0.00847828 |
| T2 perturbed easy | 4 | 0.00708470 | 0.01017966 | 0.00863218 |
| T2 perturbed hard | 4 | 0.00293230 | 0.00293230 | 0.00293230 |
| CSTR easy | 4 | 2.12449e−8 | 1.96503e−7 | 1.08874e−7 |
| CSTR hard | 4 | 0.00027625 | 1.96503e−7 | 0.00013822 |
| Alien device easy | 4 | 0.05985634 | 0.05985634 | 0.05985634 |
| Alien device hard | 4 | 0.04305193 | 0.04305193 | 0.04305193 |
| Coupled detention, noise 0 | 3 | 0.00002669 | — | 0.00002669 |
| Coupled detention, noise 1 | 3 | 0.00011867 | — | 0.00011867 |
| Independent detention, noise 0 | 3 | 0.00002772 | — | 0.00002772 |
| Independent detention, noise 1 | 3 | 0.00011529 | — | 0.00011529 |

Twelve numerical panels appear twice. The same grouping emerged when
checking entire validation columns within their declared roles. Counting
each panel once gives 60 event entries. Some panels can also share the
target traces while providing different auxiliary signals. The 108 events
are therefore dependent. No complete validation request occurred in its
own training set. Sixteen requests repeated a training clock and external
inputs with a different remaining context.

The two presentations can specify different information. For example,
the masked T2 task requires a delayed meal path, while the named task
permits a general path. The named reactor specifies the roles used by a
scalar balance. The masked task requires the constructor to search role
assignments. Their scores measure these different supplied tasks. A
controlled test of spelling alone needs identical translated requirements.

## Where the errors matter

**An oscillation with the wrong largest peak.** The largest event error
was 0.117457 on alien-device easy `val_003` in both presentations. The
observed maximum was 6.181 at time 10.8. The forecast value there was
4.753, and its largest peak was 4.880 at 57.7. The model reproduced the
oscillations but changed their relative sizes. The 46.9 time units
between global maxima therefore overstate the phase error on each cycle.
The hard device had the larger increase
in mean error from training to validation, from 0.017723 to 0.043052.

**Peak timing versus the number of peaks.** On canonical named T2-hard
`val_001`, the main observed insulin peak was 364.47 pmol/L at minute
189. The model predicted 359.12 at minute 186. Between minutes 129
and 138, the observed value fell from 282.95 to 280.58 while the model
rose from 291.85 to 302.33. A good main peak and a low event NMSE
(0.003327) concealed a missed early dip.

The registered double-peak diagnostic looks for a prominent peak *before*
a larger global maximum, separated by a dip. In `val_002`, insulin
peaked first at minute 123 and again at 172 at a slightly lower level.
The hard model has local maxima at 120 and 166. This ordering falls
outside the double-peak diagnostic. The named easy model instead predicted
its maximum at 162, 39 minutes late, despite getting the peak height
within tolerance. These examples describe fixed curves. They introduce
no new scoring or selection criterion.

| Complete feature | Passed / applicable |
|---|---:|
| End level | 152 / 156 |
| Peak height | 110 / 136 |
| Peak timing | 116 / 136 |
| Earlier peak, dip, higher peak | 10 / 32 |
| Trough depth | 42 / 53 |
| Trough timing | 35 / 53 |
| Earlier trough, rise, lower trough | 6 / 8 |

The detector found a peak pair in 24 of the 32 forecasts where the
measured data had this pattern. Seventeen also retained the ordering on
the observed clock. Ten passed all seven criteria for timing and swing.
The detector also flagged a pair in 30 of 124 forecasts without such a
measured pair. These descriptive counts depend on the registered sampling
and prominence rules. The detector covers one ordering of local extrema.

**Inputs that validation cannot distinguish.** Seventy-two matched
schedule pairs yielded 108 output comparisons. Auxiliary histories changed
in 48 pairs. Among the 36 output comparisons with unchanged auxiliaries,
34 passed. All 108 directions agreed at the largest measured separation.
Ten comparisons exceeded the amplitude tolerance, three of which also
exceeded the response RMSE tolerance. Multiple outputs of the same event
pair and repeated presentations contribute to these counts.

Administered insulin stayed at zero in every T2 validation event. The
named canonical easy model had missed the training contrast at minute 44
(−0.093 versus +15.992 pmol/L). The hard model gave +16.002 there.
Validation cannot adjudicate either model's infusion response. Likewise,
no eligible matched pair was available for the reactor or basin tasks.
Their individual trajectories were still forecast and scored. For named
CSTR-hard the four temperature RMSEs were 0.072, 0.064, 0.168 and 0.071 K.

**Mechanism evidence.** Representing the required paths is a property of
the selected graphs. None of the supplied formal tasks registered the
observation-error model needed for a probabilistic mechanism judgment.
The 28 unresolved judgments are separate from forecast coverage.

## Integrity and replay

- The [validation custodian](../scripts/prepare_formal_validation.py)
  authenticated the development release, all 28 public packets, the
  training rows and their prompts. It preserved source order and split
  each request from its later targets. It accepts validation only.
- The deployment used the numerical sources and evaluator from commit
  `36ed7dfae63b90ba44819a0d1025a37cd54359ac` and the Milestone 1 archive.
  The predictor directory held code, the model and schedules, without
  the answer file. The separate scorer verified the complete prediction
  commitment before reading target histories. This is a local procedural
  separation of data, without a claim of independent physical custody.
- Fresh single-worker issuance and a resumed four-worker run reproduced
  the forecast file byte for byte. A second scoring run matched every
  stored score file. The [independent reconstruction](../scripts/orion_validation_audit.py)
  matched all authorized source rows, training scales, model identities,
  target and event errors, and averages. It used the registered shape
  records for diagnostic totals.
- All 136 enforced target starts agreed to within 4.45e−16 in original
  units. Of the other 20 starts, 16 algebraic disposal outputs had
  absolute discrepancies above 1e−8, up to 0.30058 mg/kg/min.
  The score excludes starts and reports them separately.
- The [equation check](../scripts/validation_review/replay.py) reconstructed
  the frozen differential equations from the input-only requests and
  matched their training exports. A three-eighths Runge–Kutta replay on
  the same internal grid differed by at most 2.47e−7 training standard
  deviations over all outputs and samples. This checks implementation
  agreement on the same equations. It does not bound error to the
  underlying physical process.

The [receipt file](../configs/phase_c_validation_receipts_v1.json) pins
the registered method, release, request, answer, predictions, score,
training comparison and independent audit. These are identifiers for a
completed evaluation. They are never used to choose equations. The launch
below replays that evaluation with the [registered environment](PHASE_C_FORMAL_EVALUATION.md).
Use the Milestone 1 `method` directory or the two verified `method/`
members of `FROZEN.zip`. The expected archive SHA-256 is
`c31662db2f264892fb9b5774a7fdb3b1743aa55d951ba0e1c11f5eca72dd5336`.

```bash
set -e
umask 077
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
BASE=output/formal-freeze-20261223/main
PUBLIC=output/connected-rehearsal-20261222/inputs
DATA=artifacts/phase-c-development-final-v2
RUN=output/formal-validation-replay
AUDIT=output/orion-validation-replay
PINS=configs/phase_c_validation_receipts_v1.json
phase_c_validation_id() { python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$PINS" "$1"; }
mkdir -p "$RUN/method"
for member in method.json MODELS.zip
do
    if [ ! -e "$RUN/method/$member" ]; then
        cp "$BASE/method/$member" "$RUN/method/$member"
    fi
    cmp "$RUN/method/$member" "$BASE/method/$member"
done
python -m scripts.prepare_formal_validation \
    --method "$RUN/method" --expect-method "$(phase_c_validation_id method)" \
    --release "$DATA" --expect-release "$(phase_c_validation_id release)" --out "$RUN/intake"
```

Pass only the deployment, the method and `requests.json` to issuance.
The prediction receipt has to match the previously recorded validation
identifier. The scorer refuses a different or incomplete batch.

```bash
python -m scripts.formal_evaluation issue \
    --method "$RUN/method" --expect-method "$(phase_c_validation_id method)" \
    --requests "$RUN/intake/public/requests.json" --expect-requests "$(phase_c_validation_id request)" \
    --out "$RUN/issued" --workers 4
python -m scripts.formal_evaluation score \
    --method "$RUN/method" --expect-method "$(phase_c_validation_id method)" \
    --requests "$RUN/intake/public/requests.json" --expect-requests "$(phase_c_validation_id request)" \
    --predictions "$RUN/issued/predictions.json" --expect-predictions "$(phase_c_validation_id predictions)" \
    --outcomes "$RUN/intake/private/outcomes.json" --expect-outcomes "$(phase_c_validation_id outcomes)" \
    --out "$RUN/results"
python -m scripts.orion_validation_audit \
    --root "$RUN" --training "$PUBLIC" --public "$DATA/public" --out "$AUDIT" \
    --expect-method "$(phase_c_validation_id method)" --expect-requests "$(phase_c_validation_id request)" \
    --expect-predictions "$(phase_c_validation_id predictions)" --expect-outcomes "$(phase_c_validation_id outcomes)" \
    --expect-summary "$(phase_c_validation_id summary)"
python -m scripts.validation_review \
    --root "$RUN" --training "$BASE" --audit "$AUDIT" \
    --receipts "$PINS" --out "$RUN/review"
```

Open `review/REPORT.html` locally. The [archive guide](../scripts/validation_review/README.md)
describes the paired observations, checks, equations and numerical exports
in `review/VALIDATION.zip`. The official archive SHA-256 is
`7d64857d79a0c88ef35892f8611705b8caa1b094bb525a5296ade55504f843f9`.
The report builder requires the full primary-only batch seen here.
If a future study has failures or fallbacks, keep the
official scorer's complete records and extend the viewer before using it.
No validation artifact should be fed back into the frozen training jobs.
