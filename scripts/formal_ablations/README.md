# Reproduce the frozen model comparisons

[Results](../../docs/PHASE_C_FORMAL_ABLATIONS.md) ·
[Design](../../docs/PHASE_C_FORMAL_ABLATIONS_PLAN.md) ·
[Machine-readable plan](../../configs/phase_c_ablations_v1.json) ·
[Receipt pins](../../configs/phase_c_ablation_receipts_v1.json) ·
[Export fields](FIELDS.md)

## Verify a copy of the results

For an independent check, use Python 3.11 or later from the checkout root.
This step needs only the standard library and the downloaded archive.
It does not invoke any fitted model, read benchmark directories or contact
a model service.

```sh
python scripts/formal_ablations/verify_export.py /path/to/COMPARISONS.zip
```

The verifier checks the archive SHA-256 and every member, then recomputes
training variances and 1,416 NMSE statistics from the numerical samples.
For a standalone copy of the script, pass `--pins /path/to/phase_c_ablation_receipts_v1.json`.
The archive includes a self-contained offline `REPORT.html`, the analysis,
equations, tables and figures. The report needs no remote scripts or assets.

## Reproduce from local records

Use the environment from the [formal evaluation](../../docs/PHASE_C_FORMAL_EVALUATION.md).
The numerical method and the supplied formal tasks are fixed. The comparison
code uses the following existing inputs, which are outside Git.

| Directory | Required records |
|---|---|
| `output/formal-position-20261222` | Compiled training inputs, construction decisions, frozen fit checkpoints and replay artifacts |
| `output/formal-freeze-20261223/main` | Method, models and sealed training evaluation |
| `output/formal-validation-20261223` | Original input-only schedules, forecast receipts and scored answers, read by the appropriate step |
| `output/formal-ablations-20261223/prompts` | Training evidence and 38 original responses under `dispatch/20b/generate-responses` |
| `output/orion-controls-20261223` | Three control archives, recreated by the training commands below |

These commands reuse checked records when present. A changed source identity,
model, request or checkpoint stops reuse. Avoid simultaneous writers to a
given stage. The original CPU measurements and provider receipts are needed
for byte-identical historical records. A new timing run or generation batch
requires its own output location and independent commitments.

```sh
set -eu
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
root=output/formal-ablations-20261223
export MPLCONFIGDIR="$PWD/$root/qa/plot-cache"
pins=configs/phase_c_ablation_receipts_v1.json
```

### Training only

```sh
python -m scripts.formal_ablations.prefit --workers 4
python -m scripts.formal_ablations.stops --workers 4
python -m scripts.formal_ablations.bank_audit --workers 4
python -m scripts.formal_ablations.sites --workers 4
python -m scripts.coupled_revision.dispatch restore "$root/prompts"
python -m scripts.formal_ablations.source --workers 2

for arm in refit unprotected extra
do
  python -m scripts.orion_controls.fit "$arm" --workers 5
  python -m scripts.orion_controls.export "$arm" --workers 5
done

python -m scripts.formal_ablations.evaluate \
  frozen parent coefficients equations no_route \
  refit unprotected extra first_20b first_combined last_20b last_combined \
  --workers 4
python -m scripts.formal_ablations.cohort seal
```

- `prefit` replays both orders of the finite-menu comparison. `stops` exports
  earlier checkpoints, including the decision before new paths. `bank_audit`
  replaces the original term source with the same library and verifies the
  original choices. These checks provide independent controls for filtering
  and conditional replay.
- `sites` constructs the two decisions per presentation from the exact
  training evidence. It compares serialized requests before sharing responses.
  `dispatch restore` uses local raw receipts. It never launches a job.
  `source` verifies those receipts and runs the four menu comparisons.
  A missing physical reply blocks the study. An answered request that
  exhausted the generation limit yields an empty proposer menu.
- The [Orion controls](../orion_controls/README.md) implement the longer
  refit, removal of feature retention and one additional pass. `evaluate`
  verifies each training replay. `seal` binds all 12 methods and resource
  accounts, including the pre-fit and unchanged-menu checks.

The original generation used the ACES [quota fallback](../coupled_revision/local_job.py)
and an H100. The request digest started with `dddc8487`. Slurm accounting
confirmed a completed job after a timeout in the submission response.
Only one answer per distinct request was collected. The commands above
intentionally reuse the original responses. No connection to ACES or
resubmission is needed for this replay.

### Commit forecasts, then score

Use the checked-in pins for the historical comparison. In a separate run,
record the values printed by each stage independently before its successor.

```sh
training=$(jq -er .training "$pins")
issued=$(jq -er .issued "$pins")
scored=$(jq -er .scored "$pins")
python -m scripts.formal_ablations.cohort issue --training "$training" --workers 6
python -m scripts.formal_ablations.cohort score --training "$training" --issued "$issued"
```

The same forecast-only entry point receives the original schedules for all
policies. The answer reader requires the complete roster and verifies the
committed predictions and the training record. The primary must reproduce
the official predictions exactly. Both stages resume from sealed files.
The separation is procedural on a shared filesystem.

### Verify equations, summarize and publish

```sh
python -m scripts.formal_ablations.audit --scored "$scored"
python -m scripts.formal_ablations.reconstruction \
  --training "$training" --issued "$issued" --workers 5
python -m scripts.formal_ablations.study --scored "$scored" \
  --arithmetic "$(jq -er .arithmetic "$pins")" \
  --equations "$(jq -er .equations "$pins")"
python -m scripts.formal_ablations.collection --study "$(jq -er .study "$pins")"
python -m scripts.formal_ablations.publish --collection "$(jq -er .collection "$pins")"
python scripts/formal_ablations/verify_export.py "$root/review/COMPARISONS.zip"
```

`audit` recomputes the losses from committed numerical records.
`reconstruction` checks all 336 assignments with a second integration scheme
and stores solver equations. `study` matches criteria and responses by event
and output. `collection` joins the curves to the policy decisions. `publish`
writes only reviewed results to `review/` and rejects conflicting files.
The export verifier independently re-reads the saved CSV samples.

For the separate post-hoc sensitivity table, run

```sh
python -m scripts.formal_ablations.sensitivity "$root/review/COMPARISONS.zip"
```

This command prints CSV to standard output. It checks all 17 paired
comparisons, both splits and every removal of zero, one or two whole
numerical panels. Change is alternative minus reference. A negative value
favors the alternative. The relative columns use fractions of the retained
reference mean. `removed_at_max_relative_delta` identifies a least
favorable omission. The results document sensitivity to panel weighting.
No omission changes the recommended models.

For targeted regression tests, use the following command.

```sh
pytest -q tests/test_formal_ablation*.py tests/test_orion_controls*.py \
  tests/test_validation_review*.py
```
