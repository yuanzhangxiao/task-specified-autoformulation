# Replaying and evaluating the frozen method

[Method and score definition](PHASE_C_FORMAL_FREEZE.md) · [Training from scratch](PHASE_C_FORMAL_REPLAY.md) · [CLI](../scripts/formal_evaluation/__main__.py)

The training audit uses four operations. The custodian and scorer can see
target histories. The predictor needs only code, the fitted method and the
schedule file. It cannot fit a model or read an answer key through its CLI.
Keep the expected digests in an independent record. A digest checked
against a value obtained from the same untrusted file cannot establish
provenance.

## Reproduce the 28 training presentations

Run in the project checkout at the evaluation release. The registered
environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3,
Pydantic 2.12.5 and CasADi 3.7.2. Source and package identities are checked
at execution. Numerical identity on a different machine is unverified.

The paths below name the existing isolated public training inputs and
construction output. For a clean build, follow
[all 28 presentations](PHASE_C_FORMAL_REPLAY.md#all-28-presentations)
and set `PUBLIC` and `SOURCE` to its `PUBLIC` and `OUTPUT`. Keep the
initial construction output separate from `DEST`. A Git checkout with
the registered construction commit is needed to rebuild the package.

```bash
set -e
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
PUBLIC=output/connected-rehearsal-20261222/inputs
SOURCE=output/formal-position-20261222
DEST=output/formal-freeze-training-replay
MODEL=0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1
REQUEST=86d20714ac7f538b8b592823600c855bd6aeeca6019af9ac5c47e88609e84591
ISSUED=9a3bcbba99832fc97017d9cca3657c37c10dbe66d50c72ee2ba94110353c37fc
KEY=ec83da10064996e769c016baca65cd2d299f2a79727ced220dd742799ab933b4
SCORE=1e61bf2261d12dfa6dc2406ff3be782fc5b71702a050b7f71f81b3bbcfa25251
python -m scripts.formal_evaluation freeze \
    --source "$SOURCE" --public "$PUBLIC" \
    --catalog configs/phase_c_formal_tasks_v1.json --out "$DEST/method"
python -m scripts.formal_evaluation prepare-training \
    --method "$DEST/method" --expect-method "$MODEL" \
    --public "$PUBLIC" --out "$DEST/intake"
```

The first operation verifies the recorded construction, individual edit
receipts, fallback order and model archive. It also regenerates the public
task bindings from the original inputs. The second expects one directory
per presentation, each containing only `proposer_prompt.txt` and
`train.json`. It writes `public/requests.json`, `private/outcomes.json`
and `commitments.json`. For an outcome-blind run, give the numerical
worker just `method/method.json`, `method/MODELS.zip` and
`intake/public/requests.json` with the two expected identifiers.

```bash
python -m scripts.formal_evaluation issue \
    --method "$DEST/method" --expect-method "$MODEL" \
    --requests "$DEST/intake/public/requests.json" --expect-requests "$REQUEST" \
    --out "$DEST/issued" --workers 4
```

Archive the prediction identifier and roster before giving the scorer any
outcomes. The frozen training values above allow an exact regression test.
A later evaluation must use its own externally recorded identifiers.

```bash
python -m scripts.formal_evaluation score \
    --method "$DEST/method" --expect-method "$MODEL" \
    --requests "$DEST/intake/public/requests.json" --expect-requests "$REQUEST" \
    --predictions "$DEST/issued/predictions.json" --expect-predictions "$ISSUED" \
    --outcomes "$DEST/intake/private/outcomes.json" --expect-outcomes "$KEY" \
    --out "$DEST/results"
python -m scripts.verify_formal_evaluation \
    --source "$SOURCE" --method "$DEST/method" --expect-method "$MODEL" \
    --results "$DEST/results" --expect-summary "$SCORE" --out "$DEST/verified.json"
```

Only the last command needs a prior training assessment. When using a fresh
construction folder, first run `python -m scripts.formal_tasks.assess --root "$SOURCE" --workers 1`
there. Omit that step on the existing assessed folder. The optional historical
comparison in the original assessment changes its own identifier and hence
the final verification receipt. It has no role in building the method,
issuing the forecasts or computing the frozen score.

An unchanged restart verifies the plan and resumes sealed event checkpoints.
Scoring reconstructs every target array with its exact schedule and checks
all committed results. An altered input, program, model, prediction or
checkpoint must cause a failure. Preserve old directories for audit.
A different experiment gets a new directory. A missing receipt never means
a zero error. The scoring directory contains the summary and the individual
`<packet>/scores.json` files, keyed by the `binding.public` entries of
`method.json`. It includes observed-start residuals for every successful
trajectory. `issued/predictions.json` preserves route and numerical records.

## Custodian interface for a separately authorized evaluation

Milestone 1 exercises the interface on training data only. There is no
command that automatically searches a dataset for another split.
A custodian can use [requests.separate](../scripts/formal_evaluation/requests.py)
on a single authorized, complete roster in public notation.

- `panels` maps each registered presentation to an ordered list of events.
  Each event has exactly `trajectory_id`, `time`, `inputs`, `auxiliaries`,
  `covariates` and `targets`. Event identifiers are unique per presentation.
  Times increase strictly. Inputs, auxiliary signals and target arrays have
  one value per time. Fixed covariates are scalar.
- The custodian checks that the split, number of events, event order and
  targets are those authorized. The roster commitment is essential for
  splits whose counts were unknown at training time. The interface cannot
  establish that the custodian received the complete original dataset.
- A new split can have different clocks and numbers of events. Only
  `time`, `inputs`, `auxiliaries`, `covariates` and `initial` enter each
  numerical request. The allowed initial values are the first observed
  values. Repeated identical schedules receive distinct slots. Event
  identifiers, future target values and the mapping to them stay with
  the custodian.

```python
from scripts.formal_evaluation import freeze, identity, requests

method = freeze.load(method_dir, expected_method)
public, answers = requests.separate(method, split, panels)
request_record = identity.write(public_dir / "requests.json", public)
key_record = identity.write(private_dir / "outcomes.json", answers)
```

Store the resulting `artifact_sha256` values separately. Supply only the
model and request commitments to the predictor. Submit all expected
predictions, including numerical failure records, before releasing outcomes
to the scorer. Run `issue` and `score` as above with the new split's own
commitments. The scorer validates the full prediction record before opening
the answer file. It performs no model selection. Store scores outside the
construction process. Checksums provide integrity relative to a trusted
commitment. Enforce file access through separate deployments or permissions.

## Independent checks

- [Orion's audit](../scripts/orion_freeze_audit.py) recalculates training
  scores, checks declared domains and starts, and optionally reissues
  forecasts from the earlier training review archive.
- [Interface tests](../tests/test_formal_evaluation.py) include modified
  future labels with identical starts, repeated schedules, changed
  predictions, wrong fallback routes, interrupted runs, malformed keys,
  numerical failure and a constant output. The additional split examples
  use synthetic arrays.
- [The new-task rehearsal](PHASE_C_FORMAL_REPLAY.md#a-new-example) can be
  exported with the same commands using its own formal catalog, method
  digest, requests, predictions, outcomes and scores. Do not substitute
  identifiers from the 28-presentation study.
