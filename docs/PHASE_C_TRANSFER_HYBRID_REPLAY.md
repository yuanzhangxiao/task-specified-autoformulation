# Reproducing the transfer comparison

See the [registration](PHASE_C_TRANSFER_HYBRID_PLAN.md) and
[mathematical method](PHASE_C_TRANSFER_HYBRID_METHOD.md). All paths below
are relative to the project. Use a new output directory for a new campaign.
Treat the study archives and inference journals as local research material.

## Public sources

Schoukens et al. describe the [Nonlinear Benchmarks platform](https://doi.org/10.1017/dce.2026.10067).
We used the documented estimation subsets in the [official Python reader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py).
The pinned archive hashes and exact raw URLs are in
[devices.py](../scripts/transfer_hybrid/devices.py). Source-specific record
layouts, sampling intervals and short public descriptions occur there.
That adapter has no control over nominations, operators, solver or thresholds.

| Recording | Reference | Input to this experiment |
|---|---|---|
| [Cascaded tanks](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks) | [Schoukens, Mattsson, Wigren and Noël](https://doi.org/10.4121/12960104) | Estimation pair `uEst, yEst` |
| [Coupled drives](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives) | Wigren and Schoukens, 2017 | `DATAUNIF`, rows 0 to 399 in each training trace |
| [Electromechanical stage](https://www.nonlinearbenchmark.org/benchmarks/emps) | Janot, Gautier and Brunot, 2019 | `DATA_EMPS`, recorded force and position |
| [Silverbox](https://www.nonlinearbenchmark.org/benchmarks/silverbox) | [Wigren and Schoukens, 2013](https://doi.org/10.23919/ECC.2013.6669201) | `SNLS80mV`, first 1,024 points of seven realizations starting in the training multisine segment |
| [Parallel Wiener–Hammerstein](https://www.nonlinearbenchmark.org/benchmarks/parallel-wiener-hammerstein) | [Schoukens, 2020](https://doi.org/10.4121/12950081) | `uEst, yEst`, 1,024 points of period one at each amplitude and phase |
| [CubeSpec mirror](https://www.nonlinearbenchmark.org/benchmarks/fine-steering-mirror) | Floren et al., 2024 | Train arrays only, 1,024 points of period one at each amplitude and realization |

The split, initialization and error units differ from the corresponding
public leaderboards. In particular there is no measured-output warm-up
for a fresh forecast. The method has to propagate from its common state
initialization. Some public downloads bundle several splits into the same
MAT file or array. The adapter restricts all study observations to the
registered estimation ranges. The official Phase C corpus is not used.

## Prepare and commit requests

Use Bash, Python 3.12, NumPy 2.3.5, SciPy 1.16.3 and the project environment.
For exact replay the same BLAS and machine also matter. The first call
below requests the six public archives if absent. Omit `--download` to
verify existing files offline. A changed payload causes an error.

```bash
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_DYNAMIC=FALSE
M=scripts.transfer_hybrid
R=output/transfer-replay
python -m "$M.fetch" "$R" --download
DESIGN=$(python -m "$M.prepare" "$R")
SOLO=$(python -m "$M.blind" "$R")
P=$(python -m "$M.campaign" "$R" "$DESIGN" | tail -1)
python -m "$M.dependency" "$R" "$P"
```

Verify `DESIGN` and `P` against the registration supplement. The blind
control reverses the case order, removes descriptions and sets the external
sample interval to one. The solver uses rates per sample. This check
requires every control search trace to agree after restoring the original
metadata. Only the conversion of the equation to physical time uses the
sample interval.

## Inference or cached replay

Each row is a single constrained request to Qwen3.8-27B at revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The two seeds use separate
batches. For a cached replay, place the corresponding `calls.jsonl`
files in the generated state job directories. Check the two command
outputs below. Place the family journals in the generated family job
directories **after** generating those exact requests. The audit checks
the request identities, order, adapter, weights and every journal entry.
A byte-for-byte replay needs the actual journals. A new inference run can
return different draws despite identical seeds, and its timing receipts
will be different.

```bash
STATES=$(python -m "$M.campaign" "$R" "$DESIGN" --audit "$P" | tail -1)
F=$(python -m "$M.campaign" "$R" "$DESIGN" --first "$STATES" | tail -1)
```

For a fresh run, `jobs/states-617` and `jobs/states-829` each contain the
sealed request file, transport, checksum manifest and ACES launcher.
On another machine with the exact weights and a local endpoint, the
transport command in each directory is `python provider.py "$PWD" "$URL"`.
Only use the loopback address accepted by the worker. After auditing
states, use the same pattern under `jobs/forms-617` and `jobs/forms-829`.
The ACES variant can enqueue the dependent requests ahead of time using
the staged `bridge/forms-...` directories on the cluster. Put each
`states-...` directory under `states` and each `forms-...` directory
under `forms`, each at the same depth under one root. The dependent
launcher regenerates only enumerated state fields after a successful
predecessor. Compare its plan to the regenerated local plan before using
the returned journal. Never send two copies of the same request.

```bash
FORMS=$(python -m "$M.campaign" "$R" "$DESIGN" --first "$STATES" --audit "$F" | tail -1)
DECISIONS=$(python -m "$M.train" "$R" "$DESIGN" "$STATES" "$FORMS" --workers 3 | tail -1)
ISSUED=$(python -m "$M.issue" "$R" "$DESIGN" "$DECISIONS")
printf '%s\n' "$DESIGN" "$STATES" "$FORMS" "$DECISIONS" "$ISSUED"
```

Stop to record these commitments before scoring. `train` resumes completed
cases and rechecks their context. Add `--redo` to recompute the numerical
search and require exactly the same files. The issuance step uses command
records and frozen coefficients. It has no interface for a test output.
No scorer can participate in ranking or revision.

## One release and reproducible summaries

```bash
SCORES=$(python -m "$M.score" "$R" "$DESIGN" "$DECISIONS" "$ISSUED" --solo "$SOLO" | tail -1)
SUMMARY=$(python -m "$M.compare" "$R" "$SCORES")
python -m "$M.report" "$R" "$SUMMARY" "$R/report"
```

The evaluator checks all prior identities, regenerates all predictions,
then opens the answer key and held-out measurements. The local report
contains a point-by-point browser, numerical tables by system, output
and event, and the selected equations with their coefficient vectors.
The plotted records are rounded for viewing. CSV scores use the complete
arrays. All three seed-paired tables use one D fit per output, charging
that fit to each seed for paired comparisons. Reusing it provides no
additional statistical replication. The 16 earlier-family simulations
use the independent generator in `scripts/orion_constructed` with new
parameters and command sequences.

The code path for this study never imports a previous fitted solution.
The model class, input interface and budgets are deliberately finite.
The procedure cannot certify transfer to arbitrary multi-output tasks,
the truth of a proposed physical interpretation, or the optimality of
a selected model.
