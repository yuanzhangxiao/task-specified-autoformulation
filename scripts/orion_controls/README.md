# Training controls for the formal comparison

The three policies use the compiled public training inputs and the corresponding
frozen construction in `output/formal-position-20261222`. They are independent
comparisons. No arm selects among the other controls.

## Fixed rules

- **refit** starts from the constructed numerical parent. It repeats the
  protected coefficient stages of sizes 2, 3 and 3, then tries four further
  coefficient stages of sizes 3, 3, 2 and 2. A common ledger skips repeated
  proposals from the same state, solver mode and coordinate subset. Up to
  two response-directed refits follow a remaining informative error. The
  final rule has the same parameter count and no new term or route. This
  matches the primary ceiling of 20 slots. The actual work may differ.
- **unprotected** runs the original connected policy in a separate process
  per active worker. Its synchronous, scoped override disables the individual
  shape-loss veto after checking that both reports use the same tests.
  The override also applies to simplification and response recovery, then
  restores the original comparator. The numerical objective, response and
  reversal protections, repeated-error checks, graph guards and budgets
  remain in force. Changed intermediate decisions can affect later proposals.
  This comparison measures removal of one veto, with other checks still able
  to preserve some features.
- **extra** starts from the exact frozen joint winner with the original
  commitments. It runs the [single feature pass](../../docs/PHASE_C_FEATURE_LAST_PASS.md).
  For each of g complete feature groups missed on at least two events, try
  a targeted refit. If none qualifies, allow at most one term and one
  additional input route per group. The upper budget is 3g slots with at
  most one adopted change. A structural winner must still lower mean error
  on each integration grid after excluding its most helpful event, keeping
  coefficients fixed. This is a training sensitivity check. The reported
  extra work excludes construction and the preceding frozen joint fit.

Each slot has up to 36 callbacks and three checkpoint audits. Empty
opportunities and exhausted coordinate sets count as slots. One or more
callbacks make an attempt. There are no additional model generation calls.
Models outside the adapter's scope retain the original recommendation.

## Run or resume

In the project checkout use the frozen Python environment and the same
numerical runtime as the formal training run. These commands run sequentially.

```sh
export PYTHONPATH=src:. PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
for arm in extra refit unprotected
do
  .venv/bin/python -m scripts.orion_controls.fit "$arm" --workers 5 || break
  .venv/bin/python -m scripts.orion_controls.export "$arm" --workers 5 || break
done
```

Use `--source` for another copy of the complete formal source directory
and `--output` for a different root on both commands. The CLI creates
`<output>/<arm>/`. Each phase is resumable from content-bound receipts. Worker
count can change between invocations. Avoid concurrent writers to the same arm.

## Check the outputs

- `protocol.json`, `plan.json`, `decisions.json` and
  `runs/<public>/decision.json` bind the fit rule, implementation, original
  decision, training inputs and all fit checkpoints. `export-plan.json`
  binds the exporter to the complete decision index.
- `manifest.json` and `MODELS.zip` use the connected format. Every public
  digest, fallback model and fallback order comes from the frozen construction.
  The new selection binds its own decision, numerical rule and graph.
- `verified.json` records a training-only replay of the unpacked archive.
  Forecasting receives schedules and allowed starts, in reverse event order.
  The verifier rejects any numerical fallback on these schedules or any
  event and target NMSE discrepancy above the existing tolerance. The
  same checks run on a resumed export using the sealed event cache.
- `effort.json` has a `tasks` dictionary keyed by public variant. It includes
  `slots`, `attempts`, `nfev` (also `calls`), `audits`, `integrations`,
  `derivative_replays`, `eligible`, `changed`, `status`, `reason`, `by_stage`
  and `details`. The numerical rule comparison ignores only the optimizer's
  checkpoint label. The change reference is the parent for the first two
  policies and the joint winner for the extra pass. Both comparisons are
  given explicitly. `cost` counts added states, route edges, terms and
  operations relative to construction. Ranking costs are in `details`.
  The slot integration counts cover checkpoint review. They exclude screening,
  selection verification and archive replay. The timing logs are descriptive
  and kept separate from the deterministic receipts.
- `effort.json` also reports aggregate training statistics and the individual
  and complete feature changes against each reference. The comparison uses
  the exact issued curves in common output order. Gains and losses are
  counted separately, including for a control that removes shape retention.

These are paired training comparisons. Their scores describe the fitted
trajectories and cannot establish independent predictive improvement or
prove a structure necessary.
