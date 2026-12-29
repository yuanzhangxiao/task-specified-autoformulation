# Replaying the matched function comparison

The [preregistered design](PHASE_C_MATCHED_FUNCTION_PLAN.md) separates the
quality of initial graphs from the quality of functions. The two studies use
different starting points. A seed or a repeated schedule is not an independent
system.

## Which model requests occur?

With `--model`, four initial hypotheses enter a competition with ordinary
constructions. The deterministic revision stage may still alter the graph.
The optional `--llm-feedback` path can ask for a new graph after an actionable
failure. A response can take two of the fixed numerical slots. This option is
off throughout the comparison.

The separate [function extension](PHASE_C_FUNCTION_REVISION.md) may request
three analytic expressions in one reply after fitting. The deterministic
runtime chooses the arguments of the function, coefficients and eligibility.
Its additional scalar changes the rate at one location. Even when the
semantics are valid, this alone cannot certify a new latent identity,
exclusive pathway or common material flow.

For a fixed graph the original screen first checks the coefficient fit.
It probes the unexplained error by varying a rate locally with a flexible
polynomial surface. It compares linearized forecasts on left-out **training**
designs and tests for an effect outside the coefficient refit subspace.
This is an invitation heuristic. It cannot prove a global optimum or
inadequacy of every member of a function family.

## Run a controlled experiment

Use the project environment and single-threaded BLAS. The following steps
use a ledger for every request and every numerical trial. A verification
pass uses the same files and `--verify`. Keep these directories private until
the appropriate release. No external service is used unless explicitly
running the collector with `--live`.

Make a JSON object mapping distinct case keys to objects with four fields.
`packet` is a directory of public training files. `request` is the original
reading and sketch request. `base` is the finished discovery directory,
and `pin` is the original result's externally recorded `artifact_sha256`.
Use the same parent for all language profiles. An initial hosted fit is
permitted only with `--standard-only` on the preparation command. It retains
the parent's language model and repetition.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m scripts.function_comparison.experiment prepare "$ROSTER" "$ROOT"
```

Record the printed `panel` and `bundle` pins out of band. If the bundle is
empty, go directly to the fit command. Otherwise transfer only
`transfer/bundle.json` and `transfer/jobs/` to the service host, with the
unchanged worker and configuration described in the [deployment
guide](PHASE_C_DISCOVERY_LLM.md). The standard-library collector uses
`scripts.function_comparison.batch` and the original discovery transport.
Give it the externally recorded bundle digest.

```bash
python -m scripts.function_comparison.batch "$TRANSFER" "$BUNDLE" --live
```

Copy the returned `cache/` journals and `received.json` into the same
`$ROOT/transfer/`. The local process checks the complete request, each
attempt and every response. An unfinished reply spends its opportunity.
After an ambiguous service error do not silently regenerate a batch.

```bash
python -m scripts.function_comparison.experiment fit "$ROSTER" "$ROOT" --panel "$PANEL"
python -m scripts.function_comparison.experiment fit "$ROSTER" "$ROOT" --panel "$PANEL" --verify
```

Record the final selection digest before opening input-only schedules.
The Python entry point `finish.issue` accepts the same parent, its case
directory, the choice digest recorded in `selected.json`, a separate
schedule-only request and an output directory. It emits the standard
open-loop deployment format. Replay with `verify=True` in reverse order.
`quality.panel` reads the locked selections. `metrics.measure` is a separate
synthetic scoring interface.

For several panels, `experiment.aggregate` merges only signed-off plans,
rejecting duplicate plan digests. Equal request bodies may recur when
distinct fitted parents happen to ask for the same data. Treat those
responses as dependent. The real registered comparison invokes
`screening.prepare`, `experiment.decide` and `experiment.lock` per case
using that aggregate worker. The supplied-graph controls call
`screening.Ancestor` with their explicit experimental starting point.

## Accounting and checks

* A branch uses at most one coefficient refit, three library candidates
  and three more starts. Valid function proposals may displace deterministic
  alternatives. A branch with fewer usable directions can spend less.
  Count consumed starts, calls and audits as well as caps.
* The broader experiment can reopen a stable rate location rejected by the
  first diagnostic or a completed library screen. The former also changes
  the location decision. Its own deterministic control runs the same screen.
  Cases with unresolved numerical fits or no primary are retained.
* Every standard invitation is shared with its expanded counterpart, down
  to the response and solver receipts. Reuse a physical numerical endpoint
  when all its fitting inputs coincide. Charge it to every policy using it.
  A selected proposal may only improve on the earlier prefix. It may still
  lose to the deterministic alternatives it displaced.
* A parsed operation is a syntactically distinct expression. A screen checks
  distinguishability along the measured trajectories and admissibility
  after fitting. Report all three levels separately. A training improvement
  does not establish an improvement on new schedules.
* The public benchmark preparation uses `plans`, `graph`, `entries` and
  `submission`. The entry consists of the static discovery fit. A compact
  record holds only the selected equation, settings and provenance. The
  independent check restarts DOP853 at forcing knots and compares each
  observed sample with the unchanged rollout in training SD units.
  Failed or discrepant rollouts are labeled as fallbacks.

See the [comparison results](PHASE_C_MATCHED_FUNCTION_RESULTS.md) for the
separate graph, function and missing-input checks. The later input diagnostic
does not participate in the registered fitting or selection procedure.
