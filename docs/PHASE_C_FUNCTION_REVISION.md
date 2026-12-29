# Requesting a new function after fitting

The language model proposes the **outer operation**. The numerical runtime
chooses the equation, drivers, arguments and coefficients. For example,
`sigmoid()` can lead to a sum, product or interaction inside the sigmoid.
The runtime can also decline the proposal. With a free gain and centering,
`sigmoid(T) - 0.5` equals `0.5*tanh(T/2)`. A new spelling can therefore
duplicate a direction already available in the library.

This is an opt-in continuation of [equation discovery](PHASE_C_DISCOVERY_LLM.md).
The [version guide](PIPELINE_VERSIONS.md) separates the frozen method from
the later experiments. The function stage is deliberately bounded to one new
scalar rate term, using only active incoming signals. Graph revision handles
missing inputs, states or pathways earlier. This stage cannot repair an
absent mechanism by introducing a new edge.

## Running a fit

From the checkout root, activate the project environment and enter the paths
to a four-file public training packet and its cited reading. For a hosted
initialization the request must have an empty `sketches` list. For example,
the [original guide](PHASE_C_DISCOVERY_LLM.md) identifies a compatible
training packet and the corresponding algorithm request.

~~~bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
discover_task() { python scripts/run_experiment.py discover "$@"; }

run=output/discovery-function-example
args=(fit "$packet" "$request" "$run" --model gpt-oss-120b --repetition 0
      --function-expansion auto)
discover_task "${args[@]}"
~~~

- In this example the model suggests four initial graphs. The algorithm
  revises the graph and can ask the model for a function after fitting.
  This is the two-role setup used in the end-to-end function study.
- For the separate graph dialogue experiment, add `--llm-feedback` to the
  arguments and use a fresh run directory. This allows up to two more
  graph requests within the existing graph fitting budget. The two flags
  are independent.
- `--function-expansion` or `--function-expansion auto` enables a subsequent
  request for functions if the training evidence qualifies.
  `--function-expansion library` uses the same numerical allowances and
  deterministic operations alone. The latter can run without a hosted model.
- Without either option the original behavior and budgets are unchanged.
  The combined path requires the static ordering. The coefficient-only control
  of the earlier method is incompatible with iterative graph proposals.
- The function stage accepts the constructor's dense, clean driven tasks
  with one or two measured targets and a shared hidden preparation. It leaves
  an algebraic readout or an abstention alone. An invitation requires at
  least three distinct fitting designs.

The command is offline by default. `status=awaiting_responses` identifies
the exact plan and its digest. Collect on a worker as in the [transfer
guide](PHASE_C_DISCOVERY_LLM.md), only when network use is intended.

~~~bash
python3 -m scripts.discovery_llm.collect "$plan_file" "$plan_pin" "cache/$plan_pin" --live
~~~

Copy the worker's response file back and retain its digest independently.
Repeat the original command with the appropriate flag, once per pending plan.

~~~bash
# stage=graph (initial proposals, plus any optional graph dialogue)
discover_task "${args[@]}" --reply "$reply_file" "$reply_pin"
# stage=function
discover_task "${args[@]}" --function-reply "$reply_file" "$reply_pin"
# once complete
discover_task "${args[@]}" --verify
~~~

Alternatively, `--live` on the fit uses the same collector and journals
locally. Keep one cache per request plan. The function invitation is turn
one of a separate exchange, with seed 5001 plus 10,000 times repetition.
It can share a seed with a graph request. The job body, preceding fit,
digest and journal distinguish them. Reusing a returned response ID across
stages is an error. Seed equality conveys no independence guarantee.
All calls use the same [model profile](../configs/discovery_language_models_v1.json).
The combined path can use up to seven logical requests per task. Failed
transport attempts count separately. An invalid shape consumes its slot.

## Reusing a sealed fit

The following pair starts from exactly the same prior decisions. For a
combined run set `base="$run/base"` and use the reported `base` digest.
For an ordinary fit, use its directory and `artifact_sha256`. Keep the
packet, request and source identities fixed. Give each continuation a new
directory outside the base.

~~~bash
common=(expand "$packet" "$request" "$base" "$base_pin")
discover_task "${common[@]}" output/only-library --mode library
discover_task "${common[@]}" output/with-proposer --mode auto --model gpt-oss-120b
~~~

For `expand`, a hosted base supplies its profile automatically. A different
model or repetition is rejected. Supply a model explicitly when starting
from a deterministic base in auto mode. After a function request use
`--reply FILE PIN` or `--function-reply FILE PIN`. Repeat with `--verify`
and no reply for a checked numerical replay from saved points. The command
does not rerun a parent search. It authenticates the parent receipt and
recomputes the selected ODE's fitting evidence.

~~~bash
discover_task review "$packet" "$run" "$result_pin" "$interpretation_pin"
discover_task forecast "$packet" "$run" "$result_pin" "$schedules" "$predictions"
~~~

The baseline schedule format is unchanged. It contains supplied histories,
time and measured starts only. Invalid requests fail closed. A numerically
unusable rollout is explicitly marked as persistence with no scientific
support. Training transformations and the fitted expression are fixed
during prediction. Sensor mappings are outside this extension.

## What prompts an invitation

The [policy](../scripts/function_revision/policy.py) decides whether to
spend **one** extra language request. It uses no dataset names, benchmark
settings, evaluation cases or lookup of signal meanings.

1. **Check the incumbent.** Group exact repeats of the applied histories,
   sampling intervals and measured starts. Give each distinct design equal
   weight in the diagnostic. Stop if fewer than three are available or if
   mean design NMSE is at most 0.0001. First refit the unchanged equation
   within its inherited bounds. Stop on adequate error, unreliable replay
   or unresolved optimization. Normal solver termination or a cap without
   material recent improvement qualifies as stable. This is a local rule.
2. **Find an equation where the remaining errors might be explained.**
   Propagate sensitivities from every eligible rate through the coupled
   ODE to all measured outputs. Test single active drivers and pairs on
   that rate. Fix each coordinate as tanh of its displacement from the
   training midrange divided by its half-range. Use monomials of total
   degree one through five as flexible probes. Require residual improvement
   outside the unpenalized span of the old coefficient derivatives.
3. **Test repetition.** For each design, estimate perturbation coefficients
   on all other fitting designs and project their response on that design.
   Compare the flexible probe with keeping the current predictions and with
   adjusting only existing coefficients. For a comparison with mean baseline
   error E, a material gain exceeds max(0.0001, 0.05 E). At least two designs
   must individually beat that floor, and the average paired gain must
   exceed both the floor and one paired standard error. Choose the qualifying
   location with the smallest projected loss.
4. **Try familiar explanations.** Six centered operations cover the original
   seven forms up to gain and sign. The activating and inhibiting Hill forms
   become opposites after centering. The runtime searches their arguments,
   rechecks up to 18 directions on the original grid and spends up to three
   joint fits. The flexible probe must also beat the best screened direction
   and the actual retained fit by the same repeated-gain rule. A complete
   negative search is distinguished from a failed or unidentified screen.
5. **Check once at the new trajectory.** If a deterministic term won but the
   original comparison was inconclusive, recompute the local derivatives
   there. Keep the same rate and coordinate maps. The probe tests a further
   increment after allowing its fitted gain to adjust. To nominate a single
   replacement, use residual `r + g h`, where r is observed minus fitted,
   g is the old gain and h is the derivative of the prediction with respect
   to g. Remove h from the nuisance columns. This reverses the old term to
   first order. The request identifies the current coefficients and explicitly
   distinguishes the incremental diagnostic from the estimated replacement
   surface. No stacking of two edits is permitted.
6. **Ask only on a positive decision.** A request supplies role-based
   equations, training checks, the bounded coordinates, a coarse surface
   with sampling density, and comparisons with prior alternatives. No
   trajectory identifiers, raw training rows or future schedules are needed.
   Each reply supplies three strings in a fixed JSON object. For example

~~~json
{"first":"sigmoid()","second":"T*exp(-T**2)","third":"cos(T)/(1+T**2)"}
~~~

This is a **spending rule**, not a hypothesis test. The parent parameters,
site, scaling and shortlist can depend on all fitting events. Only the
local perturbation coefficients are omitted by design. The paired standard
error is a heuristic after searching many directions. A stop cannot establish
that the family is sufficient. A request cannot establish that the best
existing model is inadequate. A rare intervention seen just once may be
scientifically important without supporting this particular expansion.

## How an operation becomes a fitted equation

The [argument search](PHASE_C_FUNCTION_ARGUMENTS.md) chooses among up to
18 combinations including weighted sums, products, interaction terms,
squares and ratios. It screens constants on a bounded grid. The grammar
allows bounded compositions of [36 unary functions](PIPELINE_VERSIONS.md#the-36-functions),
arithmetic and an optional scalar C. The parser accepts a bare unary name or an expression
in T. It rejects supplied driver names, arbitrary programs, oversized trees,
poles and settings that fail domain checks over the whole coordinate box.
A symbolic implementation and a numerical evaluator share the checked
tree. The screened nonlinear term has the form

~~~text
d(state)/ds = original_rate + gain * (F(T) - F(0)) / scale
~~~

The scale is the largest absolute centered value on the screening knots.
The outer gain and all old coefficients are jointly refitted with their
bounds. The argument and its grid settings remain fixed. Candidate ranking
uses local projections with up to 48 representative centers followed by
an original-grid recheck. The actual ODE uses the expression continuously.
A projected improvement earns at most a fit.

There are at most seven extra starts in either arm, one refit and two
groups of at most three rate fits. The second group opens only at the
invitation gate. In auto mode, novel operations compete first and remaining
slots come from the deterministic reserve. Library mode uses that reserve
alone. Unsafe, duplicated or uninformative suggestions earn no fit. These
are equal caps, with potentially different actual starts, evaluations and
screening work. Each start has at most 108 objective evaluations and two
audited points. Replay, local projections and extra audits also cost time.

Selection reevaluates the amended field, numerical mesh agreement,
sampled domains, net signed activity, binding claims and forbidden effects.
A larger equation needs a material improvement against the unexpanded
references. A same-size replacement must improve the incumbent loss by
more than 1e-12. The checks protect successful matched responses, binding
quantitative events, companion targets and worst-event loss within the
inherited limits. A deletion check holds other coefficients fixed, so it
does not prove mathematical necessity. The added term cannot certify
a shared material transfer or inherit an old boundary proof. Physical
identity of a latent variable remains open.

## Auditing the decision

- `would_ask` is the pre-response decision in both policies.
  `launch_reason` and `recheck` identify the stopping point.
  `effort.logical_calls` counts actual logical function draws.
- `screen.json` contains group indices, local comparisons, library fits,
  the original and refreshed checks when present, and the exact evidence
  used in any invitation. An unsupported route can skip the screen.
- `language/1/` holds the function plan, accepted bundle and digests when
  a request is used. A combined run stores graph exchanges below `base/`.
  `fits/` stores numerical checkpoints. `result.json` retains the original
  pin, every attempted slot and the selected point. `interpretation.json`
  displays the fitted expression and its remaining qualifications.
- Use `--verify` to check receipts, re-evaluate accepted curves and
  binding checks, and reconstruct selection. Keep independent copies of
  the returned digests. Do not move an existing run onto edited solver code.

## Evidence and limits

The [prior comparison](PHASE_C_SHAPE_ARGUMENTS_RESULTS.md) found 43% lower
mean forecast NMSE when the runtime selected arguments for identical 20B
proposals on 96 equations. Its deterministic operation library with the same
selector did better still. An [earlier request rule](PHASE_C_FAMILY_PROPOSAL_TRIAL.md)
would have missed the only gain in its scalar comparison. These are reasons
to check deterministic alternatives first and to compare invitations against
a control with the same fitting allowance.

The reproducible tests below use only synthetic data and local responses.
The [CLI example](../tests/test_function_revision_loop.py) deliberately
supplies a useful composition and checks prediction on new commanded
trajectories. It establishes that an operation can survive fitting, replay
and forecasting. It cannot estimate how often a provider discovers one.

~~~bash
PYTHONPATH=src:. python -m pytest -q tests/test_function_arguments*.py tests/test_function_revision*.py
~~~

### Exploratory checks on 29 December

The local run directory is `output/orion-function-revision-20261229`.
It contains the protocols, drivers, sealed receipts, numerical cross-checks
and an interactive `REPORT.html`. The gates and forecast choices below were
fixed before generating the new synthetic responses. No provider was called.
The synthetic panels answer different questions.

| Design | Requests | Library forecast NMSE | Automatic forecast NMSE |
|---|---:|---:|---:|
| Known feedback graph, 12 laws, three new commands each | 6/12 | 0.007677 | 0.002989 |
| Construction from scratch, eight systems, three new commands each | 0/8 | 0.24985 | 0.24985 |

The known-graph check used the same three suggestions on every invitation.
Five of the six improved cases had their true outer operation in the
suggestions. The sixth approximated a quartic input effect by combining the
input with a hidden state. Both policies used 63 fitting starts, with 874
objective evaluations for the library and 959 for automatic. A separate
diagnostic spent 15 more starts per policy by opening the last group at
five more usable locations. It found no further material gain. The 12
laws share a graph and schedules, so they are dependent controls.

With construction from scratch the original forecast NMSE was 0.31478.
The deterministic continuation improved the aggregate. Two refits failed
the mesh agreement check. One of 24 schedules used persistence in all
three arms. These scores include it. A small sample and a deliberately
relevant operation menu cannot establish a universal request threshold.

On archived training fits for nine systems under two initial conditions
the deterministic screen would have asked in three of 18 appearances.
Two were the same ADP parent. The third was a two-output perceptual response
with earlier graph proposals. Seven of the nine systems received no request
under either condition. This replay measures spending decisions on training
data only. No new validation or test data entered these checks.
