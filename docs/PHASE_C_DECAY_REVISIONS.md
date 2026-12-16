# Automated review of shared response times

16 December 2026 · Orion · Phase C development · Training only

## Responsibility and interface

Astra owns prompt interpretation and initial construction. Orion owns fitting, diagnosis, candidate edits, protected comparisons and the evidence returned to construction. The handoff uses the existing public contract, candidate graph, restricted equations and training rows in the [candidate fitting interface](PHASE_C_CANDIDATE_FITTING.md). The current revision pass keeps the initial interpretation and public requirements fixed. A missing or ambiguous interpretation should be returned to Astra separately.

The first new revision rule asks whether a shared pair of time constants can describe both a control trajectory and the response to an additional input. The runtime can establish an incompatibility without waiting for agreement between optimizers. It can also test a new equation. A passing test produces a candidate for scientific and numerical review. The original decision remains available and the score-based selector cannot promote this trial.

## What the runtime can prove

The [recognizer](../src/autoformalism/research/decay_structure.py) follows a measured differential target and its single upstream differential state. It parses the validated equations into affine coefficients. With public signals $v$ it requires

$$
\dot y=-k y + a z + b^\top v + c,\qquad
\dot z=-\ell z + d^\top v + e.
$$

Both $k$ and $\ell$ must be strictly positive over the allowed parameter domain. A positive starting guess for an unrestricted coefficient is insufficient. Repeated rates and arbitrary downstream equations are allowed. Extra upstream states, feedback between the two states, nonlinear forcing or uncertain signs prevent this proof. The recognizer records the public readings required by the shared initialization maps. It uses no channel names, benchmark labels or fitted coefficients to infer the structure.

**Before fitting**, `fit_candidate` records `decay_blocks` alongside the existing [general error bound](PHASE_C_STRUCTURAL_ERROR.md). **After replay**, `feedback.shared_decay` records the conditional check when the required rare-input response is inadequate. The runtime examines at most two mandatory, informative failed pairs, ranked by standardized error. It reports any remaining count. This limits the numerical cost. The fitting action still describes the numerical evidence.

The [conditional check](../src/autoformalism/research/decay_conflict.py) requires identical initial readings used by the block, aligned uniformly spaced samples, a one-sided difference in the driver starting from zero difference, matched other forcings and a control suffix with all block inputs constant. It supports different time units, up to 1,024 knots and at least five post-initial tail samples. It uses exact differences of the binary input and observation values. A changed relevant auxiliary, irregular grid, mixed-sign contrast or unresolved enclosure withholds the conclusion.

* With spacing $h$, let $x=\exp(-kh)$ and $w=\exp(-\ell h)$. Every control prediction in the constant suffix satisfies $P_{i+2}-(x+w)P_{i+1}+xwP_i=\text{constant}$. For an event with $N$ samples, target scale $s$ and protected event NMSE limit $C$, the suffix receives the entire allowance $s\sqrt{(N-1)C}$, rounded upward.
* Subtract the control from the other trajectory. The initials and unchanged signals cancel. The response is in the two-dimensional span of convolutions of the input difference with those same exponentials, including the derivative limit at equal rates. Uniform changes in spacing are absorbed in the free gains and multipliers. All gains are relaxed for the proof.
* The [interval calculation](PHASE_C_INSULIN_RATE_RECOVERY.md#why-the-original-equations-fail-this-test) must exclude every possible multiplier pair via at least one of the two conditions. It first attempts a 25% margin above the registered relative waveform threshold, then the threshold itself. With the current 50% threshold these are 62.5% and 50%. No coverage gap counts as evidence. If the control excludes every box on its own, report the control failure separately and withhold a timing edit.

The guarantee concerns the continuous ODE with the declared piecewise-linear forcing and this event budget. It does not establish a global training NMSE optimum, an upper bound on forecast error, or a particular biological interpretation. No measurement-noise allowance has been calibrated for these exclusions.

## What the runtime revises

A `review_shared_rates` decision nominates one split of the response to a single externally driven event. The [edit](../src/autoformalism/research/decay_revision.py) requires a unique separable input term with a private gain in a hidden memory, a single downstream consumer and no coupled balance requiring another change. On removing the term $d_u u$ from $\dot z$, add

$$
\dot q=u-\lambda q,\qquad q(0)=0,\qquad
\dot y\ \gets\ \dot y + a d_u q .
$$

At $\lambda=\ell$ the old response is available. All zero-input trajectories are invariant to this change. The implementation checks that the full system remains affine in the selected input gains when the rates and other parameters are fixed. It rechecks public bindings, graph admission, initial conditions and the general pre-fitting bound on the generated model.

The [local refit](../src/autoformalism/research/decay_refit.py) searches log response times from one sample interval to the duration of the event. At each trial it uses linear least squares on simulated gain directions for the implicated target. With that time fixed it solves for all eligible input gains together. Each target contributes 80% squared relative waveform error and 20% squared relative error at the observed extremum. The constrained search reserves half a percentage point inside the two response thresholds and includes per-target event caps. Every target needs an informative contrast in this first implementation. The final decision uses independent replay at two grid resolutions, all earlier protections, both response checks for every target and exact preservation of all other sampled forecasts.

The procedure uses deterministic rules and a restricted edit family. The choice of family, search budget, windows and safeguards are human design decisions. No LLM interprets plots or chooses a candidate during the run. An unsupported edit, numerical failure or lost protection leaves the parent in place. Changes that pass are recorded as `review_child` with `promoted=false`. Official validation and test data stay closed.

## December 16 results

Starting from the public prompt and training data reproduced the two T2-hard parents. Only candidate 01 qualified. The model forced the treated and untreated schedules to share the same two decay rates. Under its protected control limit, even freely chosen gains cannot bring insulin waveform error down to 62.5%. The required maximum is 50%. This conclusion survives numerical recovery.

The [paired comparison](../output/orion-decay-revision-20261216/dose-response.pdf) subtracts the 90 g meal without added insulin (`train_003`) from the same meal with added insulin (`train_015`). Relative waveform error is the residual norm divided by the observed response norm from the first changed input sample onward. Aggregate training NMSE measures absolute trajectories over all events.

| Parent checkpoint | Control insulin NMSE cap | Added time constant | Insulin waveform error | Glucose waveform error | Aggregate training NMSE |
|---|---:|---:|---:|---:|---:|
| Initial fit | 0.116461 | 6.75 min | 76.2% → 28.6% | 506.2% → 40.6% | 0.078219 → 0.078346 |
| Recovered fit | 0.116300 | 6.36 min | 76.2% → 28.4% | 501.7% → 44.4% | 0.078925 → 0.079062 |

At minute 85 the observed change in plasma glucose mass was −1.35 mg/kg. The initial fit predicted +3.74 and the edit predicted −1.08. The revised minimum still came early, at minute 68. The revision adjusted three input gains, including a direct input to glucose. Its apparent success cannot be attributed solely to the added memory or interpreted as recovery of a physiological route. The glucose error at the observed minimum reached the internal 19.5% constraint. Both edits preserved all 15 other trajectories exactly. Only one event supplied evidence for this input.

The [archive scan](../output/orion-decay-revision-20261216/final/summary.json) covered ten parents, eleven earlier trials and five recovered fits. Twenty-three records were outside the supported structure, one lacked a fit and two qualified. These last two are the same graph and treatment pair. The fresh [pipeline decisions](../output/orion-decay-revision-20261216/prompt/revisions/decisions.json) reproduced the initial-fit edit. An independent archive run and a checkpoint resume produced identical summaries.

### How much comes from the direct glucose term?

As a follow-up on the fresh run, I intervened on the coefficient `auto0b2` multiplying normalized administered insulin in the glucose equation. The runtime selected this gain for refitting automatically. I selected it for this additional check. Holding every other revised coefficient fixed isolates its contribution at the fitted point.

| Direct gain | Glucose change at minute 85 (mg/kg) | Relative error there | Glucose waveform error |
|---|---:|---:|---:|
| Revised, −0.00333 | −1.084 | 19.5% | 40.6% |
| Zero | −0.760 | 43.5% | 44.5% |
| Parent, +0.04523 | +3.633 | 369.8% | 491.4% |

Insulin predictions were identical in all three cases. The indirect route through disposal produced a decrease even with zero direct gain. The direct term supplied the additional decrease needed to meet the amplitude threshold here. For a second comparison I repeated the same rate search and constrained gain fit with `auto0b2` fixed first at zero and then at the parent value. Both restricted solves failed to produce a passing point. The unrestricted repeat reproduced the child exactly. The restrictions leave the disposal dynamics frozen, so these failures do not establish that a direct effect is necessary.

To repeat the first comparison, replay `proposal.spec` with `search.parameters` from the timing receipt, replacing only `auto0b2`. For the restricted searches, use the original parent engine and replay in `decay_refit._trial`, set `proposal.parameters.auto0b2` to the desired value and drop that name from `proposal.gains`. Keep the target gains and event limits unchanged. The additional checks do not participate in proposal generation or selection.

A [synthetic control](../tests/test_decay_refit.py) with different variables recovered a time constant of 2.08345 when the generating value was 2.08333. When the response used the original shared rate, the procedure withheld the edit. This checks the procedure on a known system. Generalization across real candidate families remains open.

## Reproduction

From the checkout, use new destinations for changed code, software or inputs. Repeat identical commands to resume. The first sequence builds and fits the two candidates from the public prompt. Inspect `revisions/decisions.json` for `cases.<candidate>.timing_review` and `revisions/timing/<candidate>.json` for the equations, coefficients, interval evidence, safeguards and curves.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base=output/decay-review-reproduction
.venv/bin/python -m scripts.run_candidate_fitting --root "$base/parents" --tasks t2-hard --workers 2 --limit 2
.venv/bin/python -m scripts.run_candidate_revisions --source "$base/parents" --root "$base/revisions"
.venv/bin/python -m scripts.score_candidate_revisions --source "$base/parents" --root "$base/revisions"
~~~

With the December 15 training receipts available, the following command independently checks the earlier records and protects the original fits when evaluating their recoveries.

~~~bash
.venv/bin/python -m scripts.run_decay_revisions \
    --source output/orion-candidate-fitting-20261215/final \
    --revisions output/candidate-revisions-20261215 \
    --recovery output/orion-candidate-recovery-20261215/confirmed \
    --root "$base/archive"
~~~

## Revision priorities

Next test whether refitting the delayed disposal pathway can preserve the glucose fit with the direct gain fixed at zero. Check the sign and timing of each response against the public mechanism before considering promotion. Then use independent training evidence for split meals and initial-glucose changes. These discrepancies and the parent solver status remain open.
