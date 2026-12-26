# Same-equation recovery on full public training data

Registered before applying this solver to the study on 26 December 2026.
Earlier development results on these systems and the existing fitting design
were known. This experiment isolates the effect of **extra optimization of the
same models**. It does not select a final model or use forecast accuracy.

## Population and comparison

Use only the 16 public fitting events per clean named hard task from the
[training pilot](PHASE_C_FEEDBACK_PATHS_PLAN.md). Use every full assignment
and all 20 original H and 20 new J graph/start invitations per assignment,
including rejected endpoints. No other assignment can donate a fit or data.
Read the sealed H ledger
`f0ab5f7c147ae72fae45b82be28bf8c22bdf64b31515ec4dcf07278609f7a9fd`
and the independently supplied joint roster seal. H may run before J is
available. Fix this rule for both at the start. The two original nomination
policies can produce different families. Each before/after comparison holds
one graph, order, signs, initializer semantics, starts of the measured states,
input representation, fitting events and original fit fixed. The extra search
uses a new parameter initialization alongside continuation.

Recover from the exact original result attached to the invitation. Preserve
the original result separately. Reintegrate any supplied point on both
original audit meshes and require exact agreement with the entire record
except work. Refuse mismatches. A missing point with the original explicit
failure may still enter both searches. No forecasts, validation, test,
hidden equations, model rankings, scientific audit judgments or new LLM
calls enter this control. Public task text is interpreted upstream. Numerical
decisions use only the same typed graph and roles and public training rows.

## Frozen added effort

Keep the original 36-call maximum. Charge up to **72 additional sensitivity
evaluations** per graph/start, including probes, rejected trials and failures.
The two added attempts run even on a good fit. No redistribution of unused
budget. Never use one attempt's result to initialize the other.

1. Continue the supplied endpoint using four RK4 substeps per observation
   interval. In the absence of a saved point, use the original nominal start.
   Allow 32 whole-event evaluations and reserve up to four line probes.
2. Start separately with two RK4 substeps. Multiply the empirical rate from
   the original fitter by 1 or 0.2 for start 0 or 1 respectively. Initialize
   constrained gains at this speed, halved for constant sources. Set free
   gains to +0.1 or −0.1 times that speed. Widths start at 1.8 or 0.16.
   Shared stock starts are 0.15 or 1.5 and signed starts are −0.15 or 1.5.
   Fixed zero starts stay fixed. Use at most ten short-window evaluations,
   22 whole-event evaluations and four line probes. For an event with
   n intervals, every ceiling of sqrt(n) intervals reset only the measured
   coordinates to their left measurements and their sensitivities to zero.
   Preserve hidden history and its parameter derivatives within that event.
   Reset every coordinate at real event boundaries. Window fitting initializes
   the open-loop optimizer only.

Use the same native coefficient boxes throughout. Each least-squares stage
starts strictly inside those boxes. If unstable, quarter all flow gains up to
six times, charging all attempts. Use bounded trust-region reflective least
squares with analytic discrete sensitivities, Jacobian scaling and all three
stopping tolerances at 1e−10. Cache only the current residual/Jacobian pair.
A solver exit flag describes its termination and cannot certify optimality.

Give each event and target equal weight. For E events, N intervals in total
and n intervals in the current event, weight standardized post-start errors by
sqrt(N/(E n)). Use the original pooled training standard deviations, including
measured starts in the scale. Supplement these residuals with one-sided domain
residuals. Apply the same event weights and a factor of 16 to the negative
part of constrained measured levels in standard deviations and stock levels
in their native normalized coordinates. For strictly positive measured levels
use a margin of 1e−5 standard deviations in this penalty alone. Use the actual
stock level and differentiate through its shared fitted start. No clipping.
The squared penalty has a continuous first derivative at the hinge. Hard
admission retains the original literal sign restrictions without that margin.

When the lowest unpenalized finite whole-event trial violates a sampled domain,
probe halfway from the best sampled feasible trial toward it. If none was
feasible, start from the qualified original or from the same point with zero
flow gains. Update the left endpoint on a feasible trial and the right on
failure, up to four probes. These are search steps, with no assumption that
feasibility is monotone along the line.

## Gate and accounting

In each attempt retain at most the two lowest-error feasible whole-event
checkpoints in evaluation order for ties, skipping the identical original.
The second must differ from the first in at least one coordinate by
0.001 times one plus the first coordinate's absolute value. Independently
integrate each in open loop with four and eight substeps using the original
dense domain, finiteness and mesh gates. Recompute the original fitted net
rate partials, activity and formal path gates. No substitute for the separate
scientific assessment is implied by these inherited screens.

Count both forward integrations per checked point, including any original
replay, separately from optimization. This gives at most ten additional
forward audits. Return only a qualified point that beats an eligible incumbent
in equal-event, equal-target, post-start fine-grid training NMSE by more than
128 binary64 epsilons times the larger of one and its loss. A qualified point
supersedes a failed one. Otherwise retain the original result including any
failure. Preserve original and additional work and the reasons for rejection.
A separate verification pass replays the original and returned endpoints
and charges this verification separately.

Compare eligibility transitions, paired loss changes for initially qualified
slots, and new qualifications separately. Report both nominal slot counts
and actual distinct computations. Deduplicate only exact typed data, model
serialization, start and numerical baseline. Timing is auxiliary and cannot
affect selection. Use up to two local workers with one BLAS thread each.
A lower loss demonstrates optimization headroom. A small change or failure
does not establish an equation error, uniqueness, parameter identifiability
or convergence. This control gives no estimate of out-of-sample improvement.

## Reproduction

Use the project's Python environment from the repository root.

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
python -m scripts.joint_fitting.run \
  output/orion-expansion-pilot-20261226 output/orion-route-replay-20261226 \
  output/feedback-paths-20261226 output/orion-joint-fitting-20261226/recovery \
  --workers 2
```

Supply `--joint output/joint-construction-20261226/fits --pin "$JOINT_PIN"`
for the complete roster. Rerun with identical arguments to resume. Append
`--verify` to replay saved endpoints without optimization. A missing fit in
that mode is an error. The manifest maps each full key and original slot to a
receipt with the original seal, cumulative result, additional cost, origin
and alternative checkpoints. Physical receipts and timings are separate.

The callable `scripts.joint_fitting.train(brief, data, model, start)` runs
both the unmodified baseline and recovery. For an authenticated baseline,
`recover(brief, data, model, start, baseline)` runs only the extension.
`detailed` also returns diagnostics. The higher cumulative cost requires
separate accounting from the original 36-evaluation policy.
