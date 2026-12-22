# Coupled equation revision on the full training suite

22 December 2026 · [Primary plan](PHASE_C_COUPLED_REVISION_PLAN.md) ·
[Effort control](PHASE_C_COUPLED_REVISION_CONTROL.md) ·
[Archive and prediction commands](../scripts/coupled_revision/archive.md)

**Equation expansion reduced mean training NMSE by 10.97% relative to
coefficient refitting.** Allowing GPT-OSS-20B to compete for the last three
fitting attempts made no material difference on this suite. The largest
gains came from two numerical training sets. All three methods still missed
the same three rare responses.

Use deterministic expansion as the reference for the next rehearsal.
Keep the 20B interface available for controlled tests of missing operations.
Before making the final selection rule permanent, test whether it can
prefer simpler adequate models and keep a good response found by a competing
refit. Neither proposed change was used to obtain these numbers.

## What the comparison tests

Each arm received the same top-ranked model from the [automatic training
rehearsal](PHASE_C_FULL_TRAINING_REHEARSAL.md) for each presentation.
A snapshot had to reproduce the original forecasts. This isolates revision
**conditional on the incoming model**. We kept its initializations, graph
and coefficient sharing. We supplied no new equations, domain names,
handpicked interventions, target locations or benchmark-specific cutoffs
to the revision policy. The existing benchmark suite influenced method
development. All fitting, selection and scoring used training data.
Official validation and test events stayed closed.

| Training measure | Incoming parent | A · refit | B · deterministic expansion | C · expansion with 20B competition |
|---|---:|---:|---:|---:|
| Mean NMSE, 28 variants | 0.01001379 | 0.00991162 | **0.00882474** | 0.00882625 |
| Mean NMSE, 16 distinct numerical sets | 0.00876925 | 0.00867985 | **0.00772824** | 0.00772956 |
| Mean NMSE, 408 events | 0.01098991 | 0.01087772 | **0.00968474** | 0.00968639 |
| Recurring peak or dip errors | 241 | 228 | 217 | 217 |
| Adequate intervention contrasts out of 2,308 | 2,144 | 2,145 | 2,162 | 2,162 |
| Preserved observed reversals out of 129 | 73 | 73 | 76 | 76 |
| Adequate rare responses out of 8 | 5 | 5 | 5 | 5 |
| Added terms | 0 | 0 | 51 | 51 |

For each event and target we divide the mean squared rollout error after
the start by the target's pooled training variance. Average over targets,
then events, then variants. No target measurements after initialization
enter the integrator. Supplied input and auxiliary histories are available.
One model per policy is used on every event in the variant.

The alternate numerical-set mean first averages presentations with identical
training series by role, independently of channel names. Twelve sets appear
twice and four once. Paired contrasts also reuse observations. Counts are
descriptive and have no independent-sample significance interpretation.

## Where expansion helped

A practical difference had to exceed both 0.0001 NMSE and 5% of the lower
score. This was fixed for reporting before fitting. The optimizer could
keep smaller stable gains.

| Variants | Count | A | B | C | B materially better than A |
|---|---:|---:|---:|---:|---:|
| T1 | 8 | 0.00440327 | 0.00278060 | 0.00278367 | 8 |
| T2 | 8 | 0.00767985 | 0.00753192 | 0.00753192 | 0 |
| Alien device | 4 | 0.04493226 | 0.04087013 | 0.04087454 | 2 |
| CSTR | 4 | 0.00022540 | 0.00022528 | 0.00022528 | 0 |
| Detention | 4 | 0.00005746 | 0.00005275 | 0.00005275 | 0 |

B had lower NMSE on 26 variants, tied exactly on two and had no higher
variant mean. **Ten gains** exceeded the practical threshold. These
correspond to five of the 16 numerical sets. Both presentations of the easy
device and perturbed T1-hard account for 85.3% of the summed gain.
On individual events B was better on 283, equal on 34 and worse on 91.
Five event regressions exceeded the same practical margin.

For example, the obfuscated perturbed T1-hard case (`v05`) went from
0.008572 after refitting to 0.003035 after the first edit and 0.002534
after the second. The additions to the target rate were approximately

\[
\begin{aligned}
D_1&=-0.77791\left[\exp\!\left(\frac{3X_1}{1+25Y_1^2}\right)-1\right],\\
D_2&=0.40514\,[\operatorname{erfcx}(1.5X_2+1.125Y_2)-1].
\end{aligned}
\]

Here the first pair of coordinates comes from a memory state and the
target, the second from the target and a supplied signal. Each coordinate
is centered, scaled and passed through a hyperbolic tangent. The solver
also refitted existing coefficients. These formulas describe corrections
to the simulated rate. They do not identify a unique underlying mechanism.

The common fit had a mean error of 0.009930. The first expansion round
lowered it to 0.009057, accounting for 79.0% of the eventual B improvement
from that checkpoint. Only three variants improved materially in the
second round relative to their first. B used 37 additive rate edits,
eight shared-coefficient changes, four rate rescalings and two algebraic
edits. **32 of 51 additions** were on variants practically tied with A.
This is a reason to test a complexity preference prospectively.

## How the algorithm makes a decision

1. Compile the parent and simulate all training events. Construct a
   weighted residual vector \(r\) across all observed outputs. Use the
   pooled training scale of each target. When recurring signed extrema
   are available, place 25% of the local screening weight there. The final
   score always uses whole events.
2. Compute the Jacobian \(J\) of the weighted forecasts with respect to
   movable coefficients. Use the retained left singular vectors \(Q\)
   to get \(P=I-QQ^\top\). The remaining discrepancy is \(Pr\).
   Coefficients used by initializers are fixed.
3. For every editable equation or shared flux, try each permitted pair
   of varying sources. Use a repeated source when only one is available.
   For centered and bounded values \(X,Y\), propagate
   \(X,Y,X^2,Y^2,XY,X^2Y,XY^2\) through the full coupled dynamics.
   If \(V\) contains their weighted output responses, rank locations by
   \(\|\operatorname{proj}_{\operatorname{col}(PV)}Pr\|^2/\|Pr\|^2\).
   An upstream change can therefore win on downstream evidence.
4. At the leading location screen 41 operations and 18 argument templates,
   subject to compatibility and domain checks. Approximate the response using
   up to 48 representative coordinate pairs. Rescore shortlisted operations
   at the actual knots using their projected sensitivity to the residual.
   Reject duplicate shapes and nearly parallel response directions. These
   projections rank local changes and cannot certify global optimality.
5. Fit the shortlisted changes inside the numerical equations with
   [Orion's bounded solver](../scripts/orion_coupled_fit.py). Fit the new
   gain with a block of existing coefficients. Recompute all state-dependent
   corrections at every integration stage. Give tied terms a common
   multiplier \(1+0.95\tanh(\sum_i D_i/0.95)\) where required. Reject
   algebraic cycles, unauthorized dependencies and loss of the existing
   support or protected balances.
6. Re-evaluate candidates on two numerical grids. The smaller of the two
   improvements must exceed both \(10^{-12}\) and twice the absolute
   difference between the improvements. Apply the [common checks](../scripts/coupled_revision/review.py)
   to both the incoming parent and the current incumbent, including event
   and worst-target errors, domains, new recurring errors, previously
   adequate responses, signs, reversals and rare amplitudes. Promote the
   eligible candidate with lowest mean error, keeping the incumbent when
   nothing improves it. Recompute sensitivities before the next round.

All policies used **eight slots** per variant with at most 36 full objective
and Jacobian calls per slot. They shared the first two refits. A used six
more coefficient refits. B and C shared three attempts to add a first term
and competed in three final slots for a second. Only one term could be
added per round. A full fit might stop early or produce no verified step.

### What 20B actually changed

C requested three mathematical operations once if the location was usable
and there was either a recurring error (13 variants) or a promising local
correction across training events (four more). The latter required at
least two improved events and a mean gain larger than its paired standard
error in the local diagnostic. The selector had already identified the
site. GPT-OSS-20B received anonymized estimates of the missing correction
and its reliability, plus the available operations. The algorithm chose
inputs, argument templates and scales. It retained the same fitting cap.
A cached incomplete response could not change the model.

| Stage | Outcome |
|---|---|
| Requests | 17 logical, 13 distinct after exact prompt reuse |
| Provider | 7 complete, 6 at the token limit, 62,086 total tokens |
| Usable answers after reuse | 8 variants, 24 proposed operations screened |
| Fitting | 7 of 84 final slots changed, across 5 variants |
| Chosen 20B terms | 3 variants, 2 distinct numerical sets |
| C compared with B | 25 exact ties, 3 slightly higher, no material differences |

The two hard device presentations kept \(\operatorname{atan2}(T,e^T)\)
in a hidden-state speed change. The perturbed named T1-easy model
kept \(e^{-|T|}\cosh(T)\) in its target rate. Both proposals improved the
common first-round model. In T1-easy the NMSE fell from 0.004687 to
0.004545, while the ordinary library reached 0.004520. A good suggestion
can displace a slightly better deterministic fit. Only seven slots differed,
so this small comparison leaves the value of 20B on missing families open.

### Effort and numerical checks

Orion independently reconstructed 168 selection decisions. Of 612
checkpoint reviews from 399 physical slots, 544 passed and 68 failed.
The rare-amplitude rule flagged 13. Shared computations count separately
in each arm. The nominal limits gave unequal actual work.

| Primary effort | A | B | C |
|---|---:|---:|---:|
| Charged fitting slots | 224 | 224 | 224 |
| Distinct solver inputs within variant | 180 | 224 | 224 |
| Objective and Jacobian calls | 2,079 | 3,592 | 3,620 |

A repeated 44 attempts with the same locked numerical inputs. It could
move six coefficients, while an edit could use seven coordinates. In a
**separate control declared after inspecting these results**, we varied
up to seven refit coordinates, avoided duplicates and limited each expansion
round to the actual refit call count. Mean NMSE was 0.009922 for refitting
and 0.008948 for expansion, a 9.82% reduction with the same ten practical
wins. Expansion used 1,847 objective calls versus 1,936, but 847 additional
derivative replays versus 583. After the common start the recorded CPU
time was about 324 versus 187 seconds. This controls the objective-call
budget. It does not equalize total computation.

## What still fails

All five previously adequate rare responses stayed adequate. All three
misses remained. The rule examines **all external inputs**. When a driver
varies in only one training event, the target with strongest standardized
response is checked with the rare-response protection. Here all eight
such checks were insulin responses at minute 44. No driver, time or
channel label was supplied to the selector.

| Variant | Observed | B · change with only the input switched | B · full difference | Shortest declared route |
|---|---:|---:|---:|---|
| v06 · obfuscated canonical easy | 15.992 | 2.422 | 2.173 | Direct |
| v08 · obfuscated perturbed easy | 15.191 | 11.506 | 11.146 | Direct |
| v22 · named perturbed easy | 15.191 | 2.187 | 2.004 | Through glucose |
| v20 · named canonical easy, passed | 15.992 | 16.094 | 15.914 | Direct and other paths |

The remaining four hard presentations passed, with predicted differences
of 16.024 or 15.256 pmol/L. The input-only column holds the reference
event's auxiliary histories fixed. In `v22` changing the other histories
at the new input contributes −0.183 pmol/L. The under-response was already
present with those histories held fixed. The route alone does not determine
the magnitude, and these checks cannot separate all possible fitting and
model-family explanations.

In 1,618 of 2,308 target comparisons, supplied auxiliaries changed as well.
The separate [post-selection analysis](../scripts/coupled_revision/channel.py)
crosses the two driver schedules and auxiliary histories in both orders.
It uses all matched pairs, makes no new fits and changes no choices. Of
9,232 model-by-contrast results, 168 were unresolved because a mixed
history violated a domain and five because integration grids disagreed.
All eight rare comparisons were resolved in all arms. Mixed histories
may be physically unrealistic. Their effect is model sensitivity, with no
claim of causal identification.

One useful counterexample is the glucose contrast in `v22`. Relative RMSE
was 0.556 at the parent, 0.481 in A and 0.642 in B and C. Only A passed.
B and C guarded their own prior checkpoints. A success found only in A
could therefore be lost in the other branches. Likewise a retained reversal
does not certify its depth or timing.

### Do the peaks and dips occur at the right times?

We measured [trajectory features](../scripts/coupled_revision/features.py)
after selection. Of 600 event and target combinations, 529 had a unique
observed maximum inside the event. For those 529, B put the global maximum
closer to its observed time than A in 84 cases, at the same distance in
411 and farther away in 34. The tallest of two nearby peaks can switch
even when both are well localized. The timing measure compares global
maxima and can penalize such a switch.

| Mean absolute error | Parent | A | B | C |
|---|---:|---:|---:|---:|
| Time of maximum as a share of event duration, 529 traces | 9.00% | 9.07% | 8.86% | 8.86% |
| Maximum level in training standard deviations, 529 traces | 0.06975 | 0.06979 | 0.06679 | 0.06687 |
| Final level in training standard deviations, 600 traces | 0.04647 | 0.04499 | 0.04411 | 0.04413 |

Of the 129 observed peak–dip–peak patterns, B retained the ordering in 76.
In 14 of those 76 the drop measured at the **observed** peak and trough
times was less than half the observed drop. Measuring at the forecast's
own peak and trough gave only five such cases. The corresponding counts
for A were ten and five out of 73. The half-depth comparison is a
descriptive check introduced after the run. It played no role in selection.

For example, in `v17`, `train_015`, glucose fell by 1.359 between minutes
81 and 97. A predicted a fall of 1.344. B predicted a fall of only
0.000123 over those minutes, although it predicted a dip of 0.737 between
minutes 80 and 91. Its event NMSE still improved from 0.007175 to 0.005969.
Choose **Shallower dip** in the report to compare both intervals.

## Scope and verification

- The revision engine dispatches on registered mathematical representations
  and declared constraints. It screens edits within the existing graph.
  It cannot create a missing state or link. Port adapters inherit the
  coordinate systems, balance rules and stability obligations of earlier
  constructors. Transfer to unregistered representations remains open.
- Renaming channels, variables and events **after compilation** reproduced
  all 84 selections and slot histories. This holds coordinate ordering
  fixed. Different public presentations could already have different
  parents, as in `v06` and `v20` above. This check does not test upstream
  interpretation or invariance of the original model construction.
- The incoming assessment projected paths on 26 variants and had no
  projected path check on two. Nine cases retained conditional exact-match
  warnings. None of these reports certifies the scientific interpretation.
  The supplied tasks lack a calibrated observation-error likelihood.
- All 112 model records reproduced 1,632 training rollouts exactly.
  We also removed the evidence files, reversed event order and predicted
  each event separately with only the model, index and input schedule.
  All 1,632 predictions matched the batch calculation exactly.
  A separate three-eighths Runge–Kutta integration and alternate
  operation evaluator using the same base field differed by at most
  \(6.11\times10^{-7}\) training standard deviations. These are numerical
  replay checks. New-event predictive accuracy remains unmeasured.
- The CPU and GPU stages, audit, renaming, effort control and sensitivity
  results are resumable. Repeating the local stages preserved the contents
  of all 4,088 JSON and timing records. The ACES generation used one H100
  job, `2596924`. The local pipeline reuses the authenticated cached replies.

## Local reproduction

The compact archive requires only the matching checkout and scientific
environment for [prediction and replay](../scripts/coupled_revision/archive.md).
The commands below use the complete original study directory, training
snapshots and local 20B receipts. They do not submit a job. Run from the
project root.

~~~bash
set -e
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
A=output/coupled-revision-20261222
E=output/equation-choice-20261220/source
U=artifacts/phase-c-development-final-v2/public
args=(--root "$A/study" --source "$E" --public "$U" --workers 4)
for stage in prepare controls hybrid
do
    python -m scripts.coupled_revision.run "$stage" "${args[@]}"
done
for stage in audit labels effort
do
    python -m "scripts.coupled_revision.$stage" "${args[@]}" --out "$A/$stage"
done
python -m scripts.coupled_revision.channel "$A" --workers 4
python -m scripts.coupled_revision.results "$A"
python -m scripts.coupled_revision.report "$A"
python -m scripts.coupled_revision.package build "$A"
python -m scripts.coupled_revision.package verify "$A/coupled-revision.zip" --workers 4
~~~

The output directory holds `REPORT.html`, `EQUATIONS.txt`, the replay
archive, data tables and `summary.json`. The separate `features.csv` file
lists peak and dip measurements for all 2,400 traces. The primary plan digest starts
with `d2e23127` and the audited summary digest starts with `ab026282`.
The additional input diagnostic is recorded separately under `channel/`.
