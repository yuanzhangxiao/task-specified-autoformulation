# Should a missed trajectory feature trigger another revision?

22 December 2026 · training data only · 28 presentations of 16 numerical datasets

**For the main forecast, stop after the combined procedure.** If explaining
trajectory shape is an explicit goal, allow one extra pass for discrepancies
that repeat on the same output. Refit first. Require stronger evidence before
adding a term. Keep any resulting equation as an inspectable alternative.
An isolated discrepancy still belongs in the report. The earlier procedure
for a distinctive intervention remains active even if the input occurs once.

Orion and Astra tested the same decision across the suite. A single extra
pass recovered 13 of 422 missed features on the events used for fitting.
The improvements came from seven distinct schedules across five numerical
datasets, all from the glucose–insulin benchmarks. Adding isolated misses
to the search cost 145 more fits and changed no full-data recommendation.
Continuing after success cost 54 more fits and repaired nothing else there.

All 408 forecasts remain available. We left the original models, formal
specifications and their assessment unchanged. Official validation and test
data stayed closed. These are development results.

## What changed on the full training data?

The starting point is the standalone [combined procedure](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md#using-both-changes-together).
Here a fit is an attempted optimization with up to 36 solver requests.
The table gives additional work relative to stopping there. Policies can
share saved attempts. Their costs describe running each one by itself.

| Decision | Extra fits | Models changed | Added terms / states | Features gained / lost | Mean NMSE |
|---|---:|---:|---:|---:|---:|
| Stop | 0 | 0 | 0 / 0 | 0 / 0 | 0.0089163 |
| Refit the top three recurring groups | 42 | 3 | 0 / 0 | 4 / 0 | 0.0088990 |
| Also try equation changes requiring two repairs | 102 | 3 | 0 / 0 | 4 / 0 | 0.0088990 |
| Require two repairs, consider all recurring groups | 193 | 3 | 0 / 0 | 4 / 0 | 0.0088990 |
| Require one repair and support from other events | 193 | 8 | 5 / 2 | 13 / 0 | 0.0087856 |
| Require one repair, drop the support check | 193 | 8 | 5 / 2 | 13 / 0 | 0.0087856 |
| Also include isolated misses without that check | 338 | 8 | 5 / 2 | 13 / 0 | 0.0087856 |
| Allow partial repairs of any miss | 308 | 12 | 8 / 4 | 12 / 0 | 0.0088365 |
| After a supported change, try another refit | 214 | 8 | 5 / 2 | 13 / 0 | 0.0087856 |
| Also try another equation change if refitting stalls | 247 | 8 | 5 / 2 | 13 / 0 | 0.0087856 |

The [original comparison](PHASE_C_FEATURE_REVISION_PLAN.md) prioritized
the top three recurring groups and required two repairs for an equation
change. All its gains were available from refitting alone. The
[support check and second refit](PHASE_C_FEATURE_STOPPING.md) and
[second structural search](PHASE_C_FEATURE_SECOND_EDIT.md) were exploratory.
We had seen full-data fits when we specified them. We wrote down the
[one-pass candidate](PHASE_C_FEATURE_LAST_PASS.md) before scoring any
omitted schedules. No policy chooses among these rows separately by task.

### What counts as a miss?

One feature concerns one measured output during one event. A trajectory
can have a correct peak time and an incorrect peak height. Count those
separately. A high–low–high pattern counts once, even if seven tests fail.
Unobservable features supply no evidence either way.

| Feature | Agreement required |
|---|---|
| Final value | Within 20% of the measured range, subject to a numerical and roughness floor. |
| Peak or trough time | For a unique interior extreme, within the larger of one adjacent sample interval and 5% of the duration. |
| Peak or trough level | Both the simulated extreme and the simulated value at the observed time must agree within 20% of the observed excursion from the start, subject to the floor. |
| Peak–dip–peak or trough–rise–trough | Each turn must lie within half the shorter gap, allowing at least one adjacent sample interval. Both swings must agree within a factor of two, on both the measured and simulated time points. |

These are inherited descriptive tolerances. They do not estimate
measurement error. See the [detector](../scripts/protected_rehearsal/shapes.py)
and [feature grouping](../scripts/feature_revision/features.py).
A different detector can credit the same curve differently.

Of 2,103 measurable features on 600 output curves, 1,681 passed initially
and 1,694 passed after the supported pass. **409 still missed the tolerance.**
The number of passing individual checks rose from 2,934 to 2,961 of 3,787.
All 76 previously retained reversals and all 2,308 sign checks survived.
Adequate intervention comparisons rose from 2,166 to 2,171 of 2,308.
Keeping those checks still allowed small numerical losses on 38 events
and gains on 86, using a numerical threshold of 0.0000000001 NMSE.

| Feature | Missed before / measurable | Recovered | Still missed |
|---|---:|---:|---:|
| Final value | 6 / 528 | 0 | 6 |
| Peak height | 86 / 496 | 2 | 84 |
| Peak time | 78 / 496 | 2 | 76 |
| Trough level | 65 / 210 | 1 | 64 |
| Trough time | 78 / 210 | 2 | 76 |
| Peak–dip–peak | 87 / 129 | 4 | 83 |
| Trough–rise–trough | 22 / 34 | 2 | 20 |

The hardest features were the three-turn patterns. Only 60 of 163
passed even after the extra pass. In contrast 522 of 528 endpoints
already passed. A low average NMSE can mask poorly timed local extrema.

### What triggered work?

Group misses by output and kind, separating peaks and troughs. A recurring
group fails on at least two different fitting events. The direction of the
residual can differ. Of 28 starting models, 16 had recurring misses, nine
had only isolated ones and three had no detected miss. Of the 422 misses,
360 belonged to recurring groups. The three highest-ranked groups per model
covered 241. Lower ranks accounted for 119 and isolated misses for 62.

| Maximum recurring groups examined per model | 1 | 2 | 3 | 4 | 5 | 6 | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| Additional fits | 45 | 79 | 102 | 130 | 158 | 168 | 193 |
| Complete gains if an added term needs one focal repair | 2 | 4 | 6 | 12 | 12 | 13 | 13 |
| Complete gains if it needs two | 0 | 2 | 4 | 4 | 4 | 4 | 4 |

This retrospective table uses the same saved first-pass trials without
the other-event support check. The fourth rank mattered more than the
second round. A cutoff at four would be a choice based on these results.
It has no special scientific standing.

Under the one-repair rule, 176 of 193 attempts repaired no nominated
individual check, six had only partial success and two offered no checkpoint.
Nine attempts yielded a complete admissible repair, with eight winning
choices. The 36-request limit was reached in 94 attempts. Failure here
cannot establish that an equation family is incapable of a repair.

## The rule we tested

The [standalone implementation](../scripts/feature_revision/one_pass.py)
uses the public training packet and the previous fitted model. The
numerical solver works on integer row and output positions. The procedure
uses no domain name, hand-selected time, nominated physical variable,
extra model response or new language-model call.

1. Order recurring groups by the number of affected events, then the
   fraction affected, output position and a fixed order of feature types.
   Use only the fitting events at every decision.
2. Rank adjustable coordinates by their influence on the coupled trajectory.
   For each group try a protected fit of at most seven coordinates. For
   example, a time error can be addressed by changing the relative heights
   of a peak and its shoulders. The original discrete test judges success.
   If a refit qualifies, choose among the refits and stop.
3. Otherwise, estimate the change in all predicted curves from each legal
   addition. Project out changes already available locally from refitting.
   For each group try at most one ranked bounded term using an existing
   signal, square or product, and one admissible direct or filtered input.
   Each candidate starts from the same model. The sensitivity ranking is
   local and the final decision uses nonlinear rollouts.
4. Require a complete repair in the nominated group on both integration
   grids. Retain every previously passed individual check, adequate
   intervention comparison, protected response and sign. Recheck graph
   requirements, initialization, stability, per-event and per-output
   error limits. The permitted increase in mean NMSE is at most the
   smaller of 0.0001 and 5% of the original mean, plus roundoff.
5. Among eligible proposals prefer more complete focal repairs, then more
   total repairs, smaller structural cost, lower NMSE and stable index.
   Apply the support check below to the winning structural change.
   If it fails, keep the original. Never combine separate winning edits.
6. Export one model, its unresolved misses and the unchanged specification
   judgment. Retain the original when there is no qualifying edit or no
   suitable numerical adapter. The system still issues the forecast.

### What the support check guarantees

For event \(i\) let \(d_i\) be the previous NMSE minus the proposed NMSE,
averaged over outputs. Hold fitted coefficients fixed. On each replay grid
require \(n \ge 2\) and

\[
  \min_j \frac{1}{n-1}\sum_{i\ne j}d_i
  =\frac{\sum_i d_i-\max_i d_i}{n-1}>10^{-10}.
\]

The largest improvement gives the smallest remaining sum when removed.
The check therefore costs linear time once the forecasts exist. No single
event can account for the entire numerical advantage. This does not imply
that every event improved, that the repaired feature repeats on another
event or that the new mechanism is necessary. No coefficients are refitted
in this calculation.

For \(p\) observed outputs there are at most \(7p\) groups and at most
three optimizations per group. The extra pass therefore takes at most
\(21p\) optimizations, \(756p\) solver requests and \(63p\) candidate audits.
Ranking, derivative calculations and independent replays have additional
costs. There is no global optimum or generalization guarantee.

The standalone implementation made 193 extra fit attempts and 5,335
solver requests. The combined procedure had used 474 attempts and 7,956
requests after initial construction. The pass added 41% more attempts
and 67% more requests to that **revision** budget. The matched comparison
used 5,343 extra requests. The difference arose from ordering constraints
that were numerically equivalent. Ordering by position for standalone use
preserved the selected edits and feature decisions.

## What did extra complexity buy?

A term is one added contribution to one equation. State and parameter
counts include the rest of the model. The previous totals of 14 and 20
were across 28 models under different rules. The optional pass increased
the second total from 20 to 25. The resulting 28 models had zero, one,
two or three extra terms in 11, 10, 6 and 1 cases respectively. Median
model size was three states and 16 coefficients. The largest counts were
11 states and 32 coefficients. A bound on size helps inspection, but an
interpretable meaning for each latent state remains a separate question.

| Change allowed | Gained / lost | Mean NMSE | New terms / states / constants |
|---|---:|---:|---:|
| Only refit coefficients for all recurring groups | 4 / 0 | 0.0088990 | 0 / 0 / 0 |
| Also keep winning terms on existing states | 7 / 0 | 0.0088054 | 3 / 0 / 3 |
| Also keep winning terms with one new state | 13 / 0 | 0.0087856 | 5 / 2 / 7 |

The first row takes 81 attempts. The second row vetoes a new state after
selection and still pays for the 193-attempt search. It does not rerank
candidates. Both new states represent the same filtered input in two
presentations of the same experiment. Keeping the existing states retained
about 85% of the reduction in mean training NMSE. This is a useful option
if explaining an extra state is difficult. The 42-attempt refit of just
the top three groups recovered the same four features as all 81 refits.
Across all variants the supported
pass reduced mean NMSE by 1.47%. Four changes exceeded both 0.0001 and
5% of the smaller NMSE. Giving the 16 distinct numerical datasets equal
weight lowered mean NMSE from 0.007809 to 0.007695.

### One extra coefficient supplied most of the numerical improvement

In v08, an anonymous presentation of a perturbed task, the algorithm
reused a state \(x\) driven by the supplied input \(u_{01}\). Rounded
equations illustrating the change are

\[
\dot x = 0.010654(u_{01}/1.5525-x),\qquad
\Delta\dot v_{01} = 1.1014
  \tanh(x/0.9762)\tanh((v_{01}-172.5833)/142.2202).
\]

The second factor lets the effect of the filtered input depend on the
current output level. The scalings are fixed by the constructor. One
coefficient is new and existing coefficients can move. On event 001 the
measured peak was at 114 minutes. The forecast moved from 96 to 101,
inside the 15-minute tolerance. The height still missed, falling from
206.38 to 205.19 against 195.80 observed. Mean variant NMSE fell from
0.014834 to 0.012836. This case alone supplied 55% of the reduction
summed across variants. The improvement does not identify a unique
mechanism.

### The new state illustrates why counting features alone can mislead

In canonical T2-hard, v21 and its renamed presentation v07, the new
state \(z\) filters meal input \(m\). The new insulin equation uses a
negative delayed contribution alongside the refitted earlier terms.

\[
\dot z=(m/30-z)/131.36,\qquad z(0)=0,\qquad
\dot I=f_{\rm old}(\cdot,\theta')-56.84z.
\]

The model grew from nine to ten states and from 21 to 23 coefficients.
NMSE fell from 0.003626 to 0.003348. The measured insulin difference
at minute 44 was 15.992. Its prediction changed from 16.002 to 15.987.

All three gains per presentation occurred on event 005. The measured
trough was at minute 252. Moving the prediction from 272 to 267 put it
exactly on the 15-minute boundary. The first drop between peaks was
14.25. The prediction changed from 30.82 to 28.06, just inside the
factor-of-two tolerance. A trough–rise–trough pattern became detectable
at minutes 63, 92 and 267 against 58, 95 and 252. These gains overlap.
On event 003 the observed drop of 1.52 from minute 38 to 46 still had
the wrong direction. The model predicted a rise of 8.55 instead of its
previous 10.09. The new negative term is an empirical correction. Its
physiological mechanism remains unresolved.

Two smaller changes also illustrate sensitivity to a cutoff. In v18
a new input connection shifted a peak from 125 to 124 against minute 109.
In v20 a bounded term moved a predicted trough from 164.85 to 165.07
against 166.22. These changes cross the detector's threshold while
the improvement in the individual feature is small.

### Could we remove one of the new terms?

Orion deleted each of the five additions while leaving the surviving
coefficients fixed. Four lost their focal repair. The v08 deletion kept
the focal repair but lost three earlier height checks and 13 responses.
Its NMSE rose to about 0.02687. Protected warm starts of the smaller
models used 79 of 180 allowed solver requests and examined 15 checkpoints.
None recovered the focal improvement with all protections. These are
bounded local controls. They do not prove that a simpler model is
impossible.

### How sensitive are the gains to measurement criteria?

With forecasts fixed, vary every timing and level tolerance by a common
factor \(s\in[0.9,1.1]\), and permit each swing ratio to differ by a
factor of \(2^s\). The largest normalized discrepancy sets the pass
boundary of a complete feature. Sweeping every boundary gives between
seven and 14 net gains, averaging 11.09 under uniform weighting of \(s\).
Only five of the **same** 13 gains persisted across that interval.
Allowing any eligible earlier turn to match leaves 11 of the original
gains at nominal tolerances. Two wins in v06 depended on which earlier
turn the detector selected. Only three of the original gains passed
both sensitivity checks, on two distinct numerical datasets. This is a
sensitivity analysis of scores, with no refitting or model selection.

## Do the benefits recur on other schedules?

This is a robustness check. We physically removed one quarter of the
public training events at a time **before construction**, rebuilt the
whole pipeline and sealed each decision before predicting the missing
schedules. Predictions used only allowed initial values and supplied
inputs. Every schedule was forecast once. A rare intervention can be
absent from a fitting subset. A poor forecast then cannot by itself
establish that a correct equation was discoverable with that information.

Rollout NMSE divides the post-start MSE by pooled target variance in the
fitting set. Average over targets, then events, then presentations.
Recombine all four sets of omitted predictions for each presentation
before averaging. The fitting sets overlap. Presentations of the same
numerical data can also be correlated. The table compares rules on the
same events within this study.

| Decision | Fits across 112 runs | Gained / lost on 408 omitted schedules | Mean NMSE |
|---|---:|---:|---:|
| Stop | 0 | 0 / 0 | 0.0611680 |
| Top three refits | 107 | 2 / 1 | 0.0611677 |
| All recurring groups with support from other events | 464 | 3 / 1 | 0.0611574 |
| Drop the support check | 464 | 9 / 1 | 0.0612395 |
| Also include isolated misses | 900 | 9 / 2 | 0.0612313 |
| Allow partial repairs | 767 | 8 / 2 | 0.0612545 |
| After a supported change, allow another refit | 500 | 3 / 1 | 0.0611574 |
| Also allow another equation change | 554 | 4 / 1 | 0.0611653 |

All 112 models produced forecasts. There were 41 runs with recurring
misses, 37 with isolated misses only, 18 without a detected miss and
**16 whose equation format this revision code could not edit**. The
latter comprise 12 compact models, two oscillators and two response
models. This includes every reduced-data run of canonical T2-hard in
both presentations. Its forecasts remain in the table. The experiment
does not establish whether the new insulin equation transfers. All 28
models trained on the complete data were editable.

The supported pass changed 13 of 112 models. Seven were refits and six
added terms, three with filters. There were 21 extra successes on their
fitting subsets. On omitted schedules the complete tally moved from
1,624 to 1,626 of 2,103. Of 37 omitted features in the groups the winning
changes had specifically targeted, 19 had failed and two recovered.
Numerical error fell on 31 events, increased on 21 and tied on 356.
Every variant was within the practical margin of its original mean.
Giving each numerical dataset equal weight yielded 0.0535302 before and
0.0535209 after. The relative gain across the 28 presentations was 0.017%.

Dropping the support check admitted two more terms, in two presentations
of one device dataset. They gained six features between them. On the
four omitted events the error for that dataset rose from 0.244236 to
0.248834. Even a higher count of successful features can coexist with
worse numerical accuracy.

### Recurrence is a reason to investigate

| Fitting history for that output and feature | Missed on omitted events before revision | Rate |
|---|---:|---:|
| No miss | 58 / 844 | 6.9% |
| One miss | 47 / 303 | 15.5% |
| At least two | 232 / 503 | 46.1% |
| Feature absent while fitting | 21 / 33 | 63.6% |
| No supported editing procedure | 121 / 420 | 28.8% |

The first three rows pool tasks of very different difficulty.
Only 32 of 172 groups defined by presentation, output and feature
had a repeated history in some splits and zero or one miss in others.
Within that subset the pattern reversed. There were 30 misses out of
199 after repeated failure and 45 out of 176 otherwise. Removing a
difficult event can make the fitting history look better precisely
when that omitted event is difficult to predict. No calibrated
probability or causal effect follows from these rates. All three gains
and the one loss under the supported rule came from the repeated group.
Explicitly searching isolated groups recovered no isolated feature on
omitted events and lost one.

### Where a second equation helped and hurt

Across the full-data models, another 21 refits and 33 structural fits
changed nothing. Across the smaller training subsets a second 36
refits and 54 structural fits changed one model. In v06, fold 1, a
filtered input increased the number of states from six to seven and
the coefficient count from 27 to 29. The fitted time constant was about
1,187 minutes for 300-minute observations. Four more trough levels
passed on the fitting subset. On the four omitted events the model
recovered one trough level on event 008. Error on event 005 rose from
0.15889 to 0.16253. The four-event mean rose from 0.044341 to 0.045227.
This is weak support for introducing another state.

## Consequence for the freeze

Keep the combined forecast rule as the proposed primary pipeline.
For an analysis that explicitly values shape, retain a separately
labelled alternative after at most one supported pass. Report every
remaining miss. The older intervention procedure can still address a
unique input event. Do not iterate to a perfect feature count. Local
failure leaves both fitting and family adequacy open. The code is general
over its supported graph formats, and role renaming preserved the
standalone decisions. All positive full-data examples came from one
domain. This is limited evidence for generalization.

Before official evaluation, settle the formal task readings, rerun under
any changed information contract and seal the method, limits and scores.
No held-out outcome should decide which procedure goes in the main table.

## Reproduce or inspect the experiment

The [review](../scripts/feature_revision/report.py) renders a self-contained
HTML file with two panels, all 12 original rules, all curves and the
full-data equations. The two supplementary tables separate recurrence
and the additional equation change from those 12 rules. The paired CSVs
retain per-event scores, component checks, fit costs and model identities.
See the [numerical solver notes](../work/agent-comms/2026-12-22-orion-feature-fit.md)
for the continuous loss and protected optimizer.

Use a fresh output directory for new work and the same directory for
a checked resume. Use the project's scientific Python environment. Set
the public directory to the released training packets or the isolated
training copy used for the combined rehearsal. Each packet must contain
the public prompt and training data. The following uses Bash.

```bash
set -euo pipefail
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
base=output/connected-rehearsal-20261222
public="$base/inputs"
d=output/feature-revision-20261222

# Starting from public packets, produce just the two forecasters.
python -m scripts.protected_rehearsal.connected \
    --root "$base" --public "$public" --workers 4
python -m scripts.feature_revision.one_pass \
    --root "$base" --public "$public" --dest "$d/one" --workers 4
```

The archives are connected/MODELS.zip under the base directory and
one/MODELS.zip under the study directory. The second procedure does
not read any comparison results. Repeating it with the rename flag
and a fresh destination preserved the fits and all 408 forecasts after
renaming compiled roles. Independent replay in reverse event order
reproduced the exported forecasts. This checks the compiled decision
and delivery path. It does not test equivalence of natural language
interpretations or exact portability across different numerical platforms.

To reproduce the comparisons and robustness diagnostic, continue in
the same shell. The separate directories keep omitted schedules out
of the fitting inputs. The evaluation commands verify these boundaries.

```bash
python -m scripts.feature_revision.folds --public "$public" --dest "$d/splits"
for panel in full fold-0 fold-1 fold-2 fold-3
do
    part="$base"
    if [[ "$panel" != full ]]; then
        part="$d/splits/$panel"
        python -m scripts.protected_rehearsal.connected \
            --root "$part" --public "$part/inputs" --workers 4
    fi
    python -m scripts.feature_revision.cohort --compare \
        --root "$part" --public "$part/inputs" --dest "$d/$panel" --workers 4
    python -m scripts.feature_revision.second_edit --panel-name "$panel" \
        --root "$part" --public "$part/inputs" --dest "$d" --workers 4
done
for mode in fitted omitted
do
    option=()
    if [[ "$mode" == omitted ]]; then option=(--omitted); fi
    python -m scripts.feature_revision.assessment --workers 4 \
        --root "$base" --public "$public" --dest "$d" "${option[@]}"
    python -m scripts.feature_revision.ledger \
        --root "$base" --dest "$d" "${option[@]}"
    python -m scripts.feature_revision.further \
        --root "$base" --public "$public" --dest "$d" "${option[@]}"
done
python -m scripts.feature_revision.recurrence --root "$base" --dest "$d"
python -m scripts.feature_revision.report \
    --root "$base" --public "$public" --dest "$d"
```
