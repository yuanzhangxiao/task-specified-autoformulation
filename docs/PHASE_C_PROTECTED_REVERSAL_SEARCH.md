# Measuring a repair while preserving earlier forecasts

On CSTR-hard, the strongest fitted revision that kept the earlier successes recovered **0.208%** of the measured temperature reversal across four interventions. At the next tested level, **0.244%**, no fitted candidate kept them all. Using a mathematical bound before fitting saved **360 of 864 fits** and returned the same candidates and decisions as the exhaustive reference. [Equations and forecast plots](../output/witness-fraction-search-20261205/cstr-hard/REPORT.html)

## A general rule for deciding whether to fit

The search can omit a candidate whenever a verified lower bound on its fitting loss, with the required repair in force, strictly exceeds the acceptance limit. The bound must apply to every remaining choice of parameters in that candidate and use the fitter’s loss normalization. A numerical fit with a high loss supplies an upper bound on the achievable loss and cannot justify this exclusion.

For example, write the measured contrast as the weighted sum of observations from several aligned events. Suppose every admissible forecast has absolute error in that contrast of at least \(b_t\) at time \(t\). For an equally event-weighted squared-error objective with \(N\) fitting events, where event \(j\) scores \(n_j\) samples at scale \(s_j\), Cauchy–Schwarz gives

\[
L_F\ \ge\ \frac{\sum_t b_t^2}{N\sum_{j} w_j^2 n_j s_j^2}.
\]

The numerator sums bounds from distinct scored times. A single bound on the maximum error can enter once. Taking the maximum of independent valid lower bounds is safe even when they use overlapping events. The conversion uses no knowledge of reactors, units or equation vocabulary. It can consume bounds for nonlinear or latent models when those bounds cover the whole proposed parameter family. For a loss averaged across targets, the target’s actual weight must also enter the conversion. A parameter-specific residual can guide refitting but cannot prune the entire family. [Conversion and synthetic checks](../src/autoformalism/research/contrast_nmse_screen.py)

### Where this experiment gets its bounds

For the previously fitted family and fixed rates, the observed preparation and all affine forcing cancel in a particular four-event combination. Two shared coefficients remain. If \(X\) contains the immediate and delayed responses to one unit of the nominated product, its entire predicted contrast is \(X\beta\). The required fraction \(f>0\) is a lower limit on the ratio of predicted to observed contrast at **both** the positive and negative measured extrema. Zero denotes the unconstrained fit.

1. At each fitting time, express the response row in terms of the two extremum rows. When the signs yield a one-sided prediction bound, measure its distance from the observation. Apply the loss inequality to one time or to all distinct times. Ill-conditioned extremum rows leave this test unresolved.
2. Independently use all times jointly. A fit meeting the NMSE budget must lie inside the ellipsoid \(\lVert X\beta-y\rVert_2^2\le L_{\max}N n s^2\sum_jw_j^2\) on the common grid. Bound the largest possible smaller ratio at the two extrema over that ellipsoid. Any convex mixture of the two ratios bounds their minimum from above. Minimizing the mixture’s upper bound uses a one-dimensional search with rational arithmetic and outward rounding. This test can work even when inversion of the two extremum rows is ill-conditioned. A required fraction above the certified ceiling rules out that fit. [Full-contrast calculation](../src/autoformalism/research/witness_fraction_ceiling.py)
3. Keep each exclusion attached to its rates, feature, required fraction, fitting events and objective. A numerically unavailable certificate leaves the combination eligible for the other checks and fitting. Both proofs refer to the tabulated response. Applying them to uncertain input histories or a continuous-time integrator with material approximation error requires corresponding error bounds.

## How the search was run

The inherited equation placed the same square or product of inputs in the target derivative and in one existing memory-state derivative. The inherited rates and three features were fixed before this experiment. The algorithm used the same NMSE ceiling (0.10), quiet-event limits, fitting turns and protected trajectory features as before. It made no LLM calls. [Model and previous experiment](PHASE_C_IMMEDIATE_AND_DELAYED_FORCING.md)

On eight fitting events the algorithm first tried 11 fractions between zero and one. It subdivided every interval whose lower tested fraction gave a sign-correct protected fit and whose higher tested fraction did not, using seven interior points and all original term/rate combinations. This refinement used fitting events alone. It does not assume that success must vary monotonically with the requested fraction. A region missed by the initial grid can still contain good fits. At each fraction the fitter minimized trajectory error subject to the quiet, turn and signed constraints, then replayed the equations to check the remaining shapes. A failed shape check for one solution leaves other coefficient vectors at that rate unresolved.

There were 16 rate pairs, three products, and 18 tested fractions. The pre-fit checks excluded 360 combinations. Of the 504 attempted by the screened search, 183 yielded verified models, 156 reported fixed-rate LP infeasibility, and 165 were numerically unresolved. Six unconstrained fits passed the protected fitting checks and missed the reversal. Nine positive-fraction fits passed those checks and reproduced both signs. These are fits across different required fractions, not nine different mechanisms. The first, single-time proof alone would have skipped 21 fits. Summing over times would have skipped 54. The joint calculation covered all 360 exclusions. The exhaustive comparison ran the omitted fits separately, reused the same 504 results, and checked fitting-eligible IDs and selection decisions. These are fit counts. Wall-clock savings were not measured. [Audit receipt](../output/witness-fraction-search-20261205/cstr-hard/audit.json)

## What the fitted models achieved

The best protected fit reached 0.20752% of both sides using jacket-feed temperature squared. It had fitting NMSE 0.01739. At the inherited rates the full-contrast calculation bounds recovery at **3.29%** even when all individual shape requirements are relaxed. That upper bound applies to those rates. Seven of the other 15 rate pairs still permit 100% under the relaxed bound.

| Four-event temperature contrast | Observed | Best verified fit preserving earlier successes |
|---|---:|---:|
| Positive extremum at 25.7 | +1.35078 K | +0.002803 K |
| Negative extremum at 27.0 | −0.33292 K | −0.000691 K |

At the first unsuccessful fraction of 0.24414%, two models at the inherited rates missed just the late change on event 014. At a 50% requirement, a cross-product model recovered both requested magnitudes while keeping fitting NMSE at 0.08441, but lost eight earlier passing checks across events 006, 008 and 014.

The original four-event selection panel retained the scalar parent. Its four-event confirmation NMSE was 0.00409. Swapping selection and confirmation selected a small cross-product revision; confirmation NMSE was 0.02810 versus 0.01731 for the parent. The odd-index fitting events supplied no reversal witness, so that panel kept the existing fallback policy. The separate alien-device replay had no eligible starting model and performed zero fits. No official validation or test events were used. The results support retaining the scalar parent for now.

**Next experiment.** Put previously successful late-change and terminal-level requirements directly into the fit whenever the predicted levels are linear in the remaining coefficients. Each requirement is then a pair of linear inequalities at known times, including interpolation at the start of the late window. Keep the nonlinear peak and turn checks on independent whole-event replay. This tests whether the loss of late recovery comes from the way coefficients are chosen before expanding the equation family.

## Reproduce

From the checkout with the [preceding fitting-only receipts](PHASE_C_IMMEDIATE_AND_DELAYED_FORCING.md#reproduce), run the following in Bash.

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
result=output/witness-fraction-search-20261205/cstr-hard
args=(--public "$packet" --history output/witness-nonlinear-training-v1/cstr-hard
      --source output/witness-memory-paths-20261205/cstr-hard --root "$result")
.venv/bin/python -m scripts.run_memory_fraction_search "${args[@]}" --workers 4 --audit
.venv/bin/python -m scripts.run_memory_fraction_search "${args[@]}" --replay --audit
.venv/bin/python -m scripts.render_memory_fraction_search --public "$packet" --root "$result"
~~~

Omit the optional exhaustive audit for a screened decision. The run verifies the upstream implementation and training data, records both waves of pre-fit evidence, checkpoints each fit, and seals the selected models before confirmation scoring. [Runner](../scripts/run_memory_fraction_search.py)
