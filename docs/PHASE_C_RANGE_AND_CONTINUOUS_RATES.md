# Temperature range and continuous rate estimation

## Why the previous experiments used a grid

The memory decay and temperature feedback are real-valued ODE parameters. The earlier grid made it possible to exhaust a declared budget, compare the same equation at exactly the same rates and certify exclusions at each sampled pair. No data property forces either parameter to take a grid value. An upper bound proved at 70 pairs says nothing conclusive about the best value between them.

For a memory equation with decay \(d>0\), the response to an input at time \(s\) contains \(\exp[-d(t-s)]\). The target feedback \(a\) also enters through an exponential. Fixing \(a,d\) makes each forecast an affine function of the remaining gains, offsets and shared initial value,
\[
\hat y_e(t_i)=b_{ei}(a,d)+A_{ei}(a,d)\theta .
\]
We can minimize fitting NMSE over \(\theta\) with linear constraints on the sampled trajectories. A successful conditional solve or a verified exclusion has a precise meaning at that rate pair. Moving either rate changes the response matrix. The same efficient inner solver can be used at each point visited by a bounded continuous optimizer. The outer objective is the result of this inner optimization. Both feasibility and which constraints bind can change as the rates move. Multiple starts and independent trajectory replay are useful. A local optimizer supplies a candidate and a measured objective; excluding a whole rectangle of rates would require a bound valid over the rectangle. This is a constrained version of the idea behind variable projection. An earlier, simpler latent-model constructor in this project already optimized log rates continuously. [Variable projection, O’Leary and Rust](https://www.nist.gov/publications/variable-projection-nonlinear-least-squares-problems) · [Earlier continuous-rate fitter](../src/autoformalism/research/public_latent_equations.py)

## Matched experiment

The [previous search](PHASE_C_LOCAL_ENDPOINT_RATES.md) found that many fits overpredicted the temperature range on a feed-only fitting event when asked to recover one eighth of the measured reversal. The current rule protects the upper range on **every fitting event** where the scalar parent passed the registered excursion check. If the observed range plus its existing tolerance is \(R_e\), require
\[
L_e \le \hat y_e(t_i) \le L_e+R_e \quad\text{for every sample }i.
\]
There exists such a number \(L_e\) exactly when the sampled forecast range is at most \(R_e\). The auxiliary number is part of the fit and adds no variable to the dynamical model. Equivalently, the fitter can impose whichever differences between two predicted samples violate the upper bound. The lower range limit and peak timing, count and magnitude are checked by replaying the fitted ODE. This rule does not bound between-sample extrema.

The first comparison uses the previous 70 rate pairs and 18 reversal demands for the same squared-input equation. It preserves the former candidates, records which feasible coefficients can be reused, and applies fixed-rate bounds before paying for a new fit. The second comparison fixes the demand at 12.5% and asks how to spend a smaller budget of 36 rate proposals. The grid and continuous methods receive the same two starting points from the earlier fitting results, the same rate bounds, and the same inner fitter with the new range constraint. The continuous method uses two bounded Nelder–Mead searches in the logarithms of feedback magnitude and positive memory decay. The grid comparison samples existing rate pairs with a farthest-point rule. Repeated evaluations count against the proposal budget. All rate choices use fitting events alone.

For both comparisons, the active rotation uses eight fitting events, four selection events and four confirmation events from the public training partition. The selection and confirmation panels also exchange roles. Model choices are sealed before confirmation. Reusing these interventions measures sensitivity to the choice of training panel. It does not establish accuracy on independent official validation or test events.

## What changed on CSTR-hard

Enforcing the range on the five fitting events where the scalar parent had already passed let the same equation recover **12.5% of the measured intervention-dependent reversal**, up from 6.25%. Recovery is the smaller of the two fractions achieved on the opposite-signed temperature differences. At the qualifying grid point the two observed differences were +1.351 K and −0.333 K. The fit produced +0.169 K and −0.042 K. On `train_008` the earlier fit at this same demand predicted a 14.836 K swing. The new fit brought it to the allowed 14.348 K, against 11.956 K observed.

| Search at 12.5% recovery | Rate pairs visited | Pairs passing all fitting checks | Best qualifying fitting NMSE | Revisions passing either selection panel |
| --- | ---: | ---: | ---: | ---: |
| Grid control | 36 | 0 | — | 0 |
| Continuous optimization | 36 | 18 | 0.016893 | 0 |
| Complete reference grid | 70 | 1 | 0.018565 | 0 |

The two smaller searches visited the same two starting points. The continuous search evaluated 34 additional pairs between grid locations. The 18 passing pairs clustered near the same solution. The lowest fitting NMSE occurred at feedback −0.79559 and decay 1.13713. Both local searches reached their budget. This comparison identifies better coefficients for this equation. The optimal continuous rates and their identifiability remain unknown.

Over all 18 recovery demands on the full grid, the bounds excluded 681 of 1,260 combinations before fitting, compared with 460 under the previous constraints. The runner reused 269 verified coefficient vectors and attempted 310 new solves. Of the 579 evaluated combinations, 563 produced verified fits and 16 remained numerically unresolved. The number of fits recovering the requested signs and preserving all earlier fitting successes increased from 170 to 209. The largest certified recovery ceiling across these 70 rate pairs was 18.58%. The bounds exclude 25% on this grid. Between sampled pairs the achievable recovery remains open.

All 39 additional qualifying grid fits met the selection NMSE limit of 0.1 on each of the two panels. Every one nevertheless lost an earlier excursion and turn check on the feed-only interventions. The continuous fits also failed to transfer. The lowest-loss qualifying continuous model predicted a 10.20 K swing on `train_007`, against 7.29 K observed. Its peak arrived at time 10.4, against 11.9 observed. In the full menu the original rotation retained the scalar model, with confirmation NMSE 0.00409. Exchanging the selection and confirmation panels retained the earlier product-term model, with confirmation NMSE 0.02810. The comparison restricted to the two rate-search methods and the scalar parent retained the scalar parent on both panels.

For the next family search, use fitting events to test whether a small change can distinguish interventions in feed temperature while keeping the scalar response where it already works. The squared jacket-input term vanishes throughout the two feed-only selection events. Its gain cannot directly correct those traces at fixed shared dynamics. Continuous refinement is worth keeping when a family merits further parameter search. Here, a lower fitting NMSE changed neither forecast decision. [Forecasts, equations and both search traces](../output/range-constrained-rates-20261205/cstr-hard/REPORT.html)

## Reproduce locally

The commands below use the saved training experiments listed in the [previous search](PHASE_C_LOCAL_ENDPOINT_RATES.md). Add `--replay` to either search command to require the saved fits. The public packet is read only from its training split.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
history=output/witness-nonlinear-training-v1/cstr-hard
source_models=output/witness-memory-paths-20261205/cstr-hard
old=output/local-endpoint-rates-20261205/cstr-hard
endpoints=output/protected-endpoint-search-20261205/cstr-hard
result=output/range-constrained-rates-20261205/cstr-hard
cont=output/continuous-range-profile-20261205/cstr-hard
common=(--public "$packet" --history "$history" --source "$source_models" --reference "$old")
.venv/bin/python -m scripts.run_range_constrained_rates "${common[@]}" --endpoints "$endpoints" --root "$result" --workers 4
.venv/bin/python -m scripts.run_continuous_range_profile "${common[@]}" --root "$cont"
.venv/bin/python -m scripts.audit_range_selection --root "$result" --public "$packet"
.venv/bin/python -m scripts.report_range_rates --root "$result" --continuous "$cont" --public "$packet" --reference "$old"
```
