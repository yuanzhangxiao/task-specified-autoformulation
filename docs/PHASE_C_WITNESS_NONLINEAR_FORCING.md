# Choosing a nonlinear equation from a measured violation of superposition

**Three one-coefficient additions can distinguish the four CSTR-hard training interventions that the affine equations must confuse. None improved the scalar parent's confirmation NMSE on the two rotations where those additions were nominated.** Squaring feed temperature improved one previously failed selection check. Squaring jacket-feed temperature gave the best fit and the only correctly signed contrast among the three fitting-screen survivors. The remaining errors differ enough to affect which equation is returned. [Equations, forecasts, residuals and event-level checks](../output/witness-nonlinear-training-v1/cstr-hard/REPORT.html)

## From a contradiction to candidate equations

The prior training search supplied the scalar terms and one latent state driven by feed temperature. The present algorithm takes that structure, the public input contract and eight whole fitting events. It refits every coefficient, including the shared hidden initial value. The nonlinear vocabulary is specified in advance. The input names, centers, histories and eligible terms come from the data. No proposer or simulator equation enters the search.

1. Reuse the exact affine-superposition check. On matching event grids, find a weighted sum of up to four input histories, offsets and observed initial targets that vanishes identically even though the same weighted sum of observed outputs differs at a recorded time. Use the strongest certified discrepancy per grid. An inconclusive search leaves nonlinear nomination unresolved.
2. Generate every square and pairwise product of the supplied inputs, centered at their median initial values on the fitting events. For a candidate feature, form its weighted history up to the observed discrepancy. Products of linearly interpolated inputs are piecewise quadratic, so checking their three polynomial coefficients per interval is exact. A feature that still vanishes on any registered contradiction cannot resolve them all by itself. Retain features that break every registered relation in time.
3. Add **one** retained term to each equation under comparison. Single-input terms take precedence for the ranked policy. Among equal-complexity terms, prefer the one varying on more fitting events, then break ties by name. The exact screen tests a necessary condition. The fitted coefficient and dynamics determine the direction and size of the output response.
4. Reuse the earlier held-input reversal test for scalar equations, and the quiet-event and turn constraints for fitting. At fixed target feedback and latent decay the forecast is affine in the remaining coefficients. Minimize mean whole-event squared error under the constraints and replay the fitted ODE. Numerical difficulties remain explicit. The scalar incumbent is available to every selection policy.
5. Compare forecast policies at the same budget of memory rate pairs. Evaluate all four selection events under the earlier rule, seal the choices and only then score the four confirmation events. A strict choice passes all applicable fitting and selection features and both panel NMSE limits of 0.10. A protected improvement can retain some fitting failures if it gains a feature, preserves earlier passes, reproduces the required turns and passes all selection features and both NMSE limits. The policy can retain the parent or abstain.

For CSTR-hard, write the inherited scalar rate as
\[
L=b_0+b_1 C_f+b_2 T_f+b_3(T-T_{jf})+b_4\dot C_f .
\]
The memory equations are
\[
\dot T=L+z+\gamma\phi(u),\qquad
\dot z=g(T_f-\bar T_f)-d z,\qquad
T(0)=T_{\rm observed}(0),\quad z(0)=\zeta .
\]
Here \(\bar T_f\) is the mean feed temperature over fitting samples, \(d>0\) and \(\zeta\) is shared. The affine memory control has \(\gamma=0\). The scalar control uses \(L\) alone.

## Results on the original split

Across the four fitting events 000, 006, 010 and 014, the weighted measured temperature was **+1.351 K at time 25.7**. Every shared affine model in the certified class predicts zero, implying that at least one of the four forecasts must err by at least **0.3973 K** at that time. Three of six quadratic terms escaped this constraint. Their weighted input histories were proportional on these four events, so this evidence alone could not distinguish them. The other three terms all involved feed concentration.

| Fitting-screen survivor | Fitting shapes · NMSE | Selection shapes · NMSE | Confirmation shapes · NMSE | Predicted weighted difference |
|---|---:|---:|---:|---:|
| Scalar incumbent | 35/45 · .03228 | 24/24 · .01731 | 26/26 · .00409 | 0 K |
| Affine memory | 41/45 · .02528 | 21/24 · .02935 | 26/26 · .00860 | 0 K |
| Add \((T_f-350)^2\) | 40/45 · .02480 | 22/24 · .02603 | 26/26 · .00655 | −.228 K |
| Add \((T_{jf}-330)^2\) | 42/45 · .00794 | 20/24 · .03725 | 24/26 · .00722 | +.238 K |
| Add \((T_f-350)(T_{jf}-330)\) | 41/45 · .02488 | 20/24 · .03167 | 25/26 · .00755 | −.203 K |

Counts are passed/applicable trajectory checks. Each of the four memory families supplied exactly one fitting-screen survivor on its full 48-pair grid. All four survived at the same rate pair, with target feedback −1.21428 and latent decay 6.38943. They preserved the quiet fitting event and four signed temperature changes. On selection event 013 the feed-temperature square corrected the total excursion and retained the timing of the extrema. The magnitude of the valley and the late recovery still failed.

## What the search budget bought

The affine-memory and first-ranked nonlinear policies each spent 48 rate pairs per fitting group. The breadth policy spent 16 per term when three were available, starting at a common fitting pilot and spreading the other trials across the grid. Its 16 pairs omitted the only fitting-screen-surviving pair in the full audit. This explains why breadth returned the scalar parent in both rotations with nonlinear candidates. The full family audit used 192 memory pairs on the first fitting group, including the affine control. Protected scalar refits were skipped because scalar equations with any of these static terms cannot reverse during an input hold. Budget matching counts profiled rate pairs. Feasibility and optimization work can differ within a pair. The first fitting group had 71 unresolved memory fits across the four families.

| Fitting events and panels | Scalar-only policy | Affine-memory policy | First-ranked policy | Breadth policy |
|---|---:|---:|---:|---:|
| Even, original selection | scalar .00409 | scalar .00409 | scalar .00409 | scalar .00409 |
| Even, swapped selection | scalar .01731 | memory .02935 | feed square .02603 | scalar .01731 |
| Odd, first selection | scalar .12697 | memory .12057 | memory .12057 | memory .12057 |
| Odd, swapped selection | abstained | abstained | abstained | abstained |

Entries give the returned forecast and its confirmation NMSE. On the odd fitting group the exact audit found no measured affine discrepancy, so both nonlinear policies followed the affine-memory policy. On the odd group's first selection panel the memory passed all 21 checks, then passed only 15/24 on confirmation. The four rotations reuse the same sixteen public training events and the previously discovered scalar support and lag driver. They measure sensitivity to intervention choice. They cannot establish an accuracy guarantee on independent tasks. Official validation and test were excluded throughout. The alien-device control had no previously qualifying parent/driver combination and performed zero fits. [Alien-device decision](../output/witness-nonlinear-training-v1/alien-hard/REPORT.html)

## Can these terms reproduce the measured reversal?

An additional analysis used only the fitting events. With the archived weights, the measured difference is approximately
\[
Y(t)=-T_{000}(t)+0.7T_{006}(t)-0.7T_{010}(t)+T_{014}(t).
\]
It reaches **+1.351 K at 25.7** and **−0.333 K at 27.0**. The initial target and the affine forcing histories cancel under the exact weights. The centered quadratic input histories combined with these same weights are either identically zero or multiples of one function \(p(t)\) of a single sign over the whole event. This can be checked exactly interval by interval under the public interpolation rule.

At any constant target-feedback rate \(a\), the differential equation therefore predicts
\[
\widehat Y(t)=k\int_0^t e^{a(t-s)}p(s)\,ds .
\]
The exponential is positive and the shared coefficient \(k\) can change the sign only for the entire curve. This covers even a sum of the six direct quadratic terms in this model. The inherited linear lag contributes zero to the weighted difference. At least one of the four individual temperature forecasts must miss by at least \(\min(1.351,0.333)/\sum_e|w_e|\), **0.0979 K** using unrounded measurements. At the inherited target-feedback rate, a separate numerical minimax calculation yields a **0.2778 K** individual error floor using times 6.3 and 25.8. These bounds concern noiseless temperatures and the stated shared initialization. The materiality of either error depends on the task tolerance. For scale, the quiet-event tolerance here was 0.6224 K. The audit ran after selection and did not change any decision in the table. [Fitting-event proof and supporting values](../output/witness-nonlinear-training-v1/cstr-hard/contrast-audit.json)

## Decision

The follow-up tested both placements of the same feature and measured the forecast price of recovering a reversal. [Immediate and delayed forcing experiment](PHASE_C_IMMEDIATE_AND_DELAYED_FORCING.md)

Keep the scalar forecast on the original split. Use the entire observed contrast, including sign changes, before allocating fits to the next equation family. If resolving the reversal is a target, a bounded next experiment would allow the same input feature to act both immediately and through the existing memory state. Opposing gains can then generate an early response and a later reversal. The data still have to show whether this repairs recovery and preserves the quiet and peak checks. Start each family at the previously qualifying parent rates and count the cost of finding those rates when comparing search policies. [Earlier quiet and turn refit](PHASE_C_QUIET_TURN_REFIT.md) · [Decision framework](PHASE_C_DECISION_FRAMEWORK_STATUS.md)

## Reproduce

Run from the project root using the existing training receipts. Replay recomputes choices, numerical forecasts and shape checks from saved fits.

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
task=cstr-hard
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
args=(--public "$packet" --source "output/quiet-turn-memory-training-v1/$task" --upstream "output/automatic-memory-training-v1/$task" --root "output/witness-nonlinear-training-v1/$task")
.venv/bin/python -m scripts.run_witness_nonlinear "${args[@]}" --report
.venv/bin/python -m scripts.run_witness_nonlinear "${args[@]}" --replay
.venv/bin/python -m scripts.audit_witness_contrast_curve --root "output/witness-nonlinear-training-v1/$task" --public "$packet" --group even --feedback=-1.2142804820504023
.venv/bin/python -m scripts.run_witness_nonlinear "${args[@]}" --replay --report
~~~
