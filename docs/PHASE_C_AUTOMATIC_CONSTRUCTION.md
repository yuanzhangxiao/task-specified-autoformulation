# Automatic construction from public tasks and training trajectories

December 12, 2026 · [Local report with equations and validation overlays](../output/automatic-construction-20261212/REPORT.html) · [Previous fixed-equation fitting controls](PHASE_C_REFERENCE_REFITS.md)

## What was automatic?

We supplied the four public task identifiers and a common training budget. A deterministic program constructed the state inventories, dependency graphs, functional forms, parameter starts and fitted coefficients. It chose the lowest training NMSE among the candidates that passed the forecast checks. The four choices and all fit receipts were sealed before the scorer loaded validation data. No previous candidate, training receipt, coefficient vector, forecast or reference score entered construction. No language model or private simulator was used.

The **search space was designed by us**, with the benefit of past development on these tasks. The search uses existing human-reviewed public mechanism and target-composition mappings for T2 and public roles for the other tasks. Its three grammars cover specific classes of systems. There is no unrestricted conversion from arbitrary scientific prose into mechanisms here. We have seen these validation tasks before. This is a development comparison, with no blind test access or claim of independent generalization.

## Validation results

The reference is the strongest of the named historical controls used in the previous study, including the assisted balance on CSTR-easy. The allowance for a numerical match is 10% relative. The fitted model selected on training is the primary result. The last column counts candidates within the allowance, including improvements. Validation can diagnose whether search missed a good equation or selection missed a good candidate. It never replaces the training choice.

| Task | Training choice | Reference | Selected NMSE | Change in error | Forecast checks passed | Matched or beat |
|---|---|---:|---:|---:|---:|---:|
| T2-easy | t2-easy-06 | 0.0156120 | 0.0121067 | −22.45% | 4/12 | 4/12 |
| CSTR-easy | cstr-easy-01 | 2.01205e−8 | 2.01264e−8 | +0.029% | 12/12 | 1/12 |
| CSTR-hard | cstr-hard-01 | 0.00191045 | 0.000580509 | −69.61% | 10/12 | 5/12 |
| Coupled basins | basin-03 | 2.80750e−5 | 2.68335e−5 | −4.42% | 12/12 | 4/12 |

The selected models were the lowest-error eligible choices in hindsight on the first three tasks. Basin-04 scored 2.66877e−5 in hindsight. The training rule kept basin-03. The basin gain was modest and two of three validation events improved. The CSTR-easy forecast also improved on the earlier *automatic* control (2.84269e−8) by 29.2%. Very small absolute errors make ratios there sensitive to solver and interpolation choices.

### Limits on scientific interpretation

* **T2.** All three meal events improved in mean NMSE. The no-meal event worsened slightly. Mean absolute insulin rise error fell from 17.18 to 7.00 pmol/L. Dominant peak time error fell from 22.33 to 21 minutes. The first two peaks were 11 and 15 minutes early. On the split meal, the forecast smoothed the first peak and placed the maximum 37 minutes late. The model missed the one observed validation dip below fasting. End-level error increased from 3.26 to 4.82 pmol/L.
* **Missing intervention.** All four T2 candidates passing forecast checks ignore administered insulin. No validation event uses it. The post-freeze training audit found two events with matching initial observations and meal schedule, train_003 and train_015. Only the latter receives an infusion. At minute 44 the observed insulin difference was +15.99 pmol/L and the selected prediction differed by −0.043 pmol/L. Supplied tissue glucose and endogenous production also change, so this contrast alone cannot prove a particular missing equation. The fitted model is unsuitable for assessing insulin-dose interventions. Holding auxiliaries fixed, its response to that input is identically zero.
* **CSTR-hard.** All four validation events improved. Validation RMSE was 0.149 K. The registered pointwise screen contradicts all 12 forms. For the selected form, a weighted combination of five training trajectories at time 9.5 proves that some temperature error must reach at least 0.815 K, above the earlier 0.062 K tolerance. Preserving that requirement as a hard condition would force abstention. The thermal role check requires separate feed, concentration and jacket drivers. It cannot establish an actual heat decomposition. The fitted direct jacket-feed gain near the training center is negative even though the delayed gain is positive.
* **CSTR-easy and basins.** Temperature RMSE was 0.000879 K, downstream depth RMSE 0.00164 m. The inferred coordinate shift and common transfer explain useful forecast structure. Latent quantities are still unobserved. No guarantee extends beyond the sampled trajectories.

## Construction and evaluation algorithm

1. Verify the public packet and read its training events. Determine which grammar supports the public measurement layout. Use declared roles, units, composition clauses, directed transfers, and assigned delayed effects. Unsupported layouts or absent evidence can yield no candidates.
2. Generate and rank equation supports by inexpensive training proxies. Derive dependencies from the restricted expressions. Give at most 12 complete systems per task to the common screen.
   * **Coupled outputs.** For each required delayed route, add a first-order memory of the standardized driver. Allow either a direct or filtered required external drive. For a known additive component fit the residual readout. For each dynamic output, estimate the driving level from observed samples as
     \(L_y=y+\tau\,dy/dt\).
     Use finite differences only in this proxy. Try four time scales around the geometric mean of sampling interval and record duration. Test one to three optional sources per equation, a quiet or zero lower drive for unconstrained positive outputs, and an optional square for those outputs. Estimate a quiet level from the median of final-fifth means over unforced events. Rank small supports by standardized rate or readout residual, allowing a turn for each width, route and curvature choice. This implementation assumes positive required effects. During rollout, measured target histories are unavailable after initialization.
   * **One target.** Enumerate up to four terms including levels, same-unit differences and optional changes of supplied signals. Fit on intervals and screen the shortlists by free training rollout. Convert changes to a shift of the integrated coordinate. In parallel try zero to two first-order responses driven by supplied signals. With rates fixed, project onto linear response columns, including shared hidden initial values. Search five logarithmically spaced rates per equation. Consider adding one supplied-signal product, including a square, when the proxy improves by more than 5%. Give each family a turn. All rates remain continuously adjustable in the final fit.
   * **Two linked stores.** Infer orientation from the directed transfer clause and known geometry. On intervals where cumulative inflow cannot yet reach the upstream threshold, profile an outlet gain and exponent. Reconstruct upstream storage from each candidate downstream loss and profile the transfer law on the remaining intervals. Compare five fixed powers and a continuous power between 1 and 2 for each flux. Rank pairs by duration-weighted balance errors. Use the same internal flux in both volume balances.
3. Check inventory, initialization, required paths, distinct delayed memory, thermal inputs or exact transfer cancellation as applicable. Group events with equal upstream initial information and identical supplied histories up to each sample. The smallest sum of squares attainable by a common prediction in each group is the residual sum of squares around the group mean. Weight it by the scoring rule to bound post-initial training NMSE. Exclude an impossible mean target above 0.10. Separately record violations of the earlier pointwise tolerance of 0.01 training SD, including exact affine or quadratic-input superposition witnesses where supported. **We deliberately measure mean forecast coverage separately from this stricter goal.** The pointwise rule flags 13 candidates, including one T2 candidate that also failed another check. A missing witness is inconclusive.
4. Fit complete free rollouts with the existing least-squares solver on all public training events. Use seed 100 and a ceiling of 1,000 residual evaluations per candidate across two starts. A wall interruption fails the run and can be resumed. All 48 candidates reached fitting, with 22,820 residual evaluations in total. The budget applies to full fits, excluding candidate-generation proxies. The fit includes initial samples. For comparisons, exclude the initial sample, normalize each target MSE by its training population variance and average events and targets equally.
5. Reject failed rollouts, numerical disagreement above 0.01 training SD between two and four RK4 substeps per interval, sampled domain violations, lost required routes and training NMSE above 0.10. Recheck fitted T2 local signs, including the assigned memory, and a resolved positive peak glucose effect on each active training meal when other supplied signals are held fixed. Check basin upstream depth and sampled storage. These checks do not enforce continuous-time positivity during optimization. Four T2 fits lacked grid agreement, one missed the mean criterion, one failed the intervention check and two violated disposal constraints as well as the intervention check. Two CSTR-hard fits missed the mean criterion.
6. Lock one candidate per task by training score, breaking ties by parameter count and ID, or abstain. Score every numerically available frozen fit on validation with the same normalization, distinguishing failed checks from forecast-eligible results. Report the reference comparison only downstream. The optional audit replays or verifies historical validation predictions, checks event identity and metric agreement, and refines the chosen solution to 16 substeps. No comparison changed direction under refinement.

## What changed in the selected equations?

Here constants are rounded. The HTML contains the exact expressions, initializers and fitted vectors. These are outputs of the automatic program.

**T2-easy.** With standardized meal memory \(M\), insulin action \(A\), meal rate \(r\) and supplied tissue glucose \(G_t\), the selected system is

\[
\begin{aligned}
111.31\dot M &= r/1.5525-M,\\
16.54\dot A &= (I-25.587)/111.51-A,\\
14.10\dot G_p &=171.50+174.80M+1.3673(G_t-130.41)+1.3861 A-G_p,\\
24.43\dot I &=\max\{25.587,-6.689+1.869(G_p-172.59)+106.35M+542.54M^2\}-I,\\
U &= U_{ii}+0.94793+2.0614A-0.08727(EGP-1.9158)-0.59697M .
\end{aligned}
\]

The two memories start at their standardized driver values. Glucose and insulin use their observed initial values. Removing the quadratic feature and refitting the same support (t2-easy-05) gave 0.013208 versus 0.012107 with it. This controlled comparison estimates an 8.3% gain. The remaining difference from the historical control combines other changes. The positive direct action term in the glucose equation and negative direct meal term in disposal merit scientific review.

**CSTR-hard.** Write \(c=C_f-1\), \(f=T_f-350\), \(j=T_{jf}-330\), \(y=T-365.444\). The two shared initial values are 0.281 and 0.454. The selected forecast is

\[
\begin{aligned}
\dot z_1&=581.41c-5.8294z_1,\\
\dot z_2&=6.6005j-3.4018z_2,\\
\dot y&=-0.5577-1.6846y-20.893c+1.4048f-0.1847j+z_1+z_2-0.02284j^2 .
\end{aligned}
\]

The same two driver choices without the square (cstr-hard-02) scored 0.00191231. The squared jacket-feed deviation improved this to 0.000580509 with the same fitting budget. These are fitted response variables. Assigning them to physical reactor states requires further evidence.

**CSTR-easy.** The algorithm selected a shifted temperature coordinate with measured concentration. It initializes \(Z(0)=T(0)+80.046 C(0)\) and predicts

\[
\dot Z=80.196(C_f-C)+1.0024(T_f-T)+2.5062(T_j-T),\qquad T=Z-80.046C.
\]

**Coupled basins.** The inferred transfer and outlet are approximately \(72.37[h_{up}-c_{up}]_+^{1.4955}\) and \(54.45[h_{down}-c_{down}]_+^{1.4975}\), with positive excess above each supplied crest. The executable formula guards logarithms at \(10^{-12}\). The simpler fixed-power alternative at 1.5 (basin-02) essentially reproduces the previous result with two fewer parameters.

## Reproduction

Run from the project root with the public development release. For a fresh run choose an empty directory. The scoring and report commands need no earlier experiment outputs. The last two commands optionally add the historical overlays using the local archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=src:.
RUN=output/automatic-construction-20261212
.venv/bin/python -m scripts.run_automatic_construction --root "$RUN" --workers 6
.venv/bin/python -m scripts.export_automatic_construction --root "$RUN"
.venv/bin/python -m scripts.score_automatic_construction --root "$RUN"
.venv/bin/python -m scripts.report_automatic_construction --root "$RUN"
.venv/bin/python -m scripts.audit_automatic_construction --root "$RUN"
.venv/bin/python -m scripts.report_automatic_construction --root "$RUN" --overlays "$RUN/overlays.json"
```

The [portable training choices](../output/automatic-construction-20261212/training_choices.json) contain each graph, fitted formula, separate initial parameter guess, normalization and unused external inputs. Use `fitted_formula.parameters` for replay. A missing training choice produces an explicit abstention. The export command replays training forecasts without reading validation.

The training plan commits to source, settings, reviewed profiles, public prompt, runtime versions and training data. Resume verifies the plan and reuses per-fit receipts. Repeating construction with different worker counts reproduced all 48 fits and all four training choices. We tightened a check to distinguish jacket-feed temperature from the separate feed-temperature role and recorded previously unused inputs after the initial comparison. A full rerun reproduced every coefficient vector, forecast, eligibility decision and score. No post-validation tuning of equations or selection was performed.

## Omitted training events

The [Orion handoff](../work/agent-comms/2026-12-12-automatic-construction-for-orion.md) documents a separate training-only export. Regenerating candidates inside 15 fitting subsets yielded 168 systems, before fitting. The basin subset omitting the only two events with provable zero-transfer intervals produced an explicit abstention. These subsets do not alter the four reported forecasts.

## Decision

This meets the four-task **forecast coverage** milestone. The narrower scientific criterion stays open. In particular, use the paired training contrast to test whether an intervention-aware constructor can retain the infusion effect without losing the meal response. Preserve the historical controls and the current automatic models as benchmarks. Keep blind evaluation closed until the scientific acceptance and abstention rules are fixed.
