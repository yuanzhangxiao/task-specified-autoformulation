# When an input acts through a measured quantity

December 12, 2026 · [Full development report](../output/input-routes-20261212-final/REPORT.html) · [Training models](../output/input-routes-20261212-final/training_models.json) · [Paper example and benchmark plan](PHASE_C_INPUT_DISCOVERY_EXAMPLE.md)

**A supplied intermediate can explain the observed response while leaving the input absent from the equations.** A model of that intermediate can restore the path. In this experiment the automatically selected model of jacket temperature gave a reactor validation RMSE of 0.000942 K. It only needs the initial jacket temperature. It still uses the measured reactant concentration throughout.

## What went into the search

Each release contributed the public prompt and labeled training trajectories. The algorithm constructed equations, dependencies, initializations and coefficient starts afresh. The 24-parent budget is a ceiling on the number of full fits after screening. Different supports and parameterizations can represent similar mechanisms. No initial model, old winning equation, held-out event, reviewed profile, target for revision, input pair or pretrained proposer was supplied. All 96 starting formulas in the four original tasks reproduced the earlier search when generated again.

The same bounded [operation library](PHASE_C_COMMON_CONSTRUCTION.md) and [controlled parser](../src/autoformalism/research/common_prompt.py) ran across the entire public development directory. The parser already knew some physical role patterns from earlier development. We added two language capabilities. It treats “causal mechanism” and “causal pathway” as synonyms when both endpoints can be bound. It can bind input-driven memory to a unique input and output under a shared preparation, even when no units or signs are specified. It requires a separate state with an active contribution through that state. Unknown units cannot justify differences. The new rule allows either sign when none is supplied. The older positive response assumption for the named pathway experiments remains a modeling assumption.

This is a development exercise on familiar public prompts. Construction has no new rules for particular benchmark names, physical variables or trajectory IDs. The human-written interpreter and equation library still limit generalization. No LLM was used.

## Decision procedure

1. Screen the joint equations for required paths, initialization, domains and trajectory incompatibilities. Allow up to 24 full training fits, with two starts sharing at most 1,000 residual evaluations per fit. Check integration at two resolutions. The mean training NMSE must be at most 0.1. Require a resolvable simulated effect of every required input on some target. An input supported on just one event must also reproduce a matched response when a comparison is available. With no comparison the candidate cannot pass that check.
2. For an otherwise qualified parent with one unused required input, enumerate pairs with identical time grids, covariates, initial observations and all other external schedules. Record every auxiliary that changes. Select the measured target with largest unexplained paired RMS difference divided by its training standard deviation. For every matched pair require relative RMSE at most 50% and error at the instant of the largest measured difference at most 20% of its magnitude. A negligible response cannot establish adequacy.
3. **If the response is missing**, keep the parent coefficients fixed. Fit a direct term, a filtered term and both terms together to that response. Preserve the earlier checks of target errors, input activity and equality with the parent under neutral forcing. This is the [T2 experiment](PHASE_C_INPUT_DISCOVERY_EXAMPLE.md).
4. **If the response is already adequate**, consider each ongoing auxiliary on an effective path to that target that changes across every matched pair. Let the omitted input be \(u\), the auxiliary be \(x\), and a candidate predicted target be \(y\). Try each target and the case without feedback. The new state \(z\) starts at the measured \(x(0)\). Try the following two representations, dropping the last term for the no-feedback case. Differences require known matching units.

\[
\dot z = b_0 + b_1 z + b_2 u + b_3 y, \qquad
\dot z = a(u-z) + b(y-z).
\]

5. Estimate coefficients by least squares on interval changes of the measured auxiliary, integrating the terms by the trapezoidal rule. Repeat while omitting one complete training event at a time. Require full column rank in every training fold and lower mean omitted-event increment MSE than an affine regression without the input. The latter keeps an intercept, self feedback, and the same optional target. This is a **local increment diagnostic** using measured values, including the endpoints of the interval. It is neither a forecast nor a causal identification test.
6. Fit the new equation on all training events. Replace every ongoing use of the auxiliary with the generated state. Retain original parent coefficients and permitted initial observations. Simulate the complete model, including the target in any feedback term. Check both the generated state and the original target against the paired differences and whole trajectories. Vary the omitted input alone in simulation and require a resolved change on the responding target. This is an alternative observation model. It need not reproduce the parent exactly at neutral input. For each event the new target NMSE must be at most the larger of 1.1 times its previous value and \(0.01^2\). The absolute floor avoids rejecting changes that stay within 1% of training standard deviation in normalized RMS. This tolerance is a design choice. Retain the number and magnitude of regressions.
7. Choose the fewest added coefficients among passing revisions per parent. Break ties by response error for nested edits and by target NMSE for generated intermediates. Rank survivors by target training NMSE, then parameter count and identifier. Seal both budgets, the control without the new option, and the supplied-intermediate parents before scoring. Perform a separate check using the previously reviewed profiles and then validation replay. Do not change the recommendation after evaluation.

The policy is deliberately bounded. It can miss a path through several auxiliaries, a driver whose effect only appears in some pairs, a nonlinear intermediate, or a required input with no matched pair. Rejecting weak evidence does not prove those mechanisms absent.

## Reactor result

In the training data 10 pairs from five events isolated changes to one external schedule. Both concentration and jacket temperature differed between the paired trajectories. The supplied-trace parent already reproduced the target differences. Both concentration alternatives failed. Neither jacket model without predicted reactor temperature passed. Both jacket equations with feedback passed. The two-coefficient version won. Rounded for readability, the selected model is

\[
\begin{aligned}
\dot Z &= 80.1957(C_f-C) + 1.00237(T_f-T)+2.50618(\widehat T_j-T),\\
T &= Z-80.0460 C, \quad Z(0)=T(0)+80.0460 C(0),\\
\dot{\widehat T}_j &= 1.49986(T_{jf}-\widehat T_j)+1.49987(T-\widehat T_j),\quad
\widehat T_j(0)=T_j(0).
\end{aligned}
\]

The new state is an estimate of a measured quantity. Substituting the second line leaves two explicit first-order ODEs. The two fitted gains happen to be close. Equality was never imposed.

| Training-selected alternative or diagnostic control | Validation NMSE of T | RMSE of T, K | RMSE on jacket intervention alone, K |
|---|---:|---:|---:|
| Parent supplied with jacket trajectory, missing required input | 2.01264e−8 | 0.000879 | 0.000245 |
| Earlier strict selection including an extra direct term | 3.81732e−6 | 0.012111 | 0.002967 |
| New solution predicting jacket temperature | 2.30726e−8 | 0.000942 | 0.000455 |

The improvement over the earlier strict choice is about 165-fold in NMSE. The conditional parent is still slightly more accurate. Its missing external input makes it a diagnostic control under strict input use. These are alternative search outcomes with different equations and information use. The earlier strict choice was another parent, so the difference is not an isolated estimate of a single coefficient's effect.

The measured jacket history after time zero was erased in an additional replay. Target predictions were identical. Jacket-temperature validation RMSE was 0.000704 K. The largest predicted reactor change when holding jacket feed at its starting level and keeping the remaining forcings fixed was 6.67 K on training. The earlier strict model changed by 0.00856 K. These are model sensitivities. Freezing all auxiliary traces also removes concentration variation and raises the new validation NMSE to 0.0551.

## Transfer across the development suite

| Prompt variant | Qualified / fitted | Training NMSE | Validation NMSE |
|---|---:|---:|---:|
| T1 easy | 6 / 24 | 0.002287 | 0.001189 |
| T1 hard | 4 / 24 | 0.002317 | 0.001112 |
| T1 perturbed easy | 6 / 24 | 0.004877 | 0.004768 |
| T1 perturbed hard | 8 / 24 | 0.004525 | 0.003010 |
| T2 easy | 4 / 24 | 0.013842 | 0.012107 |
| T2 perturbed easy | 4 / 24 | 0.025187 | 0.019513 |
| CSTR easy | 23 / 24 | 6.37e−8 | 2.31e−8 |
| CSTR hard | 20 / 24 | 0.006498 | 0.000581 |
| Coupled basins, noise 0 | 24 / 24 | 8.09e−6 | 2.68e−5 |
| Coupled basins, noise 1 | 24 / 24 | 9.74e−5 | 1.17e−4 |
| Alien device easy | 2 / 8 | 0.07203 | 0.07018 |

Across 28 releases, 11 reached fitting and 17 stopped at interpretation. Of 1,313 generated proposals on the 11 supported releases, the search advanced 248 to fitting. It retained 116 intact models, eight direct-plus-filtered repairs and one generated intermediate. All 125 passed a separate review of the applicable path checks and a validation replay. Passing those checks does not establish scientific correctness. The new intermediate procedure was triggered on **one real parent**. Its benefit on other systems is untested. The same rule passed renamed-channel and synthetic checks.

The 17 abstentions include 12 anonymous tasks and the harder device with unsupported descriptions or mechanisms and missing units, two T2-hard tasks requiring a pathway to an unobserved endpoint, and two disconnected-storage controls outside the supported balance grammar. An interpretation failure leaves equation quality unevaluated. The prompts, data and validation partitions are shared across several variants. Counts describe coverage of this release directory.

The easy device winner used two linear memory states, the command and two supplied telemetry signals. Freezing both telemetry signals at their starting levels raises validation NMSE from 0.0702 to 2.083 without refitting. This artificial input change probes reliance on those signals. Oscillations in the observed trajectory do not by themselves imply that an explicit sine term is identifiable. The harder prompt requires nonlinear feedback and was not evaluated numerically.

## Reproduction

Run from the repository root. The first command resumes a matching plan. A fresh output directory is required after source or input changes. The scorer checks all training receipts before exporting training starts and accessing validation. No test split is used.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_common_construction --suite --workers 7
.venv/bin/python -m scripts.score_input_routes
.venv/bin/python -m scripts.report_input_routes
```

[Search driver](../scripts/run_common_construction.py) · [Intermediate construction](../src/autoformalism/research/observed_intermediate.py) · [Independent review](../scripts/review_public_routes.py) · [Scoring](../scripts/score_input_routes.py) · [Earlier four-task protocol](PHASE_C_COMMON_CONSTRUCTION.md)
