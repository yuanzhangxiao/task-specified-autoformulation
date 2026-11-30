# When can we skip a fit and preserve forecast accuracy?

On a fresh audit of the two-family ODE experiment, the rule selected at a maximum mean NMSE increase of 0.001 requested **9,677 fits**, compared with **11,779** for fitting every survivor. Both workflows returned a model on exactly 7,760 of the 8,192 tasks. Mean uncapped forecast NMSE on those tasks was **0.0008023** for adaptive stopping and **0.0007525** for exhaustive fitting. At the tighter 0.00025 allowance, the calibration procedure retained exhaustive fitting. [Review report](../output/accuracy-constrained-stopping-20261129/REPORT.html)

## The decision problem

Let the reference fit every family that passes its mathematical checks and select by NMSE on four model-selection events. For an independent identification task, let $R$ indicate that the reference can return a model. A registered policy must have the same return condition for every possible task. For each policy $j$, let $L_j$ be the uncapped NMSE on four other forecast events when a model is returned, and $F_j$ its total fit requests, including on tasks ending in abstention. We seek

$$
\max_j\; \mathbb E[F_0-F_j]
\qquad\text{subject to}\qquad
\mathbb E[L_j-L_0\mid R=1] \le \epsilon .
$$

Index 0 denotes the reference. The resource objective counts fits rather than elapsed time. Each policy conducts both exact checks, each candidate receives the same fitting allowance, and compute has no exchange rate against accuracy. A margin of 0.001 permits a mean NMSE increase of 0.001 in absolute units. Individual events and tasks may have larger increases.

The implementable rule compares a simultaneous upper confidence bound on excess forecast loss to the margin. Among the policies that meet it and have strictly positive lower-bounded savings, select the one with the highest lower bound on fits saved. Fall back to the reference when none qualifies. This optimizes a conservative bound over a finite registered menu. The global optimum among possible ODE search policies remains unknown.

## What makes the constructor buy a second fit?

In this experiment the candidates are $\dot x=-kx$ and $\dot x=-kx^{3/2}$. The mathematical check intersects the intervals of $k$ allowed by every observation in three fitting events. A surviving interval always yields a finite fit in this simulator. When both candidates survive, the constructor fits the three-halves power first. It then has the following information.

1. The spread of initial states in the fitting events and the associated observation design.
2. Whether the other equation survives the same training check.
3. The first fit's score on separate model-selection events.

On 2,048 independent development tasks, fit both candidates and record the **signed reduction in subsequent forecast error** from buying the second fit and applying the usual selection rule. This reduction can be negative when the selection events rank the candidates incorrectly. Estimate its conditional mean by observation design and by the first fit's selection-score interval. With one fit left, the two Bellman actions are to stop with the current model or buy that fit. The registered learned rules stop if the estimated gain is at or below their cutoff and the development stratum contains at least 16 tasks. A sparse or unseen stratum buys the second fit. Gain cutoffs generate policies. Independent calibration enforces the requested accuracy margin.

An example explains the winning rule. On the narrow design with **both** powers feasible, the first fit's selection NMSE in $(0.003,0.01]$ gave an estimated gain of **0.000784** from buying the other fit (80 development tasks). For scores in $(0.01,0.03]$, the estimated gain was **0.0290** (254 tasks). The selected rule stopped in the first group and bought the linear fit in the second. Its behavior on well-populated narrower bins was to stop. The three cutoffs 0.001, 0.003 and 0.01 induced identical choices on calibration and audit. The tie-break selected the 0.001 rule. [Frozen decision table](../output/accuracy-constrained-stopping-20261129/policies.json)

Two fixed rules give additional controls. One stops when the first fit's selection NMSE is at most 0.001. The other returns the first surviving fit in every case. In all workflows a sole survivor is fitted and two rejected candidates cause abstention. A real fitter can also fail after its family survives a check. Such a workflow must attempt another eligible candidate when necessary to preserve the reference's return coverage.

## A finite-sample guarantee on raw NMSE

The design, seven challengers, margins, seeds, sample sizes and primary comparison were registered before generating the new calibration and audit tasks. Each task has its own sampled true equation and rate, three fitting events, four selection events, and four forecast events. The generating power is 5/4 in 10% of tasks, which allows both candidate powers to be wrong. The development, calibration, and audit streams are disjoint, including from the previous decision study. [Study configuration](../configs/accuracy_constrained_stopping_v1.json)

**Bound the score without clipping it.** A uniform bound on raw NMSE needs a lower bound on the forecast variance as well as a bound on the squared residual. Here the generator provides bounded parameter ranges, bounded measurement noise and eight distinct post-initial observation times per forecast event. Inverting one fitting observation bounds each feasible candidate coefficient. Interval arithmetic over the rate, training initial and forecast initial encloses the error of each candidate flow at every forecast time. For each event, $\mathrm{Var}(Y)=\sum_{i<j}(Y_i-Y_j)^2/8^2$ supplies a lower bound from those enclosures. The pooled variance includes within-event variation and variation between events. The largest per-event upper enclosure was 25.083 (rounded up), below the preregistered bound of 32, allowing the four-event pooled score to use the same bound. Forecast scores are retained at their actual values. This proof is specific to the simulator, its exact initial observations, the stated noise envelope, and the documented numerical error allowance. The simulator's hidden power and coefficient never enter policy inputs. [Proof implementation](../scripts/bound_synthetic_forecast_nmse.py) · [Proof receipt](../output/accuracy-constrained-stopping-20261129/nmse-support.json)

**Use paired tasks.** For each challenger, the forecast differences lie in $[-32,32]$ and the fit-count differences lie in $[-2,2]$. Conditional on how many reference returns occur, the returned tasks form an independent sample from the common conditional population. Fit savings use all tasks. The gate takes the tightest of one-sided Hoeffding, empirical Bernstein and product-test bounds, dividing the total error probability across seven challengers, two endpoints per challenger (forecast error and fit count), and the concentration methods. For the product test, normalize the signed difference $D$ to $[-1,1]$. At a proposed true mean $m<1$, each factor $0.1+0.9(1-D)/(1-m)$ has expectation one. Independence and Markov's inequality give an upper confidence bound by inverting the increasing product. The same simultaneous bounds serve every registered accuracy margin. The 95% statement concerns the probability of making an erroneous population claim under repeated independent calibration. It places no limit on the error of a particular returned trajectory. [Bounded-mean inference by betting](https://doi.org/10.1093/jrsssb/qkad009) · [Empirical Bernstein bounds](https://arxiv.org/abs/0907.3740)

## Results at different tolerances

Each row uses its policy chosen on 524,288 **calibration** tasks, including 498,155 common returns. Results in the last three columns come from 8,192 separate **audit** tasks.

| Maximum additional mean NMSE | Policy selected | 95% upper bound on additional mean NMSE | Fits requested on audit | Fits saved on audit | Mean audit NMSE among common returns |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 or 0.00025 | Fit all survivors | 0 by identity | 11,779 | 0 | 0.000753 |
| **0.001**, 0.0025 or 0.005 | Stop when estimated gain ≤0.001 | 0.000518 (rounded up) | 9,677 | 2,102 (17.8%) | 0.000802 |
| 0.01 | First surviving fit | 0.008971 (rounded up) | 7,760 | 4,019 (34.1%) | 0.009367 |

For the primary margin the simultaneous lower bound on expected savings was **0.26199 fits per incoming task** (rounded down). All 2,102 fits saved in the audit came from the narrow design, where the reference requested 8,038 fits on 4,019 tasks. The wider design's exact checks had already left at most one candidate on every audit task. The statistical stopping rule had no fit to save there. [Calibration receipts](../output/accuracy-constrained-stopping-20261129/calibration.json) · [Held-out audit](../output/accuracy-constrained-stopping-20261129/summary.json)

The simpler first-score rule saved **1,685 fits (14.3%)** with zero observed increase in audit mean NMSE. Its upper bound on expected increase was 0.000481 (rounded up). Thus even zero observed deterioration was insufficient to certify the 0.00025 allowance with this support bound and simultaneous error allocation. At the primary allowance, the learned rule saved another 417 fits and its observed mean error rose by 0.000050. Buying only the first fit on every task almost doubled the savings but exceeded the primary accuracy allowance.

The 2,997 development fits, 760,406 calibration fits and 11,779 audit fits were inexpensive closed-form grid fits. We computed the full paired outcomes offline to assess all policies. Savings count the fits a deployed policy would request, rather than reductions in the cost of conducting this experiment. This design does not require running hundreds of thousands of T2 optimizations. The previous T2 and basin studies do not supply independent calibration tasks on this scale or a comparable bound on raw NMSE.

## T2 disposal and coupled-basin results

**Exact checks before optimization.** The executable fit queue can apply the registered repeated-argument check for T2 disposal and the dry-interval coefficient check for basin before dispatch. Every unresolved case proceeds to fitting. With the explicit 1 mm basin witness requirement, it dispatched seven of twelve basin fits and all eight distinct T2 fits. An exhaustive control that also fitted the excluded cases recovered the identical 15 qualifying endpoints. For the original forecast-only objective, all 20 fits remained eligible and completed. The best eligible scores on training-selection events agreed between these objectives in this cohort. These results verify the two real prefit checks under their declared premises. [Runbook and verified fit receipts](PHASE_C_SCREENED_FAMILY_FITS.md)

**Stopping after a first numerical fit.** The synthetic decision table uses recession-specific observations and powers. We tested its portable fixed-score comparator on the actual pairs of equations. Fit the extended candidate first, stop on a qualified selection NMSE at most 0.001, and otherwise fit the remaining eligible family. The reference fits every surviving candidate and selects by the exact score. Both procedures try another family after an unsuccessful first fit. This is a retrospective replay with overlapping folds. The synthetic 95% guarantee applies only to its simulated population.

| Real cohort and objective | Exhaustive → stopping fit requests | Identical model choices | Forecast assessment |
| --- | ---: | --- | --- |
| Basin, forecast-only | 12 → 7 | 6 of 6 | Mean archived validation NMSE 0.00002816 on five scored folds. The chosen linear endpoint on fold 3 had no archived validation forecast. |
| Basin, 1 mm training witness required | 7 → 7 | 6 of 6 | Same endpoints as forecast-only on this cohort. The five fit savings from the two methods overlap completely. |
| T2 disposal, forecast-only | 16 → 16 across eight selection episodes | All eight decisions identical, six model returns | Eight distinct fits reused across rotations. Four of the six returns qualified on four disjoint internal forecast events. Mean NMSE on those four assessed returns was 0.67910 for both policies. |

In basin fold 3 both selection scores exceeded one. The earlier priced-computation policy could abstain on a poor score. This comparison returns the lower-scoring qualified fit to preserve the reference's coverage. Its missing absolute validation score limits the cohort average. On T2, the numerical rule bought the second fit in every episode. The two unassessed T2 returns failed the internal forecast qualification. No official test data or new official validation forecasts were needed. [Real decisions and paired assessments](../output/accuracy-constrained-stopping-20261129/transfer/summary.json)

## Reproduction

Run from the checkout with the project environment. The synthetic comparison runs locally on CPU. It checkpoints sampling batches, choices and calibration before evaluating the audit.

~~~bash
.venv/bin/python -m scripts.run_accuracy_constrained_stopping
.venv/bin/python -m scripts.report_accuracy_constrained_stopping
~~~

For the optional real replay, run `python -m scripts.replay_forecast_stopping_transfer` using the frozen November 26 archive and then regenerate the report. The prefit dispatch commands are in the [T2 and basin runbook](PHASE_C_SCREENED_FAMILY_FITS.md).

[Previous priced-computation comparison](PHASE_C_CERTIFIED_COMPUTATION_POLICY.md)
