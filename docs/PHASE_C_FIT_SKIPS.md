# When can the pipeline skip a fit?

18 December 2026 · [Training report with paired fits](../output/affine-search-20261218/REPORT.html) · [Nonlinear extensions](PHASE_C_NONLINEAR_BOUNDS.md) · [Earlier search analysis](PHASE_C_SEARCH_CERTIFICATE.md)

**A skip protects a particular result.** A fit can be unnecessary for winning the lowest error and essential for comparing competing hypotheses. Keep the fitting and specification decisions separate. Nothing in these runs changes the release rule or uses validation or test data.

## What was measured

| Question | Fits available | Fits omitted | Verification |
|---|---:|---:|---|
| Best eligible coefficients and lag for each set of terms, fixed upstream trajectories | 5,600 | 4,348 | Two fresh executions, screened and exhaustive |
| Lowest fitting NMSE over a fixed list of joint refits | 204 | 56 | Retrospective replay of all starts and recoveries |
| Lowest fitting NMSE within each initial pattern of mechanism requirements | 204 | 0 | Same replay, new comparison groups |
| Posterior error below one percentage point under every tested setting | 204 | 30 | Same replay, 12 settings per split |

Counts in the last three rows overlap. The first row uses a separate experiment. The full-model claims apply to the deterministic recovery protocol and its stated objective. A numerical failure does not prove impossibility.

### The earlier 5.13% result

It belongs to a particular controlled comparison. Two pulses of heights 1 and 3 excite either an immediate response $y=u$ or a hidden response $\dot x=60(u-x),\ y=x,\ x(0)=0$. Each pulse starts at 1 and ends at 4. The original grid has 65 equally spaced samples from 0 to 8. Observation noise has standard deviation 0.35 and exponential correlation length 0.5. After dropping the switch samples the two mean forecasts differ by $d=0.01248547$ in whitened units.

For two specified Gaussian means with the same known covariance, project onto their whitened difference. Under the two hypotheses the projection has distributions $N(0,1)$ and $N(d,1)$, respectively. At false alarm rate $\alpha$ the [most powerful test](PHASE_C_SEARCH_CERTIFICATE.md#two-percentages-from-the-earlier-study) has power $\Phi(\Phi^{-1}(\alpha)+d)$. Here $\alpha=0.05$ gives 0.051301. Restoring the switch samples gives $d=25.812$ and essentially unit power. Every new pair, sampling design and error law needs its own calculation.

## 1. Coefficients with fixed upstream trajectories

For each permitted lag and set of terms, let the predicted output be $c+Xw$, with known offset $c$, nonnegative columns $X$ and nonnegative gains $w$. The upstream simulation is independent of $w$. Let $b$ be the observed output minus the offset and $n$ the number of scored rows. Use the same post-initial rows and normalization as the fitter. Any vector $v$ with $X^\top v\le0$ gives

$$
\min_{w\ge0}\|b-Xw\|^2\ \ge\ 2v^\top b-\|v\|^2.
$$

Indeed $\|b-Xw-v\|^2\ge0$ and $v^\top Xw\le0$. The residual of a cheap nonnegative least-squares solve supplies a trial direction. For each nonzero column compute $X_j^\top v/\sum_i X_{ij}$ and subtract the largest positive ratio plus numerical slack from every component of $v$. Check feasibility again. Failure to establish a useful bound returns zero. This avoids trusting a local minimum as a lower bound. Nonnegative columns are needed for this particular correction.

The screened run keeps the original lag order. For each candidate it tries three sufficient tests in sequence.

1. At the initial time, if both the offset and every column are ordered backwards for a required pair, no nonnegative gain can produce the required positive difference. Allow for the fitter's tolerance using upper bounds on gain magnitudes from the post-initial error limits. Without those bounds, omit this test.
2. Divide the lower bound by the number of scored samples and the squared target scale. If it strictly exceeds the loss of an already feasible fit for the **same set of terms**, skip this lag. Ties continue.
3. Write $e_j$ for an event's normalized mean squared error and $c_j$ for its allowed maximum including solver slack. Every feasible fit has $\operatorname{mean}_j(e_j/c_j)\le1$. Reweight the rows by $1/\sqrt{c_j}$ and bound that objective. A lower bound above one proves infeasibility. This experiment has equal event lengths.

Otherwise run the complete constrained solver. These tests relax other restrictions, including intervention protections. Any candidate kept by the screen still faces all original restrictions. Changes to the upstream simulation, available initial values, ordering fraction, signs or scoring weights require recomputing the bounds with the corresponding contract.

**Actual comparison.** Two T2 starts per parent, two parents, 56 sets of terms and 25 lag values gave 5,600 constrained solves. The archived solver requires half of each distinct initial difference and respects per-event limits. The screened execution omitted 600 by initial order, 923 by dominance and 2,825 by event limits. Of the 923 dominated lags, 82 were eligible but strictly worse. No lag excluded for infeasibility was eligible under the full solver. All 94 winning combinations of terms and start matched exactly in lag, coefficients and event errors. Both parent choices matched. The remaining 1,252 solves included 847 unresolved trials, 233 inactive terms and 172 eligible fits. Parent D35 still has upstream concerns.

One four-worker run took 22.56 seconds screened and 39.30 seconds exhaustive, including startup and verification. Other work was running. Screening also does cheap least-squares work and still simulates each lag. Treat these timings as illustrative. The implementation records differences from the historical source files and checks the seals, designs and winners against that archive as well as the paired executions.

## 2. Bounds when hidden trajectories and coefficients can change

A bound at one particular hidden trajectory can be too large for a joint refit. Three relaxations apply to broader equation families. They use the declared sources of every upstream equation, including edges whose current fitted coefficient is zero.

* **Equal histories.** For equally sampled events, group identical allowed initial measurements and upstream input histories through time $t$. Under shared coefficients, deterministic unique evolution and the same interpolation, all forecasts within a group coincide. Give the group its best possible value at each time independently. The sum of squared deviations from its observed mean is unavoidable, even for nonlinear equations.
* **Affine dynamics.** For fixed shared parameters, suppose all upstream equations and initialization maps are affine in the state and external signals. Parameters may enter nonlinearly. The vector of predictions across events is in the span of the vector of ones, the allowed initial observations and the supplied signals up to $t$. This follows inductively through linear interpolation, each Runge–Kutta stage and the algebraic updates. Give the model new free coefficients on this entire span at every time. The squared orthogonal residual is still unavoidable. The implementation constructs the span exactly over the binary input values, avoiding numerical rank truncation. It groups distinct time grids separately.
* **An affine algebraic equation with moving predictors.** Stack the constant, supplied columns, measured predictors and measured output as columns of $A$. Use the same linear row transformation throughout, and standardize every measured column by its loss scale. Replacing the measured columns by forecasts must make the columns dependent. Hence the joint squared error is at least $\sigma_{\min}(A)^2$ when $A$ is tall. For an approximate left inverse $W$, $1\le\|I-WA\|_F+\|W\|_F\|Av\|$ for every unit $v$. This gives a conservative computable lower bound. Wide matrices, uncertain rank and unmeasured predictors give no useful bound by this test.

Use the maximum of bounds on overlapping errors. Sum only across disjoint error contributions. For Gaussian errors, whiten before scoring. The first two spaces expand over time, so the preceding forecast lies in the current space too. Project both observations in a whitened innovation onto the current space. This avoids treating correlated samples as independent. The implementation rejects unsupported trajectory-specific or nested hidden initializations in the history proof.

**Fitting replay.** On the 13 available training splits the best starting NMSE supplies an upper bound on the minimum available loss. For a given objective we retain the start of each candidate, then skip a recovery only when its padded lower bound strictly exceeds the incumbent. Test each decision against the complete archived outcomes, including tied minima. This protects the best numerical fit regardless of its mechanism eligibility. Restricting the comparison to each initial vector of satisfied requirements protects more hypotheses.

| Task | Refits | Equal histories alone | All bounds, overall best | Best per initial pattern | Posterior, all settings |
|---|---:|---:|---:|---:|---:|
| Basin | 16 | 0 | 0 | 0 | 0 |
| CSTR-easy | 32 | 0 | 14 | 0 | 0 |
| CSTR-hard | 48 | 42 | 42 | 0 | 30 |
| T2-easy | 108 | 0 | 0 | 0 | 0 |
| T2-hard | 0 | — | — | — | — |

Seven earlier abstentions remain outside this comparison. The 56 global omissions represent 1,104 of 3,929 recorded optimization calls. On CSTR-easy fold 0 a model with temperature $T=z+bC$ and affine upstream equations had no equal-history penalty. Its affine lower bound was $2.624\times10^{-6}$, already above the best start at $5.107\times10^{-8}$. On T2-easy the largest joint bound was 0.00256, below the best start at 0.01224. A weak bound leaves the question open.

## 3. Bounding posterior error for an unfinished search

Fix the finite roster, its weights and the fitting algorithm using fitting events only. Each variant has a start and a deterministic recovery slot with half its prior weight each. If a recovery returns no admissible improvement its slot repeats the start. Use either equal weight per variant or equal weight per initial claim pattern and divide among its variants. The two predictions can have different claim labels. Other training events measure likelihood. No assessment outcome changes the precommitted fits or their budgets.

Let $Q_i$ denote the squared whitened error of prediction $i$ on those assessment events. Drop the Gaussian normalization factor shared within each comparison, giving $L_i=\exp(-Q_i/2)$. Recompute the lower bound $\ell_i\le Q_i$ on these events with their error law. Transferring a fitting NMSE bound onto different events or noise scales would be invalid. For an individual claim or a conjunction $H$, compute

$$
Z=\sum_{i\in E}\pi_i L_i,\qquad
P_{\rm evaluated}(H)=\frac{\sum_{i\in E}\pi_i L_i\,1_H(i)}{Z},
\qquad R=\sum_{i\notin E}\pi_i e^{-\ell_i/2}.
$$

The prior weights in both sums refer to the original roster. Start with all initial predictions, then request recoveries in decreasing order of their maximum contribution to $R$. When $\delta=R/(Z+R)$ falls below the selected tolerance, stop. Compute the sums in log space. For any claim, even if the omitted outcomes change every one of their mechanism labels,

$$
(1-\delta)P_{\rm evaluated}(H)\le P_{\rm full}(H)\le
(1-\delta)P_{\rm evaluated}(H)+\delta.
$$

This follows by allowing the actual missing weight to range from zero to $R$ and assigning all of it to either side of the claim. The covered posterior is a mixture of the evaluated distribution and the omitted distribution, whose mixing proportion is at most $\delta$. The bound therefore holds simultaneously for every event in that probability space. For disjoint continuous regions the analogous term is the region's prior mass times a uniform likelihood ceiling. Computing such ceilings and the evaluated integrals for arbitrary ODEs remains open. Models outside the roster carry no weight in this experiment.

**Examples.** On CSTR-hard the joint claim is that all three tested inputs occur in the model. Use equal weight by claim pattern, standard deviation 0.5 times each target's fitting scale and correlation length 0.05 times event duration. The online calculation receives only initial labels and the outcomes it requests. The final column comes from exhaustive evaluation for verification.

| Split | Refits requested | $Z$ | $R$ | $P_{\rm evaluated}$ | Guaranteed interval under the assumptions | $P_{\rm full}$ |
|---|---:|---:|---:|---:|---|---:|
| Fold 1 | 5 of 16 | 0.02745553 | 0.00021798 | 0.999999999917 | [0.9921231292, 0.99999999992] | 0.999999999845 |
| Fold 3 | 2 of 8 | 0.01120799 | $4.167\times10^{-9}$ | 0.506496045147 | [0.5064958568, 0.5064962287] | 0.506496045147 |

Fold 3 estimates a probability near one half very precisely. More computation on that list would have little effect on the ambiguity.

Across three scales, two correlation lengths and two weightings, the original likelihood ceiling of one allowed zero skips. The tighter screens permitted 30 to 35 omissions per setting across the splits. Their intersection was 30, equivalent to 600 optimizer calls, all on CSTR-hard. The largest bound in any individual scan was 0.00954 and the largest observed absolute shift across the joint and marginal probabilities was below $7.3\times10^{-11}$. The one percentage point tolerance is an illustrative computational budget. Earlier residual checks questioned every assumed Gaussian law. The experiment measures the accuracy of approximating a finite sum, leaving the biological or physical probabilities uncalibrated.

**Operational scope.** These proofs use exact arithmetic. Floating calculations include padding and tied candidates continue. There is no machine-verified interval enclosure of the solver. Use the conditional tests only under their upstream and constraint contract. Keep the protected search and separate assessments in the integrated pipeline. In particular, a worse global fitting score alone cannot eliminate a mechanism from a scientific comparison.

## Reproduction

Use the repository scientific environment with the original sealed training archives. The first two commands use the same archived parents and independent output directories. The third command replays the protected comparison. Repeating a command checks its plan and resumes sealed checkpoints. Choose a fresh output directory if the implementation changes.

~~~sh
d=output/affine-search-20261218
python -m scripts.readout_skip_trial --workers 4 --root "$d/screened"
python -m scripts.readout_skip_trial --workers 4 --root "$d/exhaustive" --exhaustive
python -m scripts.fit_skip_replay --root "$d/final" \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified
python -m scripts.report_fit_skips --root "$d"
~~~
