# Which parts of the trajectory support a mechanism?

18 December 2026 · [Training report](../output/bayesian-resolution-20261218/replay/REPORT.html) · [Previous calibration](PHASE_C_DISCREPANCY_CALIBRATION.md)

**Result.** Averaging over windows explains the three earlier reversals without discarding a single observation. The corresponding requirements all have substantial support from event means and broad response shapes. The finest details reverse the odds under the assumed error model. A separate matched intervention rules out an exact equal-response explanation in one of these comparisons. Keep such conflicts visible and withhold automatic specification changes.

## What is being assessed?

A claim $H$ is a property of a candidate equation, such as use of an input. The probability is conditional on the particular fitted roster, its prior and the assumed discrepancy law. It is distinct from the probability that a scientist intended the claim, or that the complete scientific theory is true. The archive contains alternative equations and some deliberate omissions. Parameter estimates and initializations are frozen. No new fitting, prompt interpretation, validation or test evaluation occurs.

## An exact decomposition

Take a training event with post-initial observation vector $Y$ and frozen forecast $f_m$. The previous shared-scale model gives standardized residuals covariance $C_h$ under error law $h$. For any fixed full-row-rank linear summary $A$, use

$$
A Y \mid m,h \sim \mathcal N(A f_m, A C_h A^\top).
$$

The initial observation conditions the forecast. The original measurement variance is verified to be zero. We use the previous 120 discrepancy laws, normalized independently of benchmark identity. We retain their density determinants. One law per output is shared over events. We average over laws inside each candidate, then over candidates, preserving the prior on the two sides of each claim. We repeat under equal mass by mechanism pattern and equal mass by candidate slot.

1. Score one overall mean per output. Each event receives equal weight. Its time average weights the post-initial samples by the preceding step length. Across independent events the variance of the overall mean conditional on $h$ is the sum of individual mean variances divided by the squared event count.
2. Score one mean per event and output. Relative to step 1, this adds the independent dimensions of the differences between event means. Individual pairs are never counted as additional observations. These differences can reflect several changing inputs, initial conditions or auxiliary signals.
3. Divide each event duration into 2, 4, 8, 16 and 32 equal windows. Assign each sample and its preceding step to the window containing its right endpoint, dropping empty windows. Coarse averages are linear combinations of finer averages even with irregular sampling. These summaries retain broad timing information. Peak timing itself is scored separately for forecast evaluation.
4. Score all post-initial observations. Require agreement with the previous full-series probabilities and log odds in every assessed fold. This comparison reproduces both priors.

Let $S$ denote a summary and $(S,D)$ an invertible reexpression of the finer data, where $D$ completes the missing dimensions. Then

$$
\log O(H\mid S,D)-\log O(H\mid S)
=\log\frac{p(D\mid S,H)}{p(D\mid S,\neg H)}.
$$

This follows by cancelling the prior odds and the marginal density of $S$ in Bayes' rule. The Jacobian is identical on the two sides. This is why adjacent log odds can be subtracted. Multiplying the successive marginal likelihoods would count data repeatedly.

To locate the change from eight windows to all samples we upgrade one output or one event at a time, recomputing the mixture. We average the increments over all orders. A subset of $k$ predecessors among $n-1$ other groups receives weight $1/[n\binom{n-1}{k}]$. Each ordering telescopes to the total change. Output and event decompositions each sum to this change and must be read separately. We compute the $2^n$ subsets only for $n\le8$ groups. The main comparison has no such limit.

**Why averaging can help or hurt.** Under the true joint distribution, let $X$ be the indicator of $H$, $p_S=E[X\mid S]$ and $p_F=E[X\mid S,D]$. Then

$$
E[(X-p_S)^2]-E[(X-p_F)^2]=E[(p_F-p_S)^2]\ge0.
$$

The cross term vanishes because $E[X-p_F\mid S,D]=0$. Thus the correct posterior benefits in expectation from extra information under squared probability loss. For a misspecified posterior $q_T$, the risk adds $E[(q_T-p_T)^2]$ at each resolution $T$. The fine assessment loses when its extra approximation error exceeds the information gain. A reversal in one data set alone does not prove misspecification.

## What happened in the archive?

Eleven folds contained at least two reserved training events and frozen forecasts. Seven lacked models and two had a single reserved event. The 392 forecast slots in the assessed folds were reused across all resolutions. All 33 comparisons count claim occurrences across folds. They are dependent.

| Claim | Overall level | Event means | 8 windows | 16 | 32 | All observations |
|---|---:|---:|---:|---:|---:|---:|
| CSTR-hard fold 3, use of feed concentration | 3.58 | 7.40 | 54.75 | 90.94 | 91.57 | −281.80 |
| T2-easy fold 1, delayed insulin to disposal | 1.33 | 4.02 | 25.43 | 42.84 | −6.72 | −769.46 |
| T2-easy fold 1, use of meal input | 4.93 | 15.74 | 41.86 | 42.84 | −6.72 | −769.46 |

Entries are natural log odds under the pattern prior. Positive values favor the property. The two T2 claims concern the same four events. For the delayed pathway, the total change from eight windows to full observations was −794.9. The contributions from glucose, insulin and disposal were approximately 0, −99.5 and −695.4 respectively. This locates the disagreement in the likelihood. It does not establish the causal source of the error.

**Why a larger error can win.** Gaussian likelihood penalizes $r^\top C_h^{-1}r$, with additional normalization for each law. Slowly varying offsets can incur less penalty than rapid changes under a smooth discrepancy law. In the CSTR comparison, the highest-weight full-resolution candidate using feed concentration had normalized RMSE 0.122 versus 0.719 without it. Their RMS second differences of the residual were 0.00506 and 0.00423, respectively. Both favored the same Matérn 3/2 setting. The second difference is a descriptive diagnostic.

**A deterministic check on the same data.** Look for pairs matching exactly in initial targets, fixed covariates, grid and every other input schedule. Record changing auxiliary signals separately. If identical predictions $z$ must explain two observations $a,b$, then $\max(|a-z|,|b-z|)\ge |a-b|/2$ by the triangle inequality. This comparison uses the same data and contributes no extra likelihood.

* CSTR-hard training events 000 and 002 differ only in feed concentration. At time 9.3 the observed temperature difference was −10.979 K. All eight forecasts lacking the input gave zero difference and the eight using it gave −11.949 to −11.871 K. An identical forecast incurs at least 5.489 K error on one of these two readings. The largest earlier difference before the first differing input sample was about $4.3\times10^{-11}$ K. Generalizing beyond the roster requires the public common preparation, no other distinguishing input or initializer and a unique deterministic solution. The contrast establishes the need for a way to respond to the intervention. It does not identify the reaction equations.
* T2-easy training events 007 and 008 differed by 268.94 pmol/L in insulin at minute 115. Models using the meal signal predicted 230.85–231.30 and those omitting it predicted 186.63–187.54. Supplied EGP and tissue glucose also changed. This pair cannot prove that the meal input is necessary or identify the specific delayed pathway. Administered insulin again had no variation in this fold.

Across both priors, 22 comparisons consistently favored the property at 95% or higher for both eight windows and full data. Eight remained unresolved and three reversed. These are diagnostic thresholds. A result without a rival is unassessed. Even agreement cannot establish that the model list is adequate.

## Does using less detail improve prediction?

For every event in group B held apart from the original equation fitting, omit it completely, update the weights from the other B events in the same fold, then forecast the omitted event by the posterior mean of the frozen forecasts. A weighted mean need not itself describe a single ODE. We score at every original time using the same target scales locked at fitting. The table averages event RMSE, with each event given equal weight.

| Training panel | Events | 8 windows | Full series |
|---|---:|---:|---:|
| Basin | 4 | 0.15779 | 0.15722 |
| CSTR-easy | 16 | 0.14469 | 0.12982 |
| CSTR-hard | 16 | 0.28630 | 0.42204 |
| T2-easy | 4 | 0.07545 | 0.13886 |
| All | 40 | 0.19572 | 0.25035 |
| Excluding diagnostic-only folds | 28 | 0.16582 | 0.15848 |

Average absolute error in timing of the largest departure from the initial value was 10.02% of duration for eight windows and 9.88% for full series. Lower average RMSE did not improve all features. Twelve CSTR-hard events came from folds previously flagged as diagnostic only.

**Exploratory selection.** On the remaining B events, perform a second leave-one-event-out comparison of means, 4, 8, 16, 32 windows and full data. Choose the lowest mean forecast RMSE, breaking ties in the listed order. The outer event stays excluded. This required at least three B events, leaving 36 assessments. The selected resolution scored 0.21301 versus 0.19993 at eight windows and 0.26070 at full resolution. Excluding diagnostic folds left 24 events and scores of 0.16692, 0.16716 and 0.15869 respectively. Neither selection nor a universal window count is justified by this pilot.

## Controls with known mechanisms

Each of 20,000 draws generated one of 27 pulse-response ODEs, three fallible statements and two interventions. The draws and correlated discrepancy paths were paired across scenarios. There was no independent measurement noise. The first three recording processes were direct observation, a delay of one sample, and an exponential filter of the previous value with time constant 2.5% of event duration. The extended model averaged over these three possibilities with equal prior mass and a shared recording process across events. These options deliberately include the first three generating processes. The fourth scenario added a bias exactly mimicking an opposite direct-effect mechanism.

| Actual recording | Eight windows | Full series | Full with recording alternatives |
|---|---:|---:|---:|
| Direct | 0.02185 | **0.01366** | 0.01528 |
| One-step delay | 0.02543 | 0.29728 | **0.01414** |
| Smoothed | 0.05193 | 0.31765 | **0.01761** |
| Exact mimic | 0.34783 | 0.34699 | 0.34388 |

Entries are Brier scores, the mean squared error of assertion probabilities. Under delay the full model made 16,559 incorrect confident decisions, versus 90 with the extended likelihood. The corresponding error rates among confident decisions were 30.47% and 0.164%. Requiring both resolutions to agree at 95% reduced the error rate to 0.348% while retaining only 57.88% of decisions. In the exact mimic case, even this guard had 37.65% error. No such recording delay was assumed or inferred in the benchmark replay.

**Recommendation.** Preserve exact contradictions as separate evidence. Treat disagreements about temporal detail as reasons to investigate the observation and discrepancy models. A future comparison should test plausible, independently motivated omitted dynamics as well as possible recording effects, keeping the same training-only decision rules. Do not automatically weaken a specification because of a fine-grid posterior.

## Reproduction

The historical artifact locks require the same code snapshot as the previous calibration. With its archived inputs available, the CLI resumes by sealed fold and records the seeded simulation separately.

~~~bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
snapshot="$PWD/output/nonlinear-search-20261218/versions/b4a30367"
out="$PWD/output/bayesian-resolution-20261218/replay"
mkdir -p "$snapshot"
git archive b4a30367 src/autoformalism scripts | tar -xf - -C "$snapshot"
PYTHONPATH="$snapshot/src:$snapshot:$PWD" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
python -m scripts.run_response_resolution --root "$out" \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified \
  --calibration output/assessment-calibration-20261218/verified
PYTHONPATH=src:. python -m scripts.report_response_resolution --root "$out"
~~~

Result digest on the original run and checkpoint resume was `75a504d6516250ad6461274e1895605881e2061571b9aca0d2067b45e012ce11`.
