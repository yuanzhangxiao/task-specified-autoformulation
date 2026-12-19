# When can refitting change the evidence for a requirement?

18 December 2026 · [Training report](../output/joint-search-20261218/verified/REPORT.html) · [Fitting bounds](PHASE_C_NONLINEAR_BOUNDS.md) · [Finite posterior](PHASE_C_FIT_SKIPS.md) · [Specification assessment](PHASE_C_SPECIFICATION_EVIDENCE.md)

## Three questions

1. **Does an equation obey the typed specification?** Evaluate each input, path or other supported requirement on the fitted model, including whether a purported contribution has vanished. This is a structural check. An unimplemented requirement stays untested.
2. **Can an equation family explain the trajectories?** A feasible fit demonstrates attainability at its loss. A valid lower bound above a declared tolerance rules out an adequate fit within that family. Intermediate cases remain unresolved. This part is deterministic.
3. **Do the observations support the requirement?** Compare models satisfying and violating the claim under an explicit observation law and prior. Assess them on training events B held separate from the fitting events A. This is the Bayesian calculation. A scientific claim is stronger than a numerical statement about this finite list.

A good fit alone cannot identify the right mechanism. If two models make identical predictions on B, the observations on B multiply their prior odds by one. A small numerical error on the odds cannot remedy that lack of information.

## What changed

We kept the same 204 variants and protected recovery outcomes. Each run first seals the fitting calculation on A. The assessment then derives bounds before reading the outcome forecasts. An exhaustive replay checks the decisions. All folds use the same code, without channel names, mechanism-specific weights or parameter ranges chosen from fitted results. The previous unrestricted bounds remain available and overlapping lower bounds are combined by taking the maximum.

### Identify and solve a linear part of a nonlinear model

Separate parameters into a group $a$ and the remainder $b$. We seek equations whose stacked forecast is $c(b)+X(b)a$ with $b$ fixed. An apparently linear occurrence in a derivative can become nonlinear after feedback.

* Propagate parameter dependencies from initializers through algebraic equations and derivatives until no dependency set grows. A zero starting value never removes a dependency.
* Ban coefficients reaching nonlinear functions, powers or denominators. At every multiplication connect every coefficient on one side to every coefficient on the other. A self-edge forbids that coefficient.
* Repeatedly take a remaining minimum-degree vertex and remove it and its neighbors, breaking ties by name. This is a maximal independent set. It need not be the largest.
* At the initial $b$, get the intercept and columns by finite shifts and simulate the proposed least-squares solution in the original equations. Preserve the starting values on failure.

By induction through initialization, expression evaluation and integration steps, each product has at most one factor depending on selected coefficients, and nonlinear operations have none. Hence the forecast really is affine in the selected block. With $p$ selected parameters the diagnostic takes at most $p+2$ full training simulations. An illustration from CSTR-hard used nine of twelve free coefficients together, with the three rates fixed. In T2 a typical block contained four disposal coefficients, with the insulin and glucose trajectories recomputed during replay.

The conditional optimum is not a lower bound when $b$ can change. These exploratory solves do not enforce the original intervention and sign safeguards. None of their parameter vectors enters the protected comparison. This is why we also need a projection valid over **all** $b$.

### An unrestricted lower bound from shared responses

At each time, stack the predictions of a particular target across events sharing a time grid. Build a linear space $S_t$ using the vector of ones, allowed initial readings and all upstream supplied signal columns through $t$. Extend the space for each nonlinear subexpression separately.

For example, if the forcing contains $a\,x+b\,\tanh(k u)$ with arbitrary $k$, add a column indicating each distinct history of $u$. This admits any value of the nonlinear term for each history, shared by events with that history. There is no reason to give it separate columns for differences in $x$. In contrast, a product involving both variables must be grouped by their joint histories. For a nonlinear function of hidden states, trace all the upstream initializers and forcings of those states. If this makes every event distinct, the constraint can become vacuous.

**Containment.** After these replacements each expression is affine in the remaining states, columns and substituted terms, conditional on any fixed shared parameters. The bound follows inductively through the allowed initializations, linearly interpolated forcings, algebraic substitutions and discrete RK stages. Histories through the right endpoint determine the required within-step forcing. Therefore every legal prediction vector belongs to $S_t$. Spaces expand with time, so the preceding prediction also belongs to $S_t$. Ordinary residuals and the whitened innovations of an exponential error law can both be projected onto $S_t^\perp$. The residual sum of squares in the complement is unavoidable.

The code uses integer arithmetic on the binary input values to determine rank before converting the projector to floating point. This preserves directions that might otherwise be dropped as nearly dependent. Storage for the projection matrices is $O(Tn^2)$ for $n$ events and $T$ samples in a group. Rank construction can be expensive with many events and large exact integers.

### A second unrestricted bound from derivative signs

Start with unrestricted coefficient and state intervals. Bound the derivative from the supplied signal ranges and proved expression signs. For a known initial value and per-interval derivative upper bounds $u_i$, every RK4 stage through interval $j$ obeys

$$
y \le y(0)+\sum_{i\le j}\Delta t_i\max(u_i,0).
$$

The internal and final RK4 combinations use nonnegative weights with sum at most one for a stage or step. Negating gives the lower envelope. Substitute the envelopes in the equations for up to three passes. A threshold transfer can now be proved inactive even without knowing the multiplying coefficient. Unknown signs remain unrestricted. In the basin example an omitted inflow keeps an upstream state at or below its initial threshold. Its downstream transfer therefore vanishes for every admissible coefficient, even if the upstream level could fall below zero.

For one output and event, let $d$ be the standardized distances from observations to these prediction intervals. Ordinary squared error is bounded below by $\|d\|^2$. For correlation matrix $R$ with nonnegative entries and unit diagonal, Cauchy–Schwarz gives the stronger of $\max_i d_i^2$ and $\|d\|^4/(d^\top R d)$ as a lower bound on whitened squared error. Use the sign of the actual residual to orient $d$ in the proof. Its quadratic form is at most $d^\top R d$. A zero vector contributes zero.

## How the fitting guarantee sharpens Bayesian assessment

A retained recovery uses the *same* coefficient vector for A and B. It either improves on the initial fitting loss $u$ or reuses the initial fit. This restricts which forecasts on B are possible. We do not treat fitting loss as a likelihood on B.

Let $Y$ be post-initial observations standardized by fixed target scales. Let $D$ give fitting events their NMSE weights so that $\|D e_A\|^2\le u$, with $e=Y-\hat Y$. Let $W$ whiten temporal correlation at unit noise SD, and let $\sigma$ be the hypothesized relative SD. Define $Q_B=\|W_B e_B\|^2/\sigma^2$. Rows in the same time group have the same transform. Let $P$ denote projection onto the response-space complement at every target and sample across A and B together. Then $P W\hat Y=0$.

**Proposition.** For any $w=P w$ with $w_B\ne0$,

$$
Q_B \ge \ell(w)=
\frac{\big[w^\top W Y-\sqrt{u}\,\|D^{-T}W_A^\top w_A\|\big]_+^2}
{\sigma^2\|w_B\|^2}.
$$

**Proof.** Replace $Y$ in the dot product by $e$ because the forecast term vanishes. The fitting contribution is at most $\sqrt{u}\,\|D^{-T}W_A^\top w_A\|$ by Cauchy–Schwarz. The assessment contribution is at most $\sigma\|w_B\|\sqrt{Q_B}$. Rearrangement gives the claim. It holds for any chosen contrast, so the largest of several valid bounds is still valid, including for contrasts computed from B. No fitted equation or weight in the Bayesian mixture is chosen using B.

We try $w=P(I+\eta P I_A P)^{-1}P W Y$, where $I_A$ masks the fitting rows and $\eta\in\{0,1,15,255,4095\}$. Larger values discourage directions explainable by moving the predictions on A. These choices affect tightness only. Each solve uses a small matrix across events. The straightforward dense implementation costs $O(Tn^3)$ per penalty and target. An unrestricted choice of $w$ could sharpen the result.

**Controlled check.** Use the four input pairs $(0,0),(0,1),(1,0),(1,1)$ and target $uv$ at three post-initial times. The first three events form A. On B alone even an additive model can fit a constant observation. With zero fitting loss, the additive family must predict zero on B because its four forecasts obey $\hat y_{00}-\hat y_{01}-\hat y_{10}+\hat y_{11}=0$. The bound gives exactly three units of squared error before numerical margins. At independent noise SD 0.25 the corresponding log likelihood penalty is 24. A model allowing the product fits all four events. The unit test checks both the bound and the resulting finite posterior. Relaxing the fitting budget sufficiently restores ambiguity.

## From a loss bound to a probability bound

Each candidate has one starting prediction and one protected recovery slot of equal prior weight. The latter may repeat the former. We compare equal mass per variant and equal mass per initial mechanism pattern. Mechanism labels are checked again after refitting. For a claim $H$, the full probability in the finite forecast mixture is

$$
P(H\mid B,A)=
\frac{\sum_i \pi_i \exp(-Q_{B,i}/2)\,\mathbf 1\{H(i)\}}
{\sum_i \pi_i \exp(-Q_{B,i}/2)} .
$$

The prior and forecast list are conditional on A. This is not a marginal likelihood integrating over every possible coefficient, equation or interpretation of the text. It assesses which fitted hypotheses receive weight within the declared list.

For the evaluated predictions let $Z$ be the denominator so far. For pending recoveries use $R_{\max}=\sum_{\rm pending}\pi_i e^{-\ell_i/2}$ with a bound valid for the entire recovery. Then $\delta=R_{\max}/(Z+R_{\max})$ bounds the probability shift for **every** claim simultaneously. The full mixture places at most this fraction of its mass on pending outcomes even if every pending label changes. The reported numerical interval is $[(1-\delta)P_{\rm evaluated},(1-\delta)P_{\rm evaluated}+\delta]$. Its width measures unfinished computation. It does not measure scientific uncertainty.

## Results on the archived training folds

Thirteen of 20 folds contained candidates. Seven abstained, including all four T2-hard folds. There were 204 candidate recoveries with 3,929 optimizer calls in the archive. We used the same 12 settings on each fold (three relative SDs, two correlation lengths and two prior weightings). The scan requests the largest possible remaining likelihood contributions until the probability error bound falls below 0.01. Every omission was checked against all archived recoveries. Counts are retrospective, with no claim of elapsed time savings.

| Decision | Previous skips | Current skips | Corresponding archived calls |
|---|---:|---:|---:|
| Keep a lowest-loss model on A | 56 | 66 | 1,304 |
| Keep a lowest-loss model in each initial claim group | 0 | 0 | 0 |
| Preserve all claim probabilities on B within 0.01 under every setting | 30 | 37 | 740 |
| Pass both the overall loss and probability rules | 30 | 35 | 700 |

The conditional affine fit found an eligible coefficient subset in 180/204 variants. A total of 780 of 3,870 free coefficient occurrences were selected. The diagnostic reduced training loss by at least 1% in 140 variants. Every retained result was directly replayed. These are fitting opportunities, not additional exclusions.

The ten additional overall training exclusions were basin variants. The response projection tightened 13 training bounds without moving those candidates across the threshold. The probability comparison, in contrast, benefited from all three new steps.

| Cumulative assessment method | Omitted under all settings | Corresponding calls |
|---|---:|---:|
| Earlier bounds | 30 | 600 |
| Add nonlinear response spaces | 32 | 640 |
| Add derivative signs | 36 | 720 |
| Add the joint fitting constraint | 37 | 740 |

The largest guaranteed shift under the final rule was 0.007723 (0.7723 percentage points). The largest observed absolute error in the tested joint and marginal probabilities was below 1.6e-10. No T2 recoveries could be skipped. These are conditional guarantees in real arithmetic. Floating-point guards and the exhaustive comparison are separate checks, not a machine-verified proof.

### Interpretation in three cases

For illustration use prior mass equal by initial claim pattern, relative noise SD 0.5 and exponential correlation length 0.05 times event duration.

* **CSTR-hard, fold 1.** For the fifth variant, which omitted feed concentration, the old assessment squared-error floor was 12.1284. The joint fitting constraint raised it to 23.6351. The likelihood ceiling fell from 0.002325 to 0.00000737 after dropping the common normalization. The scan now requests four of sixteen refits. The evaluated mass is 0.0274555, the ceiling on the remaining mass is 0.00003961, and the numerical interval for all three tested inputs is [0.998559, 1.000000] rounded outward. The separate requirement to distinguish transport, reaction heat and heat exchange remains untested.
* **CSTR-hard, fold 2.** All assessment events held feed temperature at 350 K. Ten of 16 predictions had an identical counterpart with the opposite label for that input. The numerical interval for this claim is [0.499987, 0.500013] rounded outward. Finishing the sum gives about 0.50. This is precision about an unresolved comparison.
* **T2-easy, fold 1.** None of the four assessment events included administered insulin. Each of the 216 prediction slots had a byte-identical counterpart on the scored samples with the opposite input-use label. The conditional probability was 0.50 for administered insulin, about 0.996 for the delayed insulin-to-disposal path and 0.124 for the conjunction of five tested claims. A low probability for the conjunction can reflect several unresolved claims. It cannot be read as a confident diagnosis of which requirement is incorrect.

The earlier observation-scale check raised warnings for all 156 fold and setting combinations. Models outside the supplied roster are also absent from the denominator. These calculations quantify **computational reliability conditional on assumptions**. They do not establish calibrated scientific probabilities. We have not modified production fitting, model selection or benchmark data. No validation or test outcomes were used.

## Statistical follow-up

The [calibration experiment](PHASE_C_DISCREPANCY_CALIBRATION.md) separates known measurement noise from uncertainty in frozen forecasts. It checks the mechanism probabilities on simulated systems with known answers and tests forecast intervals on whole training events.

## Reproduction

Use the project Python environment and the archived fitting and assessment records. The historical dependencies are loaded from revision `b4a30367`, while the new analysis scripts are imported from the checkout. Reusing the same destination verifies immutable checkpoints. Choose a new destination for another version.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
out="$PWD/output/joint-search-20261218/verified"
snapshot="$PWD/output/nonlinear-search-20261218/versions/b4a30367"
mkdir -p "$snapshot"
git archive b4a30367 src/autoformalism scripts | tar -xf - -C "$snapshot"
PYTHONPATH="$snapshot/src:$snapshot:$PWD" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
python -m scripts.run_shared_bounds --root "$out" \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified
python -m scripts.report_shared_bounds --root "$out"
~~~

The local folder contains `fitting.json`, `results.json` and a self-contained `REPORT.html`. The result digest reproduced on resume was `23a2fbaeacc8a8f81a31048cab2147f9ad59d91fa067b3a1b4345b37a4ddb7cd`.
