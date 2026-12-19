# When can we trust a mechanism probability?

18 December 2026 · [Training report](../output/assessment-calibration-20261218/verified/REPORT.html) · [Previous computational bounds](PHASE_C_SHARED_RESPONSE_BOUNDS.md)

**Decision.** Retain the structural checks. Report sensitivity to the error model before using trajectory evidence to question a specification. Keep disputed requirements unresolved. This experiment changes neither production fitting nor the specification. It uses frozen training predictions and controlled simulations. No validation or test outcomes enter the experiment.

## What is known about the error?

Let $m$ index a frozen forecast, including an equation, fitted coefficients, initial conditions and numerical solver. Write a measurement from instrument $r$ on event $j$ as

$$
Y_{jr}(t)=f_m(x_j,t)+\delta_{mj}(t)+\epsilon_{jr}(t).
$$

Here $\delta$ is the error shared by independent measurements of this realization. It can include missing dynamics, incorrect coefficients, errors in supplied inputs or latent initial values, and numerical error. Instrument error is $\epsilon$. Separating the structural part of $\delta$ requires additional information. Even collecting many independent sensor readings cannot separate two wrong mechanisms with identical predictions. [Brynjarsdóttir and O’Hagan](https://www.tonyohagan.co.uk/academic/pdf/simmach.pdf) explain the related confounding of parameters and model discrepancy.

1. **Known measurement protocol.** Use the declared error model. The historical replay verifies that both measurement noise and initial observation noise are explicitly zero. It refuses missing, ambiguous or nonzero values. The general likelihood also accepts an externally known, nonnegative independent sensor SD in standardized units, with exact starts. Uncertain initial readings require joint modeling or propagation through the forecast.
2. **Verified repeats.** Consider two conditionally independent, unbiased readings of the same realization with the same conditional variance and a forecast fixed beforehand. In the following equations the expectation conditions on that realization and forecast.

$$
\tfrac12 E[(Y_1-Y_2)^2]=\sigma_\epsilon^2,\qquad
E[(Y_1-f_m)(Y_2-f_m)]=\delta^2.
$$

The shared discrepancy cancels in the difference. Independence makes the cross-noise term vanish in the product. A shared sensor bias would also survive in the second estimate. Time dependence affects precision. Sample moment estimates may be negative near zero and are reported without clipping. Never use two distinct interventions as two readings of the same trajectory.

3. **Unknown protocol with one reading.** Abstain on the split. For any $0\le q\le1$, independent Gaussian terms with variance $q$ and $1-q$ have the same sum distribution. A similar ambiguity holds for splitting a covariance matrix. Smoothness alone cannot make the split unique. Even with a known total residual law, the physical attribution needs information such as instrument calibration or verified repeat observations.

The paired control reuses the exact same first series for five different splits. With 50,000 pairs at the 50/50 split, sensor variance was estimated at 0.4982 and shared squared error at 0.4953. The first series alone returned no estimate.

## General algorithm

The same rules apply to every output and task. Only the archive adapter knows where to find the sealed public files. All scales, forecasts and mechanism labels come from the original training runs. No simulator equations enter the benchmark inference.

1. Use fits locked on events A. Each variant has a starting forecast and a protected recovery forecast, with fallback to the start where required. Forecast the separate training events B given their allowed initial readings and supplied signals. Omit the initial instant from scoring. Divide errors by the target scales locked on A.
2. Conditional on candidate $m$ and a law $h$ for each output, compute a normalized joint Gaussian density over each event. Its covariance for output $k$ is
   $$
   C_{jkh}=a_{jk}^2 s_h^2 K_h + \sigma_{\epsilon,k}^2 I .
   $$
   The kernel is exponential or Matérn 3/2 on elapsed times divided by event duration. The prior is uniform over these kernels, length fractions 0.0125, 0.05, 0.2 and 0.8, and discrepancy SDs $2^p$ for integer $p=-12,\ldots,2$. These are modeling choices. They do not follow from benchmark names or known equations. The shared-scale arm fixes $a=1$. The variable-scale arm integrates $a$ over 0.25, 1 and 4 with probabilities 0.2, 0.6 and 0.2 independently per event and output. We also replayed all six earlier fixed laws. The post-initial residual process is stationary, without a constraint that discrepancy vanish at the first post-initial time.
3. For a subset $S$ of assessment events integrate the event amplitude first, then the shared law for each output and finally the candidate. Let $L_{jmkh}$ be the amplitude-averaged density. Under conditional independence across events and outputs,
   $$
   Z(S)=\sum_m \pi_m\prod_k\left[\sum_h p(h)\prod_{j\in S}L_{jmkh}\right].
   $$
   Include the covariance determinant. Dropping it can favor excessively large variances. Use equal weight by mechanism pattern, split among its forecast slots, and check equal weight by slot as a sensitivity analysis. Candidate forecasts are alternatives, never extra data. All eligible forecasts are replayed. Previous omission bounds specific to a different likelihood are not reused.
4. **Predictive calibration.** For each $j\in B$, use the other B events in that same fold to infer the candidate and law weights. Check central 90% predictive intervals for individual readings and for each output’s post-initial sample mean. Under one Gaussian component the latter variance is $\mathbf 1^T C\mathbf 1/n^2$. Use the mixture CDF for quantiles. The held event’s log score is $\log Z(B)-\log Z(B\setminus\{j\})$, divided by its number of scalar observations. The interval score is width plus 20 times distance outside the interval. Average coverage and interval scores over outputs and then events. At least two B events are required. Pooling residuals across folds would leak data because other folds could have fitted the held event.
5. **Mechanism assessment.** For each supported claim $H$, restrict the outer sum of $Z(B)$ to candidates satisfying it, and divide by $Z(B)$. Use each event once. Multiplying the overlapping leave-one-out scores would count the same outcomes repeatedly. Interpret the resulting probabilities conditional on the fitted roster and error model. The full specification may include other, untested requirements.
6. **Sensitivity.** Compare both priors and all eight error models. As a further exploratory check, use the shared-scale arm and pattern prior on nested grids retaining every fourth or sixteenth sample and the endpoint. Keep the fits, inputs, duration and laws fixed. A reversal spans probabilities at most 0.05 and at least 0.95. Treat a claim with no represented rival as unassessed. Report deletion of one assessment event separately, since that may remove the only informative intervention.

### Guarantees and their limits

**Calibration under the assumed joint law.** Let $p=P(H\mid Y)$, let $D$ be the higher posterior probability decision, and let $c=\max(p,1-p)$. Then $E[1\{D\text{ wrong}\}\mid c]=1-c$ by conditioning first on $Y$. Thus among decisions with $c\ge .95$, expected error is at most 5% under the generating prior and likelihood. A fixed unknown mechanism outside this model has no such guarantee. Likewise a continuous correctly specified predictive CDF transforms its observation to a uniform random variable conditional on the calibration data. This gives nominal coverage in expectation, with no guarantee that a particular small panel attains it.

**Effect of sampling.** For the same prior and law, write $C$ for the coarser observations and $F$ for the remaining observations. The exact increase in log odds on adding the remaining times is
$$
\log O(H\mid C,F)-\log O(H\mid C)
=\log p(F\mid C,H)-\log p(F\mid C,\neg H).
$$
The kernels on retained points are submatrices of the original kernels. Log odds are computed directly from two log sums even when reported probabilities round to zero. The identity explains how detailed residual shape can override agreement on trajectory levels.

**Cost.** With $n$ times, $M$ slots, $K$ outputs and $H$ candidate covariance settings including amplitude choices, a direct dense likelihood takes $O(H(n^3+n^2 KM))$ per event. At zero measurement noise only the distinct kernel and length pairs require Cholesky solves. Scaling quadratic forms then costs $O(HKM)$. Conditional independence avoids enumeration of $H^K$ joint assignments. The grid has finite support and is not a bound on a continuous class of discrepancy processes.

## Results

### Controlled systems with known mechanisms

We drew 20,000 systems from the same prior over 27 pulse-response ODEs used in the previous controls, and three fallible mechanism statements per system. The two interventions distinguish some mechanisms that agree under a single pulse. Independent discrepancy paths share a law drawn uniformly over the two kernels, length fractions 0.05 and 0.2, and SDs 0.125 and 0.5. This controlled mixture has narrower support than the benchmark experiment. Each method saw the same observations. The independent-error alternative received the correct marginal variance.

| Sensor SD | Assumption | Individual Brier ↓ | Confident decisions | Predicted error | Observed error |
|---:|---|---:|---:|---:|---:|
| 0 | Independent observations | 0.05124 | 58,443 | 0.047% | 4.444% |
| 0 | Average over correlated laws | 0.01317 | 55,066 | 0.160% | 0.154% |
| 0.125 | Independent observations | 0.05086 | 58,326 | 0.049% | 4.370% |
| 0.125 | Average over correlated laws | 0.01629 | 53,946 | 0.192% | 0.193% |

Brier is mean squared error of the statement probabilities. Confidence includes decisions in both directions. The two mixture error gaps are smaller than one Monte Carlo standard error, accounting for shared draws within each trio of claims. This is a check of an in-family simulation.

**Counterexample.** In a separate stress test the readout adds $(d^*-d)u$ to the response containing the true direct term $du$, with $d^*=1$ when $d=0$ and zero otherwise. The measurements then look exactly like the rival mechanism. At zero sensor noise, all 19,999 high-confidence direct-effect decisions were wrong. The constructed omission is intentionally extreme. No increase in temporal sampling can separate identical observable distributions.

### Archived forecasts

Of 20 training folds, seven had no available models, including all four T2-hard folds. Two basin folds had one B event each. We assessed the remaining 11 folds with 392 forecast slots, including 12 CSTR-hard events from diagnostic-only folds. All 132 applicable fixed-law posterior calculations reproduced the historical probabilities. Counts refer to task-events and folds with shared data and related designs, not independent experiments.

| Law | Events | Log density per reading ↑ | Point coverage | Mean coverage | Mean interval width | Interval score ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Fixed SD 0.25, length 0.05 | 40 | 1.429 | 98.3% | 87.5% | 0.460 | 0.678 |
| Shared scale per output | 40 | 5.073 | 91.0% | 90.0% | 1.044 | 1.247 |
| Variable event scale | 40 | 6.067 | 96.2% | 95.0% | 1.965 | 2.633 |

The shared-scale mean intervals covered 4/4 basin events, 16/16 CSTR-easy, 12/16 CSTR-hard and all outputs on 4/4 T2-easy events. The variable-scale law improved log density and widened intervals. The original illustrative fixed law scored better on mean intervals. No selection was made from these scores. In all 11 folds, the largest change from the solver grid refinement was below the smallest pooled forecast RMSE. That is a convergence diagnostic, not a bound on exact numerical error.

Three of 33 fold-by-claim comparisons changed from strong support to strong opposition solely with sampling density.

| Claim | Log odds every 16th | Every 4th | Full | Best worst RMSE with | Without |
|---|---:|---:|---:|---:|---:|
| CSTR-hard fold 3, use of Cf | 86.1 | 62.6 | −281.8 | 0.1814 | 1.4245 |
| T2-easy fold 1, delayed I to U | 37.5 | −187.9 | −769.5 | 0.1365 | 0.3013 |
| T2-easy fold 1, use of meal input | 37.5 | −187.9 | −769.5 | 0.1365 | 0.3013 |

For the last two comparisons, the candidates retaining the property achieved a smaller worst normalized RMSE across events and outputs. The fine-grid likelihood under the assumed covariance strongly favored competitors. These are two claims on the same roster and four events. They are not independent discoveries. Administered insulin remained uninformative on these events, separate from the earlier training intervention where it varied.

Across error laws, priors and the two additional sampling checks, 22/33 comparisons retained at least 95% support, eight were unresolved and three reversed. Requiring the same support after deleting each event in turn left seven. Stability is a sensitivity label, never a certification of biological or physical truth. The useful next control is to compare evidence about intervention responses and event averages separately from the conditional evidence in densely sampled residuals, on new controlled systems with known omitted dynamics.

## Follow-up

The [Bayesian assessment by time resolution](PHASE_C_RESPONSE_RESOLUTION.md) uses all observations to isolate the effect of temporal detail. It includes paired intervention checks, a nested forecast comparison and controlled recording delays.

## Reproduction

Use the archived dependency snapshot for the historical training locks. The new modules are loaded from this checkout. Checkpoints refuse a changed plan.

~~~bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out="$PWD/output/assessment-calibration-20261218/verified"
snapshot="$PWD/output/nonlinear-search-20261218/versions/b4a30367"
mkdir -p "$snapshot"
git archive b4a30367 src/autoformalism scripts | tar -xf - -C "$snapshot"
PYTHONPATH="$snapshot/src:$snapshot:$PWD" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
python -m scripts.run_discrepancy_calibration --root "$out" \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified
PYTHONPATH=src:. python -m scripts.report_discrepancy_calibration --root "$out"
~~~

The results digest reproduced on resume was `8624d48ef76a344413ea52aca970b66b30d57d0885466914e2f62e6782d58b34`.
