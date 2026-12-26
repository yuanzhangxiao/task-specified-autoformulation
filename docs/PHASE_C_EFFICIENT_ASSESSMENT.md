# Can we test competing mechanisms without fitting every alternative?

26 December 2026 · Development study on the 28 earlier presentations, with separate training-only transfer to a new suite. The [planning note](PHASE_C_EFFICIENT_ASSESSMENT_PLAN.md), [noise protocol](PHASE_C_EFFICIENT_POSTERIOR_PLAN.md) and [closest-forecast follow-up](PHASE_C_EFFICIENT_NEAREST_PLAN.md) give the order of the work. This extends [automatic rival generation](PHASE_C_COMPETING_HYPOTHESES.md). It does not modify the frozen forecast engine, a benchmark, or an official score.

**Recommendation.** Use lower bounds to find the best fit and the closest competing explanation. Keep the exact probability calculation for small menus. This preserves the scientific comparison and removes the expensive work. In these experiments a random order with the same bounds recovered most of the speedup.

## Three different decisions

Suppose a specification requires a delayed response to an input. A rival might use a different supplied signal to mimic it. A scientist can ask three questions.

1. Which compliant equation fits best, and which violation of a clause fits best while changing the fewest other clauses?
2. Which fitted rival makes the most similar predictions to the reference on other input schedules? Such a rival could prevent a confident scientific conclusion even when it lost the first comparison.
3. Given a **fixed** menu of forecasts and a measurement model, how much probability do all graphs satisfying a claim carry together?

The first two questions concern different minima. The third is a sum. Elimination for one question alone is insufficient for either of the others. This is why the following work counts are separate. The algorithm never subtracts the cost saved from a different task.

## Results at a glance

The work units for fitting are complete numerical settings, one graph at a particular rate configuration. The work units for scoring are complete distances to distinct forecasts. Every screened row below includes computing its bounds in wall time. Independent post-run audits and common preparation are listed separately.

| Request | Exhaustive | Random with bounds | Ordered with bounds | Savings in settings or distances | Wall seconds, full → ordered |
|---|---:|---:|---:|---:|---:|
| Best fits | 125,400 | 16,311 | 14,875 | 88.1% | 37.91 → 11.19 |
| Closest rivals | 116,880 | 26,923 | 25,081 | 78.5% | 36.40 → 15.16 |
| Fixed-menu Gaussian scoring | 520,192 | 107,294 | 94,624 | 81.8% | 0.053 → 0.102 |

The last row is **slower** despite fewer distances. There were 2–68 labels but only 2–22 distinct predictions per menu. A vectorized equality-aware full calculation was cheaper. Screening, sorting and repeated decisions must also be paid for. These are single-machine timings with one numerical thread per run, without an exclusivity claim. Some other processes ran concurrently. Treat small differences as descriptive. Random order took 11.72, 15.65 and 0.129 seconds respectively. The same fit study repeated after the objective refactor returned exactly the same numerical results and counts, at 38.64, 12.32 and 11.60 seconds in full, random and ordered runs.

### Where the savings came from

| Mathematical operator | All settings for best fit | Ordered | All settings for nearest | Ordered |
|---|---:|---:|---:|---:|
| Regulated removal | 92,160 | 7,830 | 85,152 | 14,698 |
| Transport, source and exchange | 27,936 | 1,789 | 26,532 | 5,187 |
| Ordinary paths | 192 | 144 | 96 | 96 |
| Memory | 48 | 48 | 36 | 36 |
| Nonlinear feedback | 168 | 168 | 168 | 168 |
| Threshold storage | 4,896 | 4,896 | 4,896 | 4,896 |

The first two rows account for most of the work. They share a fit in some coefficients when the upstream dynamics and rates are fixed. We make no speedup claim for arbitrary nonlinear dynamics. The unsupported feedback and storage operators get a zero bound. The search still solves their candidates. On small menus, measured overhead can outweigh the savings.

### Population and accounting

- We used 8,852 generated graphs across 28 public tasks and two complementary halves of each training set. The 90 individual requirements and 28 conjunctions are reused across the comparisons. Variants of one system are dependent. There are no independent replication claims for renaming or changing a rendering.
- The first study made exactly the same 1,168 previously published choices, including coefficients, errors, rates and training warnings. This is 56 halves × four comparisons of parent and whole-specification rival, plus two halves × four comparisons of 90 individual rivals. The four comparisons cross deletion or expansion with a training-domain filter on or off. Another 602 per-pattern choices gave 1,770 labelled answers, reducible to 1,286 distinct membership and filter queries. All arms agreed on every answer and the complete selected predictions. The method protects the training tie rule and never substitutes an ineligible winner. Nearest-by-edit, total warning counts and arbitrary losing fits are outside this request.
- Ordered fitting saved settings in 40 of 56 halves versus exhaustive, with 16 ties. There were 3,180 shared blocks, 2,892 small matrix solves and 384 upstream fits in screen preparation. A numerical safeguard returned zero downstream information on 288 blocks. The cost includes about 1.64 s of screen preparation. Common structural compilation took about 0.70 s. Winner replays for verification took 0.45 s full and 0.14 s ordered. The audit also checked all 125,400 floors against exhaustive losses.
- The second study needs only the restricted compliant candidates and all violating candidates. The expanded-only compliant settings cannot enter that earlier question. This leaves 2,604 reference and 114,276 rival settings. The optimized implementation evaluates eligible settings in one pass for the exhaustive comparison. It saved settings in 24 of 56 halves and tied in 32. Screening rates by **training loss alone** used 47,715 trials in 19.56 s. The second bound skipped 9,650 of 16,058 rival graph visits in ordered search and 8,738 in random order. Building that bound added 1,548 shared solves and 384 upstream fits. An independent 30.27 s audit verified all 114,276 rival distances. The 765 retained labels, their order, violation sets, branch membership and exact prediction arrays matched the earlier menu. The original generator with repeated replays took 58.34 s to build these menus. We use the stronger single-pass 36.40 s baseline.
- The probability study used the **original** complete menu builder before drawing observations. It received no credit for faster fitting or ordering. Exact pooling reduced the 765 labelled hypotheses to 508 distinct forecasts summed over 56 menus. The direct comparator pools these same aliases. Choosing the closest fitted representative of a failure pattern is a prior modeling decision that changes which finite population is being assessed. Error bounds below concern that population only.

## The fitting rule

Let $x$ denote a numerical setting, $g$ a query such as the rivals to a specific requirement, and $f(x)$ its average squared standardized fitting error. A job can contain one setting or a group of settings generated together. Eligibility can include a domain check evaluated only after fitting. Let $L_j$ lower-bound every loss in job $j$, and $b_g$ be the best eligible loss seen for query $g$, initialized to infinity. The tolerance is $\tau(t)=10^{-10}\max(1,t)$. Simplicity and the original setting index decide ties.

~~~text
Compile each query as a subset of graphs with an eligibility filter.
Group equations that share the same upstream dynamics.
Bound the minimum loss of each job from a relaxed readout.
Visit jobs by increasing lower bound.
    Skip a job if for every affected query L_j > b_g + τ(b_g).
    Otherwise fit every setting in the job.
    Update only the queries for which the setting is eligible.
    Keep all ties around each running minimum.
Choose among the final ties by the original rule.
~~~

**Theorem 1.** With valid bounds, the rule returns exactly the exhaustive answers. Furthermore, increasing lower-bound order visits a minimum set of jobs among algorithms using these bounds and this exclusion rule with the given job partition and no supplied incumbents. This optimality concerns the jobs evaluated. It does not include the cost of deriving a stronger bound or other exclusion rules.

*Proof.* The minimum of eligible losses for each query and its upper tie threshold never increase. A skipped job cannot yield an eligible final tie. Let $m_g$ be the true minimum for query $g$. Every job with $L_j\leq m_g+\tau(m_g)$ for some affected query must be visited by any such algorithm. Otherwise the incumbent at its exclusion would have been below the true minimum or its tie threshold. For a job strictly outside all those bounds, each required finite minimizer belongs to a job with strictly smaller lower bound. It will already have been found. If a query has no eligible answer, no job affecting that query can be excluded by this rule. ∎

### A computable lower bound

Stack fitting events and post-initial samples in common units, dividing each target by its own fitting scale. Conditional on a fixed upstream fit and rate choices, many responses are affine in their remaining coefficients. Let $X$ contain a common superset of possible effects and $z$ be a response minus its fixed offset. Write $G=X^\top X$, $b=G^{-1}X^\top z$, and $R=\|z-Xb\|^2$. Suppose a setting can use only columns $S$ of $X$. When the columns are independent,

\[
\min_{\operatorname{supp}(\beta)\subseteq S}
 \|z-X\beta\|^2
 \ \ge\ R+\max_{j\notin S}\frac{b_j^2}{(G^{-1})_{jj}} .
\]

The maximum over an empty set is zero. For a single omitted column this is equality. Completing the square gives $R+(\beta-b)^\top G(\beta-b)$. Constraining a single component $\beta_j$ to zero and minimizing the quadratic gives the stated penalty. Each omission is necessary. Adding the penalties can overstate the lower bound. Use the maximum, add unavoidable losses of frozen upstream outputs and divide by the number of scalar observations. For a graph job spanning several rates take the minimum bound, including every rate.

A block of $m$ observations, $p$ columns, $z$-offset count $s$ and $B$ settings takes $O(mp^2+mps+p^3+p^2s+Bp)$ arithmetic for the relaxed bound, plus signal generation. Sorting $J$ jobs costs $O(J\log J)$. No polynomial-time claim is made about the number of graph choices. [Implementation](../scripts/efficient_assessment/envelope.py) scales columns, merges exact duplicates, reserves numerical slack and falls back to zero on poor conditioning. The theorem is for exact arithmetic. The empirical checks cover this grid and do not certify all floating-point executions.

### Finding the hardest rival to distinguish

Use the same formula with the **reference model's forecast** as the response on other input schedules. An already fitted upstream process retains its coefficients. No post-start measurements on those schedules enter the distance calculation. Compute a lower bound on distance for each graph by taking the minimum across all its rates. Once this is strictly larger than an existing rival distance in the same violation pattern and arm, the graph cannot improve the answer.

The training winner inside a remaining graph still has to be selected by training loss. A distant setting can be its best fit. Dropping that setting by forecast distance would silently change the question. The [two decisions](../scripts/efficient_assessment/nearest.py) also preserve the original matched-rate equivalence checks. The strict exclusion rule is the same as in Theorem 1, with the outer jobs now whole graphs and with no tolerance added to the original distance ordering.


## A guarantee for posterior assessment

Here the machine already has a finite menu of laws, fixed independently of the measurement draw. We center at the reference, whiten by known error scales and assume independent Gaussian observations conditional on the supplied schedules, starts and law. Project onto a subspace containing all differences in forecast means. The orthogonal residual is common to all laws. It cancels from their posterior odds but remains useful for detecting that every model fits poorly. In the comparison space $y$ denotes a whitened measurement, $\mu_i$ a fixed forecast and $\pi_i$ its prior mass.

\[
 w_i=\pi_i e^{-\|y-\mu_i\|^2/2},
 \qquad
 P(A\mid y)=\frac{\sum_{i:H_i\models A}w_i}{\sum_i w_i}.
\]

Here $H_i\models A$ means that graph $i$ satisfies formula $A$. For the full specification, first conjoin its requirements on **each graph**. Multiplying marginal probabilities would generally be wrong. Equal forecasts share one distance calculation but retain separate probabilities in their original prior proportions. Evidence cannot identify the label within such a group.

Let $P$ project onto a few directions chosen from the candidate means and their priors alone. Write $u_i=\|P(y-\mu_i)\|^2$, $c=\|(I-P)y\|$ and $d_i=\|(I-P)\mu_i\|$. Then
\[
 u_i+(c-d_i)^2 \le \|y-\mu_i\|^2 \le u_i+(c+d_i)^2.
\]
These inequalities give computable lower and upper likelihood weights $\ell_i$ and $u_i^{w}$ by applying the decreasing exponential at the two endpoints. Set both weights to $w_i$ whenever the exact distance is evaluated.

~~~text
Group identical forecasts and pool their priors for scoring.
Use up to two prior-weighted principal directions for screening.
Score all laws directly when the projection cost alone is too high.
Calculate lower and upper weights for each distinct forecast.
Refine each uncertain confidence-set membership exactly.
While the sum of lower weights is below 0.99 times the upper sum,
    refine the remaining forecast with the largest weight interval.
Normalize the lower weights. Restore prior proportions within aliases.
Answer clauses and their conjunction on the same graph distribution.
~~~

**Theorem 2.** Let $L=\sum_i\ell_i>0$, $U=\sum_i u_i^w$, $Z=\sum_i w_i$ and $q_i=\ell_i/L$. Then
\[
 \sup_{A}\left|P(A\mid y)-q(A)\right|
 =\mathrm{TV}(P,q)\le 1-L/Z \le 1-L/U .
\]
The supremum is over all subsets of the graph labels. This covers every graph predicate simultaneously, including queries selected after seeing the results. If $L=0$, continue refinement. The implementation uses logarithms to avoid underflow.

*Proof.* Write $P=(L/Z)q+(1-L/Z)s$ where $s$ normalizes the remaining nonnegative weights. If no weight remains, $P=q$. Otherwise the total variation distance to $q$ is at most the mixing fraction on $s$. Since $Z\le U$, the last bound follows. Matching the relative prior split within aliases preserves this argument. ∎

**Choosing the next law.** For tolerance $\epsilon$, let $D=(1-\epsilon)U-L$. Stopping requires $D\le0$. Revealing one law of width $\Delta_i=u_i^w-\ell_i$ decreases $D$ by $(1-\epsilon)(u_i^w-w_i)+(w_i-\ell_i)$, which lies in $[(1-\epsilon)\Delta_i,\Delta_i]$. After mandatory refinements, choosing the $k$ widest remaining intervals therefore achieves at least $1-\epsilon$ of the largest possible reduction in this *certificate gap* for the same number of equal-cost revelations, even relative to an oracle that knows every weight. This comparison concerns fixed partial bounds at a fixed budget. It is not a guarantee on posterior entropy, an optimal stopping time, or the accuracy of a missing candidate family.

**Confidence decisions.** We preserve the separate fixed-design test at a 2.5% exclusion budget. A common and a branch residual check each use 1.25%. If the first fails, the confidence set is empty. Otherwise a branch whose distance interval straddles its chi-square cutoff is evaluated exactly, however small its prior. This yields identical survivor sets and hence identical support, challenge, unresolved and empty decisions. Only the absence of surviving alternatives of the opposite sign, with both signs represented prospectively, warrants a directional conclusion. A union bound controls exclusion of a true included law by 2.5% under the stipulated Gaussian model. A wrong conclusive claim would require excluding the true law. No such bound applies to arbitrary model misspecification. If a posterior threshold rather than this confidence set drives an action, refine further whenever the certified interval straddles that threshold.

### Measurements

Each of 56 designs received 512 fresh draws at each of two relative noise scales, 0.1 and 0.5. The prior gave half its mass to the reference and distributed the remainder evenly across the retained patterns of violated claims, then within a pattern. The draws came from the compliant reference 28,687 times, a deletion rival 20,166 times and an expansion rival 8,491 times. These are simulated truths conditional on the generated menus. No measured benchmark event receives an empirical posterior from this experiment.

| Endpoint | Individual clauses | Entire specification |
|---|---:|---:|
| Simulated answers | 184,320 | 57,344 |
| Support | 86,135 | 13,541 |
| Challenge | 43,372 | 22,081 |
| Unresolved | 50,492 | 20,396 |
| No law survives | 4,321 | 1,326 |
| Wrong support / wrong challenge | 69 / 71 | 34 / 40 |
| Changed confidence decisions vs exhaustive | 0 | 0 |
| Brier score, full | 0.043296664 | 0.055629119 |
| Brier score, ordered | 0.043296666 | 0.055629147 |
| Largest probability error, percentage points | 0.09059 | 0.08582 |

Brier score is the mean of $(p-\mathbf{1}_{\mathrm{true}})^2$. This numerical audit includes the empty sets. On nonempty testable rows only, the entire-specification Brier scores were 0.055898139 and 0.055898168. No 5% or 95% probability flag changed, an empirical finding. The true generating law was absent from the confidence set in 1,402 of 57,344 draws (2.44%). Many exclusions produced an empty set. A probability calculated for an empty set is withheld from scientific use.

There were 31,133 required refinements at a survival boundary. Ordered screening used 4,084,105 coordinate operations by the [predeclared proxy](PHASE_C_EFFICIENT_POSTERIOR_PLAN.md), versus 6,582,272 for direct scoring. The largest computed error allowance was 0.9934 percentage points. The largest actual total variation error was 0.09059 percentage points.

The size control used fixed, low-rank menus of 16, 64 and 256 predictions. For 256 predictions, ordered scoring computed 1,062 of 131,072 distances at relative noise 0.1, and 31,639 at 0.5. It took about 14.7 vs 23.2 ms at lower noise and 26.1 vs 24.3 ms at higher noise. The control has only eight independent response directions in a 255-column QR comparison space and nearly perfect discrimination. It demonstrates the role of separation and overhead. It is weak evidence for elapsed-time savings in a large, genuinely high-dimensional problem. An exact implementation exploiting all low-rank structure could be faster still.

## Running the experiments

Use the repository environment with one BLAS thread. The old release authorizes the public training inputs by digest. Its fitted equations are not inputs. Use fresh directories or their exact checkpoints.

~~~bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
comp=output/formal-rehearsal-20261222/compiled
method=output/formal-freeze-20261223/main/method
pin=0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1
root=output/efficient-assessment-reproduction
python -m scripts.efficient_assessment.fit_study "$comp" "$method" "$pin" "$root/fits"
python -m scripts.efficient_assessment.nearest_study "$comp" "$method" "$pin" "$root/nearest"
python -m scripts.efficient_assessment.score_study "$comp" "$method" "$pin" "$root/scores"
python -m scripts.efficient_assessment.scale_control "$root/scale"
~~~

The raw SHA-256 of the repeated fitting result was `8867e61798f2402446937335634561838fb0555ecd69f8a8ed7d5de3f2b5da45`. The earlier study at `488464bb` used `cd4fa4860b4eec9ac105cd2733e253cd257b78cb10215d3537c3c0adea728188`. All 56 numerical records were identical. The first timings appear above. The original comparison is an audit input only. To verify a repeat use its own raw digest.

~~~bash
old=output/competing-hypotheses-20261225/release_public/results.json
old_sha=dbcb53b9d2c46212f7fdff5419b86e2437bef79560e9b8539e730c8feb1aab78
fit_sha=8867e61798f2402446937335634561838fb0555ecd69f8a8ed7d5de3f2b5da45
python -m scripts.efficient_assessment.replication "$old" "$old_sha" "$root/fits/results.json" "$fit_sha"
~~~

The [nearest-forecast verifier](../scripts/efficient_assessment/nearest_study.py) compares the retained points to [the exact scoring menus](../scripts/efficient_assessment/score_study.py). All three experiments checkpoint by training split. Time measurements are in separate files keyed by the numerical report. The reproducibility hash changes if pinned code, source, environment or inputs change. No inference service is needed.
