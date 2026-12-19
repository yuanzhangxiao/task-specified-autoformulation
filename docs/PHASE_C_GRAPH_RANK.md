# How much detection power does a finite simulation retain?

19 December 2026 · [Preregistered comparison](PHASE_C_RANK_PROTOCOL.md) · [Rank procedure](../scripts/graph_release/rank.py) · [Study](../scripts/graph_release/rank_study.py) · [Graph inference](PHASE_C_GRAPH_CONDITIONAL.md)

This is a research alternative to the fixed threshold. The released decisions use the arithmetic verification of the fixed rule. The rank and fixed rules must not be combined by reporting whichever rejects.

## Statistical question

For one graph absence set, center the whitened measurements within every group that the graph forces equal. Use orthonormal coordinates $V$ of these differences. Let $P=N(0,I_d)$ be the null and let $Q$ be the pre-issued mixture of projected ODE predictions, persistence and diffuse alternatives. The statistic is
\[
  T(v)=\log(q(v)/p(v)).
\]
The release demands $T>\log(1/\alpha)$. That universal threshold need not use the available false alarm probability. Under a simple known null, an exact quantile is generally more powerful. It depends on the proposed models and the intervention design. Simulation replaces a difficult quantile calculation by a finite rank comparison.

The underlying methods have substantial precedent. See [Hope on Monte Carlo significance tests](https://academic.oup.com/jrsssb/article/30/3/582/7026894) and [Jöckel on finite-sample power](https://doi.org/10.1214/aos/1176349860). We use the principles to quantify the cost of a simulation budget for a collection of graph-induced equality tests and prove the bounds used here explicitly. No general priority claim is intended.

## Method

Fix $N$ and $k$ with $\alpha=k/N$. Simulate $N-1$ independent null scores. Equivalently simulate standardized readings under any one collection of group means and project them in the same way. The observed score is the remaining one. Reject only if fewer than $k$ reference scores equal or exceed the observation. Charge close numerical ties against rejection. Empty contrast spaces always remain open. When two absence sets imply the same partition, reuse the same reference set and ranking. Apply all-superset [closed testing](PHASE_C_GRAPH_CONDITIONAL.md) to these local decisions alone.

### Theorem 1. Finite validity and optimal assignment

Conditional on the design and the fitted roster, with independent null simulations, the local error probability is at most $k/N$. Among symmetric tests that select at most $k$ of the pooled $N$ points for rejection conditional on their unordered values, ranking by $q/p$ maximizes detection probability under $Q$ when the ranking has no ties. With ties, random allocation uniformly within the boundary tie group gives the same optimality.

*Proof.* Under the null all points are exchangeable. Conditional on the unordered pool the measured point is uniformly distributed over the positions. Under the alternative, randomly place one $Q$ point amongst $N-1$ points from $P$. Given the pool, the chance that position $i$ is the $Q$ point is proportional to
\[
 q(v_i)\prod_{j\ne i}p(v_j)\ \propto\ q(v_i)/p(v_i).
\]
Spending the $k$ slots on the largest probabilities is optimal. Conservative ties only reduce the null rejection probability. $\square$

### Theorem 2. Finite comparison with the ideal test

Assume a continuous null score distribution and exact ordering. Write $\beta(a)$ for the power of the ideal test that uses the top $a$ fraction of likelihood ratios under $P$. This is the Neyman-Pearson optimum against $Q$ among tests on these projected observations. Then
\[
 \left[1-(1-\alpha)\Pr\{\mathrm{Binomial}(N,\alpha)=k\}\right]\beta(\alpha)
 \ \le\ \beta_{\rm MC}\ \le\ \beta(\alpha).
\]

*Proof.* The upper-tail mass $U$ of the $k$th largest reference score has distribution $\mathrm{Beta}(k,N-k)$ by the uniform order statistic identity. Thus $\mathrm E U=\alpha$ and $\beta_{\rm MC}=\mathrm E\beta(U)$. The power curve is nondecreasing and concave because it integrates the decreasingly ordered likelihood ratio against null probability. Jensen gives the upper bound. Concavity on $[0,\alpha]$ and monotonicity above imply $\beta(u)\ge\beta(\alpha)\min(u/\alpha,1)$. Integrating the deficit gives
\[
  \mathbb E(1-U/\alpha)_+
  = I_\alpha(k,N-k)-I_\alpha(k+1,N-k)
  = {N-1\choose k}\alpha^k(1-\alpha)^{N-k}.
\]
Here $I$ denotes the regularized incomplete beta function. The last equality follows by integrating the derivative of $u^k(1-u)^{N-k}$. This is the stated binomial mass times $1-\alpha$. $\square$

The ratio is sharp for a general concave power curve. An alternative concentrated uniformly on a null set of probability $\alpha$ produces the piecewise-linear lower envelope with randomized ordering within ties. Continuous likelihood ratios can approximate that envelope. This observation does not assert tightness for a particular ODE mixture. A simpler conservative deficit bound is $\sqrt{(1-\alpha)/(\alpha(N+1))}/2$ by the variance of $U$ and equality of its expected positive and negative deviations.

At $N=4{,}000$, $k=100$, the power fraction is at least **0.96064044**. This is a fraction of ideal **local power against the mixture**, with the same projected measurements and stated assumptions. It is not 96% absolute detection or a guarantee about the closed family. For a different alternative $Q'$ a total variation discrepancy $\delta$ gives the weaker bound $c\,\beta_{Q'}^*(\alpha)-(1+c)\delta$ with $c=0.96064044$, because the power of each test changes by at most $\delta$. There is no guarantee that $\delta$ is small. The real-arithmetic power comparison excludes the implementation's conservative numerical margin.

### Proposition 3. Exact early stopping

Stop negatively with the $k$th reference at least as large as the observation. Stop positively with the $(N-k)$th strictly smaller one. Exactly one boundary is reached by draw $N-1$, and every possible continuation gives the same binary answer. A partially counted fraction is not a valid Monte Carlo p-value.

Under continuous null scores the expected number of simulations is
\[
   k(H_N-H_k)+(N-k)(H_N-H_{N-k}),
\]
where $H_i$ is the harmonic sum through $i$. Under the null the total number $r$ of larger references is uniform on $0,\dots,N-1$. If $r\ge k$, the mean index of the $k$th success among $r$ uniformly placed successes is $kN/(r+1)$. Otherwise the mean index of the $(N-k)$th smaller score is $(N-k)N/(N-r)$. Averaging proves the result. The expected count is **467.13 of 3,999** at the registered setting. Positive cases can cost almost the entire budget. Storage can be constant in the number of simulations for one streaming decision, apart from the fixed forecast and projection data.

## Controlled evaluation

There were 48 fitting rosters per scenario with 1,024 **new** measurements of the complete assessment cohort for each roster. The same 432 fitted banks were authenticated. Common random numbers support paired comparisons. One independent reference sequence per fit and distinct partition was reused across assessment replicates. All errors below are percentages of 49,152 repetitions per scenario. The fit group is the uncertainty unit. The comparison is exploratory because the earlier scenarios were already known.

| Control | Fixed challenge | Rank challenge | Any false exclusion, rank | Mean draws at prohibition |
|---|---:|---:|---:|---:|
| Correct prohibition | 0.012 | 2.521 | 2.521 | 466.37 |
| Small effect | 27.561 | 72.774 | 1.147 | 3,292.74 |
| Moderate effect | 93.359 | 99.650 | 2.380 | 3,894.38 |
| Strong effect | 100 | 100 | 2.486 | 3,900 |
| Common drift, moderate | 93.359 | 99.650 | 2.380 | 3,894.38 |
| Identical drivers, correct ban | 0.006 | 2.354 | 2.354 | 457.91 |
| Distinct starts, no equality | 0 | 0 | 0 | 0 |
| Driver silent during fitting | 100 | 100 | 2.486 | 3,900 |
| Correlated null, assumption violated | 10.107 | **29.057** | **29.057** | 1,485.37 |

The moderate gain was 6.291 percentage points with paired standard error 0.423. The small-effect gain was 45.213 points with standard error 1.062. The observed 2.521% null rate is a finite simulation estimate. The theory concerns repeated data **and** independent reference draws, without conditioning on a favorable realized reference table. A fixed reproducibility seed emulates the random experiment. The simulation computed full tables and recorded the first conclusive index. These counts describe savings available in streaming use, not observed wall-clock gains in the batched study.

The common shift left every decision unchanged. The correlated null is an explicit failure case. The rank method needs the full null distribution of the contrasts. When only joint sign symmetry is defensible use the preregistered paired procedure or withhold the quantitative judgment. Do not choose a law by comparing the resulting decisions.

The exact stopping identities were checked by small exhaustive permutation tests. A sparse and a full closure agreed on the first trial for every fit. The complete rerun reproduced summary `a4428ce5ed608e6b18c232aeef0de0a83ea8810e78f41951eb4ad727dfcbc0bf`.
