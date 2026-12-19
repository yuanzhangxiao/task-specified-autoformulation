# When is the model search sufficient to question a specification?

[Follow-up experiment on computable likelihood bounds and safe fit omissions](PHASE_C_FIT_SKIPS.md)

18 December 2026 · [Report](../output/specification-search-20261218/verified/REPORT.html) · [Earlier exclusion and power analysis](PHASE_C_SPECIFICATION_DIAGNOSIS.md) · [Orion's matched comparison](PHASE_C_MATCHED_REVISIONS.md)

We can stop a search **for a particular decision** once all remaining possibilities lead to the same answer. A list of locally fitted equations alone cannot establish that every plausible explanation has been considered. This study separates numerical accuracy, posterior risk, and the probability of excluding the true mechanism.

## Two percentages from the earlier study

* **5% was an input.** We allocated 4% to a relative fit test and 1% to absolute residual tests. With two nonempty subspaces the latter received 0.5% each. If the true forecast is in the comparison and the conditional observation law is correct, the union bound gives at most 5% probability of losing that forecast in one assessment. All true statements keep at least one witness whenever that forecast survives. Repeated assessments require their own joint error control.
* **5.13% was an output.** Compare an instantaneous response with a very fast hidden response, both observed with the same Gaussian noise covariance $\Sigma$. Let $d=\|\Sigma^{-1/2}(\mu_1-\mu_0)\|$. Project the whitened data, centered at the first mean, onto the unit direction of the difference. This yields a standard normal under the first mechanism and a normal with mean $d$ and variance one under the second. The [Neyman–Pearson lemma](https://web.stanford.edu/~lmackey/stats300a/doc/stats300a-fall15-lecture13.pdf) gives the most powerful test by thresholding this coordinate. At false alarm rate $\alpha$ its detection probability is $\Phi(\Phi^{-1}(\alpha)+d)$. After deleting the switch samples we measured $d=0.01248547$, giving $\Phi(-1.644854+0.01248547)=0.051301$. The best test detects the difference just 0.13 percentage points more often than it raises a false alarm. Restoring those samples gives $d=25.812$.

The following procedure uses a separate 5% posterior decision threshold and a separate 5% likelihood test for illustration. They answer different questions. Running several tests and taking any rejection does not inherit their individual guarantees.

## What the fitted model contributes

Let $A$ be the fitting trajectories, $B$ the separate assessment trajectories, and $S$ the interpreted statements. We condition on the permitted initial observations and supplied inputs for $B$. Before using its outcomes, freeze a list of explanations $j=(M,\theta)$, their forecasts, and weights $\pi_j$ given $A,S$. An explanation includes equations, coefficients, hidden initial conditions and the observation law. An integrated parameter region can replace a point if its probability mass and likelihood integral are defined. The statement indicator $h_j$ can describe a single pathway, several simultaneous requirements, or membership in an equation family.

$$
L_j=p(B\mid j,A,S),\quad q=\sum_j\pi_j L_j,\qquad
p=P(H\mid A,S,B)=\frac{\sum_j h_j\pi_jL_j}{q}.
$$

Posterior odds equal prior odds times the ratio of the two conditional predictive densities given $H$ and its complement. This is [Bayesian model averaging](https://sites.stat.washington.edu/www/research/online/hoeting1999.pdf) applied to a statement about the fitted equations. Joint probabilities sum over compatible rows. Multiplying marginal probabilities would generally double-count shared evidence. A proposal count, an NMSE, and a probability density have different meanings.

**Posterior risk.** If issuing a review costs $C_F$ when the specification is correct and missing an error costs $C_M$, with zero loss otherwise, issue a review for $p\le\delta=C_M/(C_F+C_M)$. A 5% threshold implies a 19 to 1 loss ratio. Neither cost is inferred from this experiment. The report also gives 1% and 10%. With a correct joint model, if the rule issues a review only when $p\le\delta$, then

$$
P(H\mid\text{review})=E[p\mid\text{review}]\le\delta
$$

when reviews have positive probability. The guarantee averages over the prior and data distribution. For multiple separate challenges, use the probability that at least one challenged statement is true if that is the error to control. Rejecting a conjunction says only that at least one clause fails.

### Stop for a verdict or for all probabilities

Suppose $0\le L_j\le u_j$. For a verdict, compare the signed sum $\sum_j (h_j-\delta)\pi_j L_j$ with zero. Add exact terms as they become available. Unseen terms with $h_j=0$ can only decrease the sum and those with $h_j=1$ can only increase it. Stop if the interval lies strictly on one side of zero. The implementation withholds numerical ties.

**Result 1.** The verdict then agrees with exhaustive scoring. Among equal-cost evaluations, order candidates by decreasing $|h_j-\delta|\pi_j u_j$. At every fixed number of evaluations this order minimizes the remaining interval width. Each evaluation subtracts exactly its term's possible width. Exchanging any smaller selected width for a larger unselected one proves the result. The realized stopping time can also depend on the observed likelihoods. We make no optimality claim for unequal costs or expected time to a verdict.

For all posterior events, let $Z$ be the total evaluated joint mass and $R=\sum_{\rm unseen}\pi_j u_j$. The full posterior is a mixture of the evaluated distribution and the remaining distribution on disjoint rows. Their mixing weight on the remaining rows, exactly the total variation error of the truncated posterior, is at most $R/(Z+R)$. This bounds **every** claim simultaneously, including a claim chosen after the scan. With bound $\epsilon$, the excess conditional expected Brier loss is at most $\epsilon^2$, since $E[(a-1_H)^2\mid A,S,B]=p(1-p)+(a-p)^2$. Both scans take $O(m\log m)$ ordering time and $O(m)$ auxiliary memory for $m$ rows, plus bounding costs and up to $m$ exact evaluations.

For intervals $\ell_j\le L_j\le u_j$, write $L_H,U_H$ for sums of the corresponding lower and upper joint masses over $H$. Then

$$
\frac{L_H}{L_H+U_{\neg H}}\le p\le
\frac{U_H}{U_H+L_{\neg H}}.
$$

For independent interval constraints, opposite endpoints attain the extremes, assuming positive evidence. For uncertain labels, allow all such rows on either side in separate worst cases. A posterior mass cap $\eta$ outside the entire comparison changes the upper bound $p_U$ to $p_U+\eta(1-p_U)$. A review survives up to $\eta=(\delta-p_U)/(1-p_U)$ if $p_U\le\delta$. This is a tolerance for omissions. Estimating actual omitted mass requires additional evidence. Even if all sampled fits agree, an unbounded omitted likelihood with either label can drive the answer arbitrarily close to either endpoint.

### Protect an unusual true model

A scientist may ask for control of false exclusion even when the true coefficients are rare under the prior. We adapt the predictive likelihood ratio argument from [Wasserman, Ramdas and Balakrishnan, Universal Inference](https://arxiv.org/abs/1912.11436). This is an application of an existing principle.

Fix **one** normalized predictive density $q$ before observing assessment outcomes, for example the Bayesian mixture above. For any class or parameter cell $C$, obtain an upper bound $U_C\ge\sup_{j\in C}L_j$. Keep the cell whenever

$$
U_C\ge\alpha q_{\rm lower},\qquad 0\le q_{\rm lower}\le q.
$$

**Result 2.** For any fixed truth $j_*$ covered by the cells with correct conditional likelihood, the probability of excluding any true claim by this rule is at most $\alpha$. Indeed, exclusion of the cell containing $j_*$ implies $q(B)/L_{j_*}(B)>1/\alpha$. The expectation of this ratio under $j_*$ is at most one by integration. Apply Markov's inequality. All true claims share the same witness and density. The prior need not be correct. The same reasoning covers adaptive refinement of bounds on these same data, provided every bound is valid and $q$ stays fixed. One can use a partial sum of the original weighted predictions as a lower bound. Renormalizing arbitrary winners after inspecting $B$ breaks that argument.

This makes the search requirement asymmetric. Missing alternatives in a fixed predictive mixture can reduce detection power. Missing a possible **compliant** explanation from the upper bound can produce a false accusation. A fitted likelihood is generally a lower bound on the best achievable likelihood in a family. In particular a failed optimization cannot certify exclusion. If $U_C$ is unavailable, retain that possibility. In the study the two procedures are reported separately. A conservative policy can require both an upper posterior below $\delta$ and exclusion of every compliant cell, preserving the fixed-truth error bound. Posterior risk also remains bounded under a correct joint law.

## Algorithm for one assessment

1. Split training events, construct models on $A$, generate alternatives both satisfying and violating the typed requirements, and refit each on $A$ with the same allowance. Recompute active pathways from fitted coefficients. Record failed or unfinished searches.
2. Lock the models, any prior, observation law and comparison before scoring $B$. Retain a separate record of unsupported claims and assumptions. Check whether opposite assertions make identical predictions.
3. Bound likelihoods. For a Gaussian forecast use the squared residual on a subset of independent whitened coordinates as a lower bound on full squared error. For a parameter region use a proven prediction range. With neither, the maximum Gaussian density remains valid but may save no work.
4. Use the signed scan for the posterior decision and the common predictive density for exclusion. A compliant survivor prevents an exclusion. A missing comparison or unsettled fit calls for wider search or recovery. Indistinguishable surviving alternatives call for more informative observations. A failure of the observation law blocks a calibrated claim.
5. Preserve the incumbent. Report which changes could reverse the conclusion. An exploratory rival never silently replaces the accepted model.

A large likelihood ratio under one set of coefficients does not establish a claim about all equations in the family. Search completeness for arbitrary equations cannot be certified from a finite list alone.

## Experiments with known truth

The [joint controls](PHASE_C_JOINT_MECHANISMS.md) have 27 models, 6,000 systems, two pulse heights and 130 observations per system. Statements on direct and delayed effects flip independently with probability 0.2. In 2,079 systems at least one statement is wrong. The noise and prior match the generator here.

| Posterior review threshold | Mean full scores for decision | Wrong specifications flagged | Correct specifications flagged |
|---|---:|---:|---:|
| 1% | 1.066 | 1,823 | 1 |
| 5% | 1.060 | 1,947 | 4 |
| 10% | 1.057 | 1,987 | 9 |

All decisions matched exhaustive scoring. Two projected coordinates were evaluated for **every** row. The full forecast matrix was already computed. At 5% the predicted false fraction among reviews averaged 0.195% and the observed fraction was 4/1,951 or 0.205%. Requiring the additional likelihood check flagged 1,775 of the 2,079 errors with 2 false flags. Separately using uniform predictive weights, the likelihood check detected 1,722 with 2 false flags. These are empirical results, not tighter guarantees.

For a one percentage point bound on every probability, zero, one and two projected coordinates required respectively 26.97, 4.64 and 2.92 full scores on average. The largest observed total variation error with two coordinates was 0.008734 rounded up. Predictions span just five directions. These counts measure scoring work only. An efficient exhaustive implementation could exploit this same low rank.

### Continuous rates and a poor observation schedule

The true equation is $\dot x=k(u-x)$, $x(0)=0$, $y=x$ with $k=60$. The rival is $y=u$. We give the two explanations equal prior mass. Conditional on memory, use $P(k>K)=(0.5/K)^b$ for all $K\ge0.5$. We vary $b$ and cover **every rate** in this range, including the infinite tail, without putting a point at the true value.

For a unit pulse the memory response is $e^{-k(t-4)_+}-e^{-k(t-1)_+}$. Bound the two decreasing functions separately on each of 1,536 intervals from 0.5 to 2,048 and one final interval extending to infinity. Apply the whitening matrix to the centers and its absolute value to the radii. For whitened observations minus the direct prediction $y$, and displacement $c+e$ with $|e|\le r$ coordinatewise, the log likelihood ratio at $c$ is $y^Tc-\|c\|^2/2$. It differs from the exact ratio on the log scale by $(y-c)^Te-\|e\|^2/2$. Bound the linear part by $(|y|+|c|)^Tr$ and the quadratic part between $-\|r\|^2/2$ and zero. Integrate the bounds using the exact prior mass per interval. For the exclusion check take the maximum upper likelihood across cells. Bounds are analytical in real arithmetic. The numerical implementation pads floating point operations and is checked against exact trajectories, without formal interval arithmetic.

| Prior mass on rates above 32 | Median posterior for memory, switch samples missing | Reviews of the correct memory mechanism | Integration bounds straddle 5% |
|---:|---:|---:|---:|
| 35.36% | 27.57–27.67% | 0 | 0 |
| 12.50% | 12.69–12.79% | 0 | 0 |
| 1.56% | 2.09–2.13% | 5,465 | 63 |
| 0.024% | 0.0475–0.0492% | 5,977 | 7 |

Every row reuses the same 6,000 simulations at a **fixed** rare speed. The posterior result can be driven by a prior even after exhaustive parameter coverage. For each prior, the likelihood check retained both explanations on all 6,000 incomplete schedules. Restoring the observations at both switches excluded the direct response in all 6,000 and retained memory in all 6,000. The control supplies the interval enclosure for this one solvable equation. The likelihood and exclusion logic is independent of the equation.

## Integration with protected fitting

The new research runner reads the same five-task training archive as Orion. It uses the earlier diagnostic fit, protected incumbent, unchanged-graph refit and automatic revision. Identical equations and parameter vectors within a split share one starting model. We excluded every full-data fit. No validation or test observations were opened.

* Thirteen of twenty splits supplied fitted models. Three of the thirteen are diagnostic-only reactor fits. Three other splits lacked an eligible fit and four lacked schedule evidence. Keep the seven abstentions.
* Seventeen distinct starting models produced 116 previous variants plus 88 alternatives. For each supported graph statement the constructor can leave the graph alone, cut a dependency, remove a driver, or substitute a permitted instantaneous map. It combines non-overlapping edits, merges duplicates within a start and recomputes which pathways are active. Claims about full physical balances lie outside this vocabulary.
* Each variant had one warm start, up to 20 optimization calls, Orion's protected search and verification on two grids. The fallback on a numerical failure uses only remaining calls. The comparison preserves target domains and empirical protections, and deliberately permits structural violations to test the requirements. It clears original model-specific evidence such as offsets. Only positive and nonnegative target domains are supported by this adapter. No diagnostic fit is promoted.
* All fit choices were locked before measuring omitted-event errors in this replay. We retain both the starting point and the candidate after recovery, repeating the start if no improved point passed. This keeps the number of slots per variant fixed. The alternative weighting gives equal weight to each pattern of satisfied requirements, split among its slots. Both are sensitivity experiments. Neither estimates a physical distribution of coefficients.
* In a second calculation we allow every unfinished slot to change its claim labels and take any likelihood between zero and the Gaussian maximum at fixed slot weights. This conservative bound describes uncertainty about these slots. It does not bound every possible optimizer restart or equation outside the comparison.

| Task | Folds with a fit | Variants | Better training loss, solver confirmed | Better training loss, unfinished | Unchanged | Unresolved | Lower worst error on omitted events among the improvements |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basin | 4 | 16 | 4 | 2 | 0 | 10 | 2 |
| CSTR-easy | 4 | 32 | 2 | 25 | 5 | 0 | 19 |
| CSTR-hard | 4 | 48 | 0 | 34 | 0 | 14 | 14 |
| T2-easy | 1 | 108 | 0 | 0 | 0 | 108 | 0 |
| T2-hard | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 13 | 204 | 6 | 61 | 5 | 132 | 35 |

We charged 3,929 optimization calls, excluding verification. On T2-easy all 108 attempts reached the budget. The replayed fitting NMSE was unchanged for 96 and worse for 12. Failure to improve at this budget leaves the optimum unresolved. Of the other 24 unresolved cases, 19 improved loss while violating protections and five did not improve. Solver confirmation refers to a matching successful termination. It has no global optimality implication.

**Effect on the explanation.** For CSTR-hard fold 3, the best starting forecasts with and without the jacket feed input both scored 0.185191. A protected intermediate with the input reached 0.181380. The corresponding trial without it scored 0.193229, so the original 0.185191 remained available. At one assumed error law the input probability moved from 50% to 63.72%. In basin fold 0 the upstream input probability moved from 50% to 66.67%. One alternative that improved during fitting went from 0.003869 to 1.3992 on omitted events. Both examples illustrate how fitting can change relative evidence. The trials are unfinished.

On T2-easy, adding the other starts lowered the best error with all typed requirements from 0.137095 to 0.136532. The best without the meal-to-glucose path scored 0.136490. The best without meal input anywhere scored 0.301257. These four events do not distinguish use of administered insulin. This is a property of these forecasts on this split. It does not reverse the earlier observed response on a different intervention.

Errors here are maximum post-initial RMSE across omitted training events and targets, each normalized by its target's fitting scale. The report shows both feasible sides and every change of action as this tolerance varies. In these tables “expand family” means consider the additional starting models. They can also differ in their fitted coefficients alone. These are retrospective comparisons after seeing these training folds in prior work.

**Assessment assumptions.** Independent events and outputs, stationary exponential Gaussian covariance within each output, marginal standard deviations 0.1, 0.25 or 0.5 times fitting scales, correlation lengths 0.05 or 0.2 of each event duration, two weightings. For $m$ fixed predictions and $n$ whitened coordinates, if one is true the minimum squared residual $D$ obeys

$$
P(D\le x)\le m P(\chi_n^2\le x),\qquad
P(D\ge x)\le P(\chi_n^2\ge x).
$$

The first bound follows by a union bound because shifting a standard Gaussian away from the center of a ball cannot increase its probability inside. The second follows by considering just the true prediction. Using a 2.5% tail check on each side, every split gave a best residual **too small** for every assumed covariance. These are smooth simulator records. The illustrative noise models do not describe their discrepancy. The 156 checks include repeated priors, with overlapping data. There is no calibrated confidence statement here.

**What the pipeline can decide today.** No individual claim among the 37 comparisons warranted revision across the sensitivity settings. Two shifted by more than five percentage points from refitting in at least one setting. The largest shift from adding other starts was 0.049 percentage points. Stability across these starts alone does not imply completeness. With only the Gaussian maximum to bound unseen refits, the prior-ordered one percentage point scan needed all 204 slots in every setting. This calculation was retrospective. It saved no fits. With the first event scored for all rows, the probability scan needed 3,867 of 4,896 full scores and the verdict scan needed 2,907. We also scored all rows to verify the bounds.

**Recommendation.** Retain the current release policy. Use the diagnostic to separate a question about a specification from a request for more fitting or a more informative measurement. Next derive bounds for reusable classes such as linear readouts with fixed latent trajectories. With a whitened affine prediction $b+Xw$, the squared orthogonal residual $\|(I-P_X)(y-b)\|^2$ is a lower bound for any constrained $w$. It gives an upper likelihood without optimizing that readout. This bound must cover the allowed latent dynamics too before excluding a full ODE family. A local Jacobian does not suffice.

## Reproduction

Run from the repository with its scientific environment. Supplying only the output root to the assessment script runs the discrete controls independently of the archives. The continuous control is also independent. Use a fresh output root for a changed protocol. Repeating a command checks sealed inputs and resumes.

~~~sh
d=output/specification-search-20261218
source_dir=output/protected-rehearsal-20261217/rehearsal
matched=output/orion-matched-20261218/fit
prior=output/compensation-rehearsal-20261217/verified
python -m scripts.recovery_census --root "$d/fits" --calls 20 --workers 5 \
  --source "$source_dir" --orion "$matched" --previous "$prior"
python -m scripts.run_recovery_evidence --root "$d/verified" --fits "$d/fits" \
  --source "$source_dir" --orion "$matched" --previous "$prior"
python -m scripts.continuous_search_control --root "$d/continuous-guard"
python -m scripts.report_recovery_evidence --root "$d/verified" \
  --continuous "$d/continuous-guard"
~~~
