# Probabilistic assessment of a dynamical specification

[Results](PHASE_C_PROBABILITY_RESULTS.md) · [Run the method](PHASE_C_PROBABILITY_REPLAY.md) · [Benchmark design](PHASE_C_BENCHMARK_EXPANSION_REVIEW.md) · [Source](../scripts/probabilistic_assessment)

## Which claim is being assessed?

An **input effect** exists if changing one external input can change the noise-free output at some time, while keeping the preparation, parameters, clock and all other external histories fixed. This is a total response. Internal states can mediate it. A coefficient attached to an input is insufficient evidence because effects can cancel. If other channels are supplied as fixed histories, the question is conditional on holding them fixed. A downstream measurement should not silently be treated as an independently controlled input.

In a circuit, apply a voltage pulse in one run and no pulse in a matched control. If measured voltage differs during the pulse, that demonstrates an effect in the noise-free experiment. If it differs **after both commands agree again**, there is also evidence of memory. The circuit voltage itself can carry this memory. No particular hidden component is established.

For each ordered input–output pair define three disjoint behaviors over the allowed interventions.

| Class | Observable claim |
|---|---|
| N | No input effect. |
| C | An effect exists. At a given time it depends on the current input only, after controlling the other histories and preparation. |
| H | Some earlier input difference can have an effect when current inputs agree. An immediate effect can coexist. |

For a formal requirement whose allowed classes form $S$, report $\sum_{j\in S}p_j$ when identified by the current interface. Forbidding influence uses $p_N$, requiring influence uses $p_C+p_H$, and requiring influence through the current value alone uses $p_C$. If the wording only prohibits memory, the restriction permits N too, so its probability is $p_N+p_C$. The current CLI's `current_only` denotes the stronger reading. An unspecified influence gets a proposed addition rather than an allegation of error. Ambiguous wording retains the readings separately. The probabilities describe behavior under assumptions, not the intended meaning of a sentence. Multiplying marginal answers for overlapping pathways is invalid. A composite specification needs a joint model or an explicit multiple-testing plan.

## What is measured?

Use whole experiments A for construction and independent experiments B for assessment. The implementation assumes deterministic repeatable dynamics, a common exact observed start and hidden preparation, exact held external signals, no unrecorded run-specific forcing, and independent Gaussian errors of known common standard deviation $\sigma$ on all subsequent output measurements. The current API works with one chosen scalar output, one queried input and a common clock. Exact equality of **designs** identifies matches. It never groups trajectories by similar observed outcomes.

At each time, group runs by the other input histories through that time. Split each such group by present queried input, then by its preceding history. Orthogonal normalized differences between the first set of subgroup means form block $X$. Differences within a present-value group across different histories form $Z$. See the [weighted Helmert construction](../scripts/ordered_assessment/geometry.py). Conditional on the design, divide the output differences by $\sigma$ to get

$$ W_j \sim \mathcal N(\mu_j,I_{n_j}),\qquad j\in\{X,Z\},\quad W_X\perp W_Z. $$

N implies both means are zero and C implies $\mu_Z=0$. Neither converse is valid on finitely many schedules. In particular $X$ can include consequences of earlier input differences. It is not a direct-effect estimator. Unmatched or redundant inputs may yield no usable comparison. The reported class split is withheld when there is no history contrast. A stored external history and neighboring times within a run only furnish independent noise coordinates under the declared observation law.

## Where the fitted model enters

1. Set aside the assertion being tested. Keep independent background requirements.
2. Fit the [graph constructor](PHASE_C_CONSTRUCTED_METHOD.md) on A. Freeze candidate graphs, coefficients and their open-loop predictions for B before seeing its outcomes. The constructor uses a limited vocabulary of direct and filtered responses. This is an assessment module with its own constructor, separate from the frozen multivariate forecasting pipeline.
3. For each block project the predictions into the same matched comparisons. Keep distinct normalized predictions from C and H for $X$, and from H for $Z$. Skip negligible projections. Opposite signs on the same line represent the same direction. The prior allows coefficients of either sign.
4. Give models support beyond these directions. A different physical law can generate a significant response even if every proposed ODE fits poorly. A separate residual diagnostic reports a warning if the whole-trajectory family is inconsistent with the declared noise scale. Rejection of these fitted equations alone cannot reject a scientific claim.

A graph changes the probability through the **shape it predicts across times and interventions**. Two equal-energy observations can receive different odds if one aligns more closely with the shapes learned on A. The forecast scale is not treated as certain.

## A likelihood for each comparison block

Write $n=n_j$ and use output units for all response sizes. The reference size is

$$ d_j=\sigma \sqrt{2/n}\,\|\mu_j\|. $$

For disjoint matched pairs this equals the RMS of the true pair differences. For larger matched groups this is an orthogonal contrast scale, generally different from averaging every possible pair. Call the response material on these schedules if the maximum over available blocks exceeds a scientific threshold $\delta$ fixed before the assessment. The experiment uses half a measurement SD as a reproducible convention, not a universal scientific threshold.

When the class permits a response in a block, it can still be zero on these interventions with prior probability $s$. Otherwise choose a normal prior on a subspace with projector $P$ of rank $k$. The primary mixture splits mass equally between $P=I$ and the distinct fitted directions $P=vv^\top$, with equal weight per direction. If no direction exists, use only $I$. With prior response scale $b$, choose $a$ uniformly from $b(1/8,1/2,1,2,8)$. Set

$$ \mu\mid P,a\sim\mathcal N(0,vP),\qquad v=\frac{n(a/\sigma)^2}{2k},\qquad \rho=\frac{v}{1+v}. $$

Thus $\mathbb E[d^2\mid P,a]=a^2$ regardless of dimension. Integrating over $\mu$ gives covariance $I+vP$. Its determinant is $(1+v)^k$ and its inverse is $I-\rho P$. The likelihood ratio to a zero mean is

$$ L(P,a)=(1+v)^{-k/2}\exp\!\left(\tfrac12\rho\|PW\|^2\right). $$

Average these ratios using the mixture weights and a ratio of one for the silent component. Call the result $B_j$. A missing block contributes one. Given prior masses $\pi_N,\pi_C,\pi_H$ the posterior is

$$ (p_N,p_C,p_H)\propto (\pi_N,\ \pi_C B_X,\ \pi_H B_X B_Z). $$

This factorization assumes independent active block means conditional on class and design. It describes a distribution of observable responses. It does not integrate over all possible ODE structures or uniquely identify a hidden state. The underlying science may couple the two blocks more strongly.

### Probability that the response matters

Conditionally, $\mu\mid W,P,a\sim\mathcal N(\rho PW,\rho P)$. Divide $\|\mu\|^2$ by $\rho$ to obtain a noncentral chi-square variable with $k$ degrees of freedom and noncentrality $\rho\|PW\|^2$. Compute its upper tail at $n(\delta/\sigma)^2/(2\rho)$. Average using **posterior** component weights proportional to prior weight times $L$, with zero tail for silence. If $t_j$ denotes this probability conditional on an active block, the probabilities on B are

$$
P(d_Z>\delta)=p_Ht_Z,\qquad
P(\max_j d_j>\delta)=(p_C+p_H)t_X+(1-t_X)p_Ht_Z.
$$

For a missing block set the corresponding tail to zero in the maximum and suppress that block’s own estimate. Report no size if both are absent. A weak B intervention may have negligible response even when training has clearly revealed an effect.

The independent-panel estimator also reports extrema over prior scales $b/4,b,4b$, silence $0,0.1,0.25$, directional fraction zero or half and independent multiplicative weights $[1/2,2]$ on each class. With other assumptions fixed each probability is a ratio of linear forms in those weights, monotone or constant in each coordinate. The eight vertices suffice. These are sensitivity ranges over the stated assumptions. They are not confidence intervals for the mechanism. The registered CLI currently gives a single working prior.

## Three decision procedures

**Question chosen with access to A.** Fix the question, graphs and analysis before B. Use only B for the probabilities above and the [ordered reference test](PHASE_C_ORDERED_THEORY.md) for exclusions. A direction learned on A is never evaluated as independent evidence on A.

**Registered likelihood.** If the query, design and prior precede both response panels, use a direction-free mixture for A and the conditional graph-informed mixture for B. Multiply the ratios in each block, $X=B_{X,A}B_{X,B\mid A}$ and $Z=B_{Z,A}B_{Z,B\mid A}$, before updating class probabilities. Conditional predictions for B can use all of A. The coherent working model specifies the A contrast law and the conditional B law given A. It assumes silent components and effect sizes on repeated panels can vary independently given class and the inputs to that law. This can overstate evidence against an inactive mechanism if both experiments systematically miss the same operating conditions.

For a registered claim use

$$ E_N=X\frac{\pi_C+\pi_H Z}{\pi_C+\pi_H},\qquad E_Z=Z. $$

Under N the likelihood ratios for the B blocks have conditional mean one given A, individually and in product. The same is true on A before fitting. Iterated expectation gives $\mathbb E_N E_N=1$. Under C, $\mathbb E_C E_Z=1$ regardless of the nuisance mean in the first block. At the zero-probability or numerical abstention boundary, dropping a rejection only makes the test more conservative. Thus a cutoff $1/\alpha$ controls each corresponding null by Markov’s inequality. This is the [e-value principle](https://doi.org/10.1093/jrsssb/qkae066). The guarantee needs a correct null law but allows badly chosen alternatives. Alternative quality matters for power. A large posterior alone need not meet the likelihood cutoff.

**Registered rank reservation.** Retain the same posterior. Reserve the smallest nonzero share of each reference test’s capacity for the corresponding e-value. The [rank reservation proof](PHASE_C_RESERVE_PLAN.md) bounds the two routes together, including when their results are dependent. For the current grid, keep earlier influence decisions at rank $\le3999$ out of 160,000 or allow $E_N\ge160000$. Keep earlier history decisions at rank $\le9$ out of 400 or allow $E_Z\ge400$. If a B comparison is unavailable, the corresponding e-test can spend the entire budget. If A has no information for a question, use only the B rank rule. The availability check uses inputs alone.

In all three cases, test N first and allow a history conclusion only after N is rejected. Under N any wrong exclusion requires the first rejection. Under C any wrong exclusion requires the second. Under H the true class is retained. Hence for **one fixed question and procedure** the chance of any wrong exclusion is at most $\alpha$ (0.025 here), with the observation and reference-randomization assumptions above. Never take the most decisive answer across methods. Multiple questions, repeated examinations of B or multiple outputs need a separate error budget. This is a sampling guarantee, not the probability that a particular decision is correct.

## Size intervals independent of the prior

Since $\|W_j\|^2\sim\chi^2_{n_j}(\lambda_j)$ with $\lambda_j=\|\mu_j\|^2$, invert the two tails of the noncentral chi-square CDF in $\lambda_j$ and transform the endpoints to output units. This uses the standard [noncentrality parameter interval inversion](https://cran.r-project.org/web/packages/MBESS/MBESS.pdf#page=46). Clip empty negative endpoints at zero and return an unbounded interval rather than narrow limits on numerical failure. Divide a total 5% error budget across available blocks. The union bound gives simultaneous coverage of at least 95%, conditional on the design. Taking the maximum of lower and upper endpoints gives an interval for the largest available block. This guarantee is separate from the 2.5% exclusion rule. An upper endpoint below the threshold applies only to these schedules.

## Performance and limits

Under the working generative law, posterior probabilities are calibrated in expectation by iterated conditioning. If $Y$ is the class indicator vector and $p$ is its actual conditional mean, then $\mathbb E[\|q-Y\|^2-\|p-Y\|^2\mid\text{data}]=\|q-p\|^2$. This explains the [quadratic probability score](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). The guarantee is conditional on the law. Empirical calibration on a different population is a testable question.

If all three classes have the same observation law and equal mass, the best expected three-class Brier score is $2/3$ and classification accuracy cannot exceed $1/3$. More generally a [known Gaussian shift](PHASE_C_ORDERED_THEORY.md#design-limit-independent-of-the-fitted-family) gives an upper bound on power for the matched comparisons. A silent or confounded signal may require a new experiment. Absence of evidence cannot be converted into evidence of universal absence by a fitted graph.

Once the graphs are available, computing projections of $J$ predictions on $n$ contrast coordinates costs $O(nJ)$ after projection to this basis. Removing collinear predictions by pairwise comparison costs at most $O(nJ^2)$. Likelihood integration needs $O(K(J+1))$ scalar component evaluations for $K$ prior scales per block. No extra ODE fits are required for the registered evidence or the rank reservation. Reference ranking and graph construction retain their own costs.
