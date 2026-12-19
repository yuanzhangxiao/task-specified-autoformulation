# How informative is a proposed experiment for a graph claim?

19 December 2026 · [Methods](PHASE_C_GRAPH_CONDITIONAL.md) · [Design registration](PHASE_C_DESIGN_RISK_PROTOCOL.md) · [Reporting study](PHASE_C_ORION_REPORT_TRANSFER.md) · [Unit audit](PHASE_C_ORION_UNIT_CONVERSION_AUDIT.md)

There are three distinct quantities. **Prior to a measurement**, we can bound the expected loss of a statement probability under a fitted family. **After measurement**, we can bound how far that probability may move under relabelings that preserve forecasts. **Outside that family**, observationally identical systems can impose an irreducible limit on confidence. Each answer must identify its assumptions.

## 1. Bayes risk before observing a trajectory

Use the named bank fitted on $A$. Fix the label $H_j\in\{0,1\}$ of a complete scientific statement on each graph. For design $e$ let $f_j$ be the whitened predicted trajectory, including all outputs. Assume $Y\mid j,e\sim N(f_j,I)$ with prior $w_j$ and no unlabeled reserve for this calculation. Require a positive prior mass $\pi_0,\pi_1$ on each label. Let
\[
 g_b(y)=\sum_{H_j=b}w_j\phi(y-f_j),\qquad p(y)=g_1/(g_0+g_1).
\]
This uses the **equations and coefficients**. Two designs with the same graph labels can have vastly different separation. The Brier score of a reported probability $a$ is $(a-H)^2$. Since its conditional expectation is $p(1-p)+(a-p)^2$, the posterior mean is optimal, and its pre-observation risk is
\[
 R_e=\int h(g_0,g_1)\,dy,\quad h(x,y)=xy/(x+y),\quad
 R_e=\pi_0\pi_1-\mathrm{Var}\{p(Y)\}.
\]
Use $h(0,0)=0$. The expected gain is the variance of the posterior. This identity follows by expanding the law of total variance for $H$. It needs neither an abstention price nor a relative penalty for a missed scientific mechanism.

### Proposition 1. Pairwise bounds in any output dimension

For standard Gaussian densities with means distance $d$ apart let $I(a,b,d)=\int h(a\phi_i,b\phi_j)$. Then
\[
 I(a,b,d)=\frac{\sqrt{ab}}{2}e^{-d^2/8}
 \mathbb E_{Z\sim N(0,1)}\operatorname{sech}\{(\log(a/b)+dZ)/2\}.
\]
Use $h(x,y)=\sqrt{xy}/[2\cosh(\frac12\log(x/y))]$. The geometric mean of the Gaussian densities equals a Gaussian at the midpoint times $e^{-d^2/8}$. Project onto the line joining the means to get the formula. Jensen applied to the reciprocal of the hyperbolic cosine and its Gaussian expectation gives
\[
 h(a,b)e^{-d^2/4}\le I(a,b,d)\le
 \min\left(h(a,b),\frac{\sqrt{ab}}2 e^{-d^2/8}\right).
\]
The cap $h(a,b)$ follows by concavity and homogeneity. At zero separation the integral equals this cap. For a single pair the one-dimensional calculation is exact irrespective of trajectory length.

After merging identical predictions within each label, write $i$ for the negative side, $j$ for the positive side and $d_{ij}=\|f_i-f_j\|_2$. For any nonnegative coupling $T$ with row masses $w_i/\pi_0$ and column masses $w_j/\pi_1$,
\[
 \max_T\sum_{ij}T_{ij}I(\pi_0,\pi_1,d_{ij})
 \ \le R_e\le\
 \min\left(\pi_0\pi_1,\sum_{ij}I(w_i,w_j,d_{ij})\right).
\]

*Proof.* The Hessian quadratic form of $h$ on an increment $(s,t)$ is $-2(ys-xt)^2/(x+y)^3$. Thus $h$ is concave. The weighted combination of pairs $(\pi_0\phi_i,\pi_1\phi_j)$ with weights $T_{ij}$ gives exactly $(g_0,g_1)$. Jensen and integration give the lower bound. Holding either argument fixed, the function is concave, increasing and zero at zero in the remaining argument, hence subadditive. Apply subadditivity separately to the two sums to get the upper bound. The other upper bound follows from total variance. $\square$

The [implementation](../scripts/graph_release/risk.py) takes interval extrema on a one-dimensional normal grid over $[-8,8]$ with a conservative tail term. On a mesh of width $\Delta$, the difference between upper and lower kernel values within a cell is at most $d\Delta/2$ by differentiating. Thus integration error can be made arbitrarily small by expanding the domain and refining the mesh. The gap between coupling and subadditivity bounds may persist for more than one forecast on either side. A small linear program chooses the coupling. Any feasible subcoupling gives a lower bound since omitted mass can be completed nonnegatively. The program trims small row and column excesses and keeps the independent plan as a fallback. These are real-arithmetic theorems with numerical quadrature and LP implementations.

The minimum cross-label distance also gives a worst-case limit. Even with just the closest opposing pair and equal prior, the optimal error probability is $\Phi(-d_{\min}/2)$ by projecting onto the line of the means. The worst misclassification probability for the full roster cannot be smaller. A fitted model with a high predicted effect does not help distinguish the cause if a competing model can reproduce it.

### Proposition 2. A design rule with a finite simulation budget

Let there be $K$ candidate event designs of equal cost. Use the bounds as intervals $[L_e,U_e]$. Choose $b=\arg\min_e U_e$. The regret relative to the best design is at most
\[
  \max\big(0,U_b-\min_{e\ne b}L_e\big).
\]
If more precision is needed, draw independent replicated observations from each surviving mixture and average $p(1-p)\in[0,1/4]$. For $J$ scheduled sample counts $n$, intersect the running intervals with the empirical mean plus or minus
\[
 \frac14\sqrt{\frac{\log(2KJ/\delta)}{2n}}.
\]
By Hoeffding's inequality and a union bound over the preassigned counts, the intervals cover simultaneously with probability at least $1-\delta$ under the assumed mixture. One can imagine generating every stream in advance. Skipping designs whose lower bounds exceed the best upper bound cannot remove a minimizer on that event. Return a tolerance certificate when the gap is at most $\epsilon$, the remaining gap on budget exhaustion, and no choice if numerical intervals become inconsistent. This controls Monte Carlo error per roster. It cannot correct wrong physical assumptions. With $m$ forecast coordinates, $J_0,J_1$ distinct means and $L$ integration bins, the initial pair computations cost $O(J_0J_1(m+L))$ plus one transport LP per design.

### What if the fitted mixture is wrong?

Let $P$ denote the real joint law of the truth label and the observations, $Q$ the working law and $p,q$ their respective conditional probabilities. The excess Brier risk of using $q$ under $P$ is $\mathbb E_P(p-q)^2$. It is at most $\tfrac12\mathrm{KL}(P\|Q)$. Indeed the binary conditional KL is at least $2(p-q)^2$ by its second derivative in $p$, and the chain rule adds nonnegative marginal KL. With paired components and the same prior and labels, exposing the component index can only increase KL, giving an upper bound of $\tfrac14\sum_j w_j\|\mu_j-f_j\|^2$ on excess risk for true unit-noise means $\mu_j$. This becomes uninformative when a truth class has no representation.

More generally for fixed policies with losses in $[0,1]$, replacing $Q_e$ by $P_e$ changes expected loss by at most $\mathrm{TV}(P_e,Q_e)$. Thus an $\epsilon$-optimal policy choice under the working law incurs at most $\epsilon+2\sup_e\mathrm{TV}(P_e,Q_e)$ regret against the same policies under the new law. The discrepancy is unknown here. The following experiment measures its practical consequences.

## 2. What actually happened

[Design code](../scripts/graph_release/design.py) · [Independent evaluation streams](../scripts/graph_release/design_study.py). The elective question was which **one** of 12 known intervention schedules to measure. It did not change the observations used to fit, test claims or choose deployment models. Of 432 frozen rosters, 61 lacked one side of the comparison. All 371 two-sided rosters reached the 0.01 conditional gap with the stated per-roster 0.99 Monte Carlo coverage. The largest computed gap was 0.009957 and the mean was 0.007235. For 62 rosters the analytic bounds alone sufficed. Mean simulation work was 128,346 draws per roster out of 196,608 possible.

| New outcomes, 371 comparisons | Chosen event | One uniformly chosen event | All 12 events |
|---|---:|---:|---:|
| Fitted mixture, 4,096 draws per roster | 0.117018 | 0.128501 | 0.045713 |
| Original generating scenarios, 1,024 new draws per roster | 0.252977 | 0.240177 | 0.166612 |

Lower scores are better. Under the fitted distribution the choice improved mean Brier loss by 0.011483. Under the generating scenarios it **worsened** mean loss by 0.012800. Identical drivers were especially misleading (0.72889 versus 0.54228). Under common drift the chosen schedule helped (0.24377 versus 0.38351). This design study intentionally retains the fragile named forecasts to measure the limitation. The frozen workflow never uses this calculation to discard available observations. The independent guard is essential.

## 3. What can be said after measurement?

Let $r_j$ denote the posterior mass of named model $j$ in the extended mixture and $r_*$ the total reserve mass. For any pair of identical supplied signals with the same role, consider substituting their roles in the equation under the assumption of compatible units. For every named candidate, determine the minimum and maximum truth value $l_j,u_j$ of the **whole** label over its substitutions. Then
\[
 L=\sum_jr_jl_j,\qquad U=r_*+\sum_jr_ju_j.
\]
These endpoints are attainable when each component may be relabeled independently without changing its predicted values or weight, and the reserve is unrestricted. Dependency between clauses inside one component is preserved. The [code](../scripts/graph_release/aliases.py) bounds assignment work at 4,096 choices per component. Unresolved components contribute their full interval. Restricting substitutions, priors, or imposing equal labels across components can change sharpness.

For a point forecast $a$ of a truth probability known only to be in $[L,U]$, worst-case **excess** Brier loss against an oracle knowing that probability is $\max\{(a-L)^2,(a-U)^2\}$. Equalizing the endpoint losses gives $a=(L+U)/2$ and regret $(U-L)^2/4$. This is a conservative decision under uncertainty, not a new posterior. For an uninformative $[0,1]$, the decision is $1/2$.

### Theorem 3. Observationally indistinguishable mechanisms

Suppose a driver $x$ is exactly affine in other available inputs $w$ on every observed history, $x=a+b^\top w$. Assume compatible interpolation and initialization and a model class admitting the following additions. Start with a mechanism not using $x$. In a second mechanism add $\gamma(x-a-b^\top w)$ with $\gamma\ne0$ to an output derivative, with all other laws and initializations unchanged. On these designs the two experiments have the same response law. They disagree about the presence of an effect under independent interventions. A constant or always silent input is a special case.

When two worlds have identical observations and opposite labels, every rule has worst-case expected Brier loss at least $1/4$. Indeed their average loss is $1/4+\mathbb E(a-1/2)^2$. The constant one half attains the lower bound. More repetitions of the same design cannot identify this mechanism. A rank-deficient linear design is a sufficient example. Nonlinear transformations and incomplete observations can also produce equivalent models.

The [disclosure rule](../scripts/graph_release/disclosure.py) therefore withholds a scientific point probability if one label is missing or an implicated source is exactly dependent within its role. This is conservative for a compound statement that could be resolved despite redundancy. Under sign symmetry alone, report the test and leave the Gaussian posterior blank. The original bank and likelihood calculations remain inspectable for diagnosis.

In [32 independent-evaluator packets](PHASE_C_ORION_REPORT_TRANSFER.md), including 12 pairs with identical public bytes and opposite truth, guarded midpoint Brier loss on all cases fell from 0.312856 to 0.219106. Point probability coverage fell from 24/32 to 6/32. The six shared probabilities were unchanged (Brier 0.001897). The improvement came from withdrawing unjustified certainty. A midpoint score and a selective score must be reported with their different denominators.

## 4. Unit conversion and near-identical designs

A physical affine relation can be lost when a decimal conversion is stored in binary. The [reporting extension](../scripts/graph_release/precision.py) measures the smallest relative Euclidean change **to a single signal** that makes the design dependent. Flatten each time-varying signal within a role and represent fixed covariates once per event. For nonzero column $x_j$ let
\[
 D_j^2=\min_b\|x_j-X_{-j}b\|^2/\|x_j\|^2,
\]
where $X$ includes an intercept. Define $D_j=0$ for a zero column. Withhold the named probability when $D_j\le2^{-48}$, giving the reason `rounding_sensitive_design` if exact affine dependence had not already triggered the check. This threshold represents reporting sensitivity at about 16 binary64 machine epsilons. It is a declared policy choice. Instruments can have much larger uncertainty. No design tolerance changes the observed outcome, the likelihood, any challenge to the specification, or a forecast.

**Calculation and guarantee.** Scale each column by an integer power of two to represent all its entries exactly as integers. This leaves $D_j$ unchanged. Compute $G=X^\top X$. If a null vector of $G$ has nonzero entry $j$, then $D_j=0$. Otherwise solve $Gv=e_j$ by exact rational elimination. The vector $v/v_j$ minimizes the quadratic form with coefficient $j$ fixed to one, since its gradient is parallel to $e_j$. All solutions have the same $v_j$. Thus $D_j^2=1/(v_jG_{jj})$. Row reduction of $[G\mid I]$ suffices for every signal even with redundant columns. Cost for $p$ columns and $n$ readings is $O(np^2+p^3)$ arithmetic operations. Exact integer bit lengths affect real cost. Only the final displayed distance is rounded.

For true $x_j=\sum_l b_lx_l$ including the intercept, suppose each stored column has relative norm error at most $u<1$. Plug its true coefficients into the perturbed least-squares problem. By triangle and reverse triangle inequalities,
\[
 D_j^{\rm stored}\le
 \frac{u}{1-u}\left(1+\frac{\sum_l |b_l|\,\|x_l\|}{\|x_j\|}\right).
\]
This supplies a sufficient condition for the warning. Severe cancellation, a shifted origin and different input roles can defeat this particular check. A warning is evidence of sensitivity and cannot certify a physical equivalence. The absence of a warning cannot establish practical identifiability.

[Registered numerical check](PHASE_C_GRAPH_PRECISION_PROTOCOL.md) with 64 designs and random units spanning 24 orders of magnitude found 192/192 linked columns, 256/256 in the variant including an exact duplicate, and all 64 near-constant columns. The exact detector alone identified 0/192, 128/256 and 0/64 respectively. Neither rule flagged any of 192 deliberately resolved columns or 256 independent ones. A direct floating-point least-squares cross-check lost a nearly constant direction (maximum discrepancy 0.05864). Translating before rescaling reduced the discrepancy across resolved columns to at most $4.45\times10^{-16}$.

[Independent audit](PHASE_C_ORION_UNIT_CONVERSION_AUDIT.md) of 20 variants confirmed all 40 squared distances with a separate calculation. It withheld the 10 linked or one-ULP comparisons, left 10 resolved comparisons available, and preserved all 480 replayed training trajectories. An offset in a resolved case still moved a conditional probability from 0.86144 to 0.63092. Fixing that would require an equivariant fitting family and prior. Preserve the forecast and report this limitation. No earlier scored panel was regraded with this new check.

```bash
export PYTHONPATH=src:.
python -m scripts.graph_release.precision_study --root output/graph-freeze-20261219/precision-crosscheck
```

The [design protocol](PHASE_C_DESIGN_RISK_PROTOCOL.md) gives the separate command to reproduce the event-selection study.
