# What observations can establish about a pathway

[Study design](PHASE_C_PATHWAY_PLAN.md) · [Results and replay instructions](PHASE_C_PATHWAY_RESULTS.md) · [Implementation](../scripts/pathway_assessment)

**A scientific requirement should get two answers.** Does the proposed model implement it? Could an alternative that violates it reproduce these observations? A graph inspection addresses the first question. The second requires a comparison. For example, administered insulin is an external signal, plasma insulin is an observed state, and assigning part of glucose loss to insulin is an internal mechanism. Evidence for one of these statements can leave the others open.

This is a separate development analysis. It reads training data, existing formal interpretations and frozen model records. It makes no changes to the forecasting pipeline.

## 1. What counts as the specification

Let $C_j(g)$ denote a scientific condition on a candidate $g$. Its parameters, readout, initialization and observation model matter when they affect the condition. A specification with $J$ requirements is

$$
S(g)=\bigwedge_{j=1}^J C_j(g).
$$

Alternatives within a requirement are allowed. For example, requiring an external input to reach **at least one** target leaves its destination open. Prohibiting its use requires all relevant routes to be absent. A hypothesis about a particular physical loss is stronger than reachability of the measured stock.

[The compiler](../scripts/pathway_assessment/specification.py) preserves input-use policies, exclusions and every mechanism in the public formal task. Graph-only requirements can be evaluated from active dependency facts. For a richer hypothesis, such as a regulated loss, a missing necessary path can disqualify it. A present path leaves the hypothesis open until its meaning is independently verified in that model. Structural, conservative dependency lists show **possible** transmissions. A zero coefficient or exact cancellation can prevent an effect even when a path is drawn.

Measurement units, causal access, initialization, the input interpolant and the noise model are conditions of the analysis. Other scientific assertions can be added as named truth columns. Ambiguous interpretations must be specified as alternatives or left unassessed. A probability for the scientific conjunction is conditional on the chosen interpretation. It does not measure whether a language model understood every sentence.

## 2. Evidence that does not require a complete equation library

### A reversal can require a distinct dynamic state

Compare two experiments with identical effective initial preparation, fixed quantities, clocks and deterministic dynamics. All input and auxiliary histories match except a set $A$ that varies before a common interval. Throughout that interval **all** supplied signals agree. For known piecewise-linear controls, equality at every consecutive knot suffices. Agreement at two isolated times does not suffice.

Suppose a scalar target $y$ reverses its ordering between the two experiments in the common interval. Assume an explicit continuous ODE with unique forward solutions, single-valued algebraic readouts, no resets and all memory represented by states. Then

$$
\exists u\in A,\quad \exists z\ne y\text{ dynamic},\qquad
u\leadsto z\leadsto y .
$$

**Proof.** Suppose no such $z$ exists. Every other dynamic ancestor of $y$ is unaffected by the earlier changes. Its upstream subsystem has identical preparation and forcing. An algebraic $y$ would agree throughout the interval. A differential $y$ would follow a common scalar equation $\dot y=f(t,y)$, after substitution of common upstream values. A strict reversal requires two solutions to meet and later separate. This contradicts [forward uniqueness](https://mathbooks.unl.edu/DifferentialEquations/firstlook06.html).

The graph claim allows a directed walk, including feedback that revisits $y$. Another measured target can be $z$. A nonlinear readout of a single hidden state can also reverse order. In that case the hidden state counts as a dynamic node distinct from the readout. Neither extra latent dimension nor a unique mediator follows. A time shift, unmodeled history, event-dependent parameters or a private initial value can invalidate the argument.

For observed differences $d_t$, models lacking such a walk must miss at least one of the two trajectories by at least

$$
r_*=\tfrac12\max(0,\min(\max_t d_t,-\min_t d_t)).
$$

One must remove either all positive or all negative differences, and moving both observations by at most $r$ changes the gap by at most $2r$. This coefficient-free bound is useful before fitting. It is exact for the relaxed ordering constraint. The ODE can impose additional restrictions.

[The implementation](../scripts/pathway_assessment/crossing.py) splits separated intervals, compares strict margins using the binary input values and reports the strongest witness per disjunction. It also retains the [earlier equality checks](../scripts/graph_release/contrasts.py) for dependence and history. Failure to observe a crossing has no converse implication.

### A specified pathway can be tested under stronger designs

If the experiment changes **only** a chosen regulator and later sets it to the same value across otherwise matched experiments, a persistent difference in an algebraic loss requires a dynamic intermediary. A differential downstream state can itself retain a difference, so this argument would fail there. If a set of other nodes was held at identical histories by design, a surviving effect requires some path around that set. This can challenge exclusive mediation, even if another effect really does go through the proposed mediator.

The [paired comparison](../scripts/pathway_assessment/witness.py) requires the design assumptions to be declared independently of the noisy measurements. It never infers an intervention from coincident measured values. For independent Gaussian readings of known variance, the sum of squared differences divided by their respective difference variances has a central chi-squared distribution under the forced equality. The synthetic experiment allocates half its separate error budget to each of two prespecified comparisons.

### Simultaneous evidence, including joint contradictions

A matched difference can force a disjunction, for example $\{u\to y,v\to y\}$ if both inputs changed. If a specification prohibits both routes, the specification can be challenged while each prohibition individually remains open. The routine checks the **union** of prohibitions against each forced disjunction. To support a requirement without assuming its companions, a witness must imply that requirement on its own. This is a sufficient logical test. Other graph interactions may supply further implications.

Under exact inputs and initial values and known centered Gaussian marginal errors, let $N$ count **all** inspected post-start target readings. Use the simultaneous radii

$$
r_i=\sigma_i\,\Phi^{-1}(1-\alpha/(2N)).
$$

The union bound covers every true reading simultaneously with probability at least $1-\alpha$, even with correlated measurement errors. On that event, every forced equality violation and robust reversal that survives these radii is valid. This is one guarantee over all inspected pairs, times, implications and the joint decision in a panel. A contradiction with identical complete designs raises an assumption warning. The [calibrated entry point](../scripts/pathway_assessment/specification.py) requires externally justified scales. The training audit instead records how much error would erase a witness.

### A sharp bound for any sufficiently regular static law

Suppose the measured scalar response $y_i$ is to equal $f(x_i)$, with exactly known current arguments $x_i$ and error allowance $r_i$. For a prescribed sensitivity $L$, impose $|f(x)-f(x')|\le Ld(x,x')$. The smallest extra uniform error that permits **any** such law is

$$
e_*(L)=\frac12\max_{i,j}
\bigl(|y_i-y_j|-r_i-r_j-Ld(x_i,x_j)\bigr)_+ .
$$

The triangle inequality gives necessity. Sufficiency follows by constructing

$$
f(x)=\min_j\{y_j+r_j+e_*(L)+Ld(x,x_j)\}.
$$

Each term has sensitivity at most $L$. At $x_i$, the $i$th term gives the upper bound and the pair inequalities give the lower bound for every term. This uses a [classical Lipschitz extension construction](https://mathworld.wolfram.com/LipschitzExtensionProblem.html). The [numerical check](../scripts/pathway_assessment/regularity.py) agrees with an independent linear program on small controls.

The inverse calculation asks how sensitive the best static law must be at a specified worst error. With zero $r_i$ and nonzero distances, maximize $(|y_i-y_j|-2e)_+/d(x_i,x_j)$. At identical arguments a difference greater than $2e$ rules out every finite $L$. The training diagnostic uses the largest absolute standardized feature difference as $d$. The scale and norm matter. It reports the curve instead of declaring a universal $L$. The direct algorithm costs $O(n^2(p+k))$ for $n$ observations, $p$ arguments and $k$ thresholds. It uses blocks instead of storing all pairs.

A simultaneous band on $y$ also covers this entire curve if the features are exact. Noisy covariates need their own uncertainty analysis. Results using measured endogenous arguments or fitted filters are conditional diagnostics.

## 3. One posterior for the whole specification

Freeze competing structures and prior weights before seeing the assessment measurements. One may propose and fit on data $A$ and calculate predictive evidence on independent data $B$, conditional on $A$. Preserve all dependencies in the predictive distribution. A fitted point prediction that ignores estimation error can give a misleading posterior. If the specification was enforced during search, generate violating alternatives as well. An assessment cannot learn what was stipulated of every candidate.

Stack each measurement once across all events, targets and times. With known whitening, the implemented family is

$$
Y=\mu_g+X_g b_g+\epsilon,\qquad
b_g\sim N(0,I),\quad\epsilon\sim N(0,I),\qquad b_g\perp\epsilon.
$$

Each column of $X_g$ shares one coefficient wherever it is used. A nonzero prior mean and covariance can be absorbed into $\mu_g,X_g$. Zero columns of parameters give a fixed forecast, including a nonlinear ODE evaluated at fixed parameters. A nonlinear parameter integral needs its own justified approximation or a prespecified discrete mixture.

$$
w_g =
\frac{\pi_g\,\mathcal N(Y\,;\,\mu_g,I+X_gX_g^\top)}
{\sum_h\pi_h\,\mathcal N(Y\,;\,\mu_h,I+X_hX_h^\top)} ,
\qquad
P(S\mid Y)=\sum_g w_g\prod_j\mathbf 1\{C_j(g)\}.
$$

The product is **inside** the sum. Multiplying separately computed marginal probabilities would discard dependence. The [reporting code](../scripts/pathway_assessment/questions.py) also groups posterior mass by the set of failed clauses. If the panel supports the whole specification, this still does not imply a unique model. If no joint likelihood is available, unrelated clause scores cannot be combined this way.

### Indistinguishable rival mechanisms

Group alternatives with the same mean and the same $X_gX_g^\top$. Within group $B$, Bayes' rule preserves the prior odds. Write $W_B=\sum_{g\in B}w_g$. When the split inside each group is unspecified, the sharp endpoints at fixed group masses are

$$
P_-=\sum_{B:\ \forall g\in B,\ S(g)}W_B,\qquad
P_+=\sum_{B:\ \exists g\in B,\ S(g)}W_B .
$$

The extrema follow by assigning each group's mass to an available negative or positive answer. With strictly positive priors they are limiting endpoints. The range is **prior sensitivity**. It is not a frequentist confidence interval and does not cover omitted graphs or changes to the total group priors. A graph with an unassessed clause may contribute to the upper endpoint but cannot guarantee a positive answer. An already false clause still refutes the conjunction. Unknown-label bounds are conservative if possible completions are coupled.

The [completion check](../scripts/pathway_assessment/completion.py) crosses explicitly interchangeable choices with all declared independent contexts, including optional terms, and recompiles the models. It refuses partial enumeration above the declared budget. For axis sizes $n_k$, it requires $\prod_k n_k$ compilations. A matched alternative must remain available when an unrelated term is added. If every satisfying prediction has an observationally identical violating rival, then $P_-=0$. With equal tested nuisance spaces such rivals also survive or fail the common confidence check together. This is a test of coverage within the supplied axes. It cannot discover every possible missing rival.

## 4. A separate guarantee for decisive statements

For calibrated analysis let $V_g$ be a fixed linear space containing all allowed coefficient deviations, possibly larger than the prior loading space. Let $V$ span all $V_g$ and all offsets $\mu_g-\mu_0$. Denote orthogonal projectors by $P_g,P$, and dimensions by $k_g,k$. For a true represented graph with a mean in $\mu_g+V_g$,

$$
T_0=\|(I-P)(Y-\mu_0)\|^2\sim\chi^2_{n-k},\qquad
T_g=\|(P-P_g)(Y-\mu_g)\|^2\sim\chi^2_{k-k_g}.
$$

Both projected means vanish. In orthonormal coordinates these are squared lengths of disjoint blocks of standard Gaussian noise. See [normal linear model projections](https://stat151a.berkeley.edu/spring-2024/lectures/Lecture12.html). A zero-dimensional block never rejects. For a rival at distance $\delta$ from the tested affine space within $V$, the second distribution becomes noncentral with parameter $\delta^2$. This gives the [implemented exclusion power](../scripts/pathway_assessment/inference.py).

Use upper-tail level $\alpha/2$ for each block. Keep a graph when both pass. If none survives, reconsider the family, noise model, inputs or fit and withhold the headline probability. Otherwise support a statement only when all survivors entail it and challenge it only when every survivor violates it. Mixed answers remain unresolved. Obligations shared by every proposed structure are flagged as assumptions. The posterior uses all prior masses without filtering them through the confidence test a second time.

**Guarantee.** If at least one registered alternative represents both the true mean and its correct joint labels, the chance of *any* false decisive statement in this one assessment is at most $\alpha$. A wrong decisive statement requires that particular true alternative to be excluded. The two error allocations bound this probability. No further factor for the number of clauses is needed. The result does not bound errors after choosing a different family based on the same data, after repeated assessments, or when every physically correct explanation was omitted.

The posterior needs the coefficient prior for its interpretation. The confidence guarantee instead allows fixed coefficients anywhere in the tested space, under the stated Gaussian assumptions. Both require correct whitening. The projection argument is exact in real arithmetic. [Numerical safeguards](../scripts/pathway_assessment/geometry.py) compare predictive covariances using exact binary-value arithmetic, recover independent directions under cancellation and reject unreliable projections. They do not repair an inaccurate ODE solution.

## 5. Suggested use

1. Compile the scientific clauses, distinguishing a necessary graph implication from a physical interpretation.
2. Look for matched equality and reversal evidence. Check a constitutive response conditionally if its arguments are observed.
3. Generate supporting and violating alternatives in the same contexts. Keep exact observational ties visible.
4. When the assessment design and noise assumptions are justified, compute one joint likelihood, the prior-sensitive range and a common confidence set. State the assumptions shared by all alternatives.
5. Report the strongest identifiable claims, disputed combinations and unanswered questions. Preserve forecasts even when a mechanism cannot be identified.
