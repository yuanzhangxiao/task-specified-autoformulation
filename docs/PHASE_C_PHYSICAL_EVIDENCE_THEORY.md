# How much evidence supports a latent state?

[Study and operating assumptions](PHASE_C_PHYSICAL_EVIDENCE.md) · [Measurement design](PHASE_C_PHYSICAL_EVIDENCE_PLAN.md) · [Implementation](../scripts/physical_evidence/)

Consider a fitted model with a latent coordinate $z$. There are three separate questions.

| Question | Evidence that can answer it |
|---|---|
| Does the same variable occupy the required places in the proposed equations? | A mathematical witness in the frozen verifier |
| Can this coordinate stand in for an independently measured quantity better than specified alternatives? | A linked channel, a calibration class, a physical tolerance and new readings |
| Does the physical quantity actually mediate the effect? | Predictions that separate the causal hypotheses under a credible measurement or intervention model |

The statistical results below concern a **prespecified question**, conditional on the original fit, pilot measurements, locations and any other design information. They do not establish that a statement, a parameterization or the complete model is true. They apply to any compatible numerical traces, regardless of how they were discovered. No evidence score feeds back to the frozen revision.

## 1. A measurable claim about the fitted model

Let $n$ be the number of distinct positions, typically pairs of an event and time. Simulate the fitted coordinate $z_{\widehat M,\widehat\theta}$ at these positions. Denote its calibration space by $T$. The default $T=\mathrm{span}(\mathbf 1,z)$ allows one offset and gain over the entire panel. Each $R_j$ is a specified rival space. For example, a single joint proxy can span all contemporaneous observed variables plus the clock. Another fit can supply its own competing coordinate. Separate fitted parameter vectors can be scientifically distinct even if their measured traces are indistinguishable.

For space $S$, write $P_S$ for its orthogonal projector, $Q_S=I-P_S$, $k_S=n-\dim S$ and $d_S(x)=\|Q_Sx\|_2/\sqrt n$. The event of interest is

$$
 E=\{d_T(\mu)<l,\quad \min_j d_{R_j}(\mu)>h\},
 \qquad l=\tau-B,\quad h=\tau+B.
$$

Here $\mu$ is the noiseless instrument mean, $\tau>0$ is a declared RMS tolerance in sensor units, and $0\le B<\tau$ optionally bounds a persistent RMS calibration error. If $E$ holds, then every physical trace within RMS $B$ of $\mu$ satisfies both inequalities at threshold $\tau$. Distance to any closed set is 1-Lipschitz. This implication can be conservative. We assume the same tolerance for the target and the rival comparisons. The event asks whether **some** single calibration fits. We also measure how well the one estimated on the pilot transfers.

The calculations require $k_S>0$ for every space. The wrapper withholds a verdict on saturation or numerical containment. An independently cited link is essential. The best-correlating sensor chosen from the assessment panel does not qualify. If $T\subseteq R_j$, the event is empty. A second mechanism might have the *same* $T$ while supporting a different causal interpretation. That issue belongs to Section 6. An unconstrained gain allows either sign. With known units, sign constraints, unknown time alignment, wrapped angles or nonlinear instrument kinetics the calibration class needs explicit reconsideration. A completely unknown observation map could map almost any finite set of distinct inputs to the readings.

### Observation assumptions

For each position average $r$ measurements to get $Y\sim N(\mu,s^2 I_n)$. Our main observation model assumes jointly Gaussian errors with known SD $\sigma$, equal correlation $\rho$ between repetitions of the same position and independence across positions. Here $0\le\rho\le1$. Then $s^2=\sigma^2[\rho+(1-\rho)/r]$. The formula follows by summing the $r$ variances and $r(r-1)$ off-diagonal covariances. Replicating a file has no statistical value. Shared timing, input, preparation or calibration error across positions can violate this model. A known full covariance can motivate whitening **if the metric is also defined in those units**. Naively whitening changes a physical RMS claim. The implemented subspace decision accepts the stated scalar covariance after averaging. In this raw Gaussian model the mean is sufficient. Within-position contrasts have zero covariance with the average and their distribution is independent of $\mu$. The lower limits on sample size extend to the raw data for this reason. If only the distribution of the average is specified, the limits apply only to procedures using that average.

## 2. Bayesian measurement evidence

### Prior, evidence and lower probability

Model *all* means, including departures from the candidate library. Use a proper mixture $\sum_i w_i N(a_i,v_i^2 I_n)$ with positive spreads. Each candidate or proxy supplies a pilot prediction $a_i$ based on earlier readings. A broad component lets the response depart substantially from them. Conditional on the pilot this is a working predictive prior. We do not reuse the pilot as assessment evidence. A component weight is a probability assigned to a distribution, rather than the probability of $E$.

Completing the square gives, relative to the saturated likelihood at $Y$,

$$
 L_i=\left(\frac{s}{h_i}\right)^n
 \exp\!\left(-\frac{\|Y-a_i\|^2}{2h_i^2}\right),\quad
 h_i^2=s^2+v_i^2,\quad Z=\sum_i w_iL_i,\quad
 \widetilde w_i=\frac{w_iL_i}{Z}.
$$

In component $i$, $\mu\mid Y$ is $N(m_i,t_i^2 I)$ with
$m_i=(1-b_i)a_i+b_i Y$, $b_i=v_i^2/h_i^2$ and $t_i^2=s^2 b_i$.
Using an orthonormal basis of the residual space gives

$$
 \frac{n\,d_S(\mu)^2}{t_i^2}\ \bigg|\ Y,i
 \sim\chi^2_{k_S}\!\left(\frac{n\,d_S(m_i)^2}{t_i^2}\right).
$$

Let $p_{iS}$ be the lower-tail probability at $n l^2/t_i^2$ for $T$, or the upper-tail probability at $n h^2/t_i^2$ for a rival. Let

$$
 g(x)=\min\{l-d_T(x),\ \min_j d_{R_j}(x)-h\}.
$$

By the union bound, by the ball of RMS radius $[g(m_i)]_+$ contained in the event up to its boundary, and by containment in each clause,

$$
 \max\left\{0,1-\sum_S(1-p_{iS}),
 F_{\chi^2_n}\!\left(n[g(m_i)]_+^2/t_i^2\right)\right\}
 \le p_i=P(E\mid Y,i)\le\min_S p_{iS}.
$$

Average these bounds using $\widetilde w_i$. No multiplication of dependent marginal probabilities occurs. The prior event interval uses $a_i,v_i,w_i$. With interior prior and posterior probabilities $p_0,p$, the event Bayes factor is $[p/(1-p)]/[p_0/(1-p_0)]$. Endpoint probabilities near zero need care. We report bounds on both probabilities instead of manufacturing a finite odds ratio. For a convex hull of priors, each exact posterior is a ratio of two linear functions with positive denominator. A mixture gives a weighted average of the vertices' posteriors, with weights proportional to their evidences. It suffices to check the vertices.

### Proposition 1. Sharp sensitivity to unlisted response distributions

For non-full target space and nonempty rival spaces, the distance in RMS from $Y$ to $E^c$ is $[g(Y)]_+$. Outside $E$ it is zero. Inside $E$, move the target residual radially outward to $l$ or a rival residual inward to $h$, keeping the parallel coordinates fixed. If the target residual vanishes, any unit residual direction works. This attains each distance bound from Lipschitz continuity. Take the nearest of the boundaries.

It follows that the best possible likelihood on $E^c$ relative to the saturated fit is

$$
 D=\exp\!\left(-\frac{n[g(Y)]_+^2}{2s^2}\right).
$$

In particular $p\ge 1-D/Z$. For an arbitrary additional prior $G$ of mass at most $\epsilon<1$, the infimum over $(1-\epsilon)\Pi+\epsilon G$ is

$$
 p_\epsilon = \frac{(1-\epsilon) Zp}
 {(1-\epsilon) Z+\epsilon D}.
$$

To minimize the ratio, discard any good mass from $G$ and put all its mass at a nearest violating mean. Good mass increases the ratio and bad mass can add at most $D$ per unit. This proves sharpness for the exact $p$ under the same instrument model. Substitution of a lower bound on $p$ gives a lower bound on $p_\epsilon$. The corresponding guaranteed outside fraction at a cutoff $q$ is $Z(p-q)/[Z(p-q)+qD]$ when $p>q$. We record zero for a failed cutoff and never report a numerical guarantee at 100%. The nearest adverse distribution can differ for different observations. This is a pointwise worst case. The prior uncertainty class is standard. [Berger and Berliner, 1986](https://www2.stat.duke.edu/~berger/papers/berliner-contaminated.pdf#page=2)

This perturbation covers unknown **sensor means**. It cannot penalize an unlisted causal rival whose sensor mean belongs to $E$. Adding a previously unspecified observable rival space changes $E$ itself. The comparison must then be reevaluated.

## 3. An independently calibrated guard

For $W_S=n\,d_S(Y)^2/s^2$, the same projection identity yields noncentrality $n\,d_S(\mu)^2/s^2$. If $F_{k,\lambda}$ denotes that chi-square CDF, define

$$
 p_T=F_{k_T,n l^2/s^2}(W_T),\qquad
 p_j=1-F_{k_j,n h^2/s^2}(W_j).
$$

Use direct survival functions for small upper tails. The decision requires $\max(p_T,\max_j p_j)\le\alpha$ and the posterior lower bound across priors at least $q$. A failed gate gives an unresolved verdict. For clean known means the exact distances can instead show a mismatch directly.

**Proposition 2.** For any true mean outside $E$, the probability of endorsement is at most $\alpha$. At least one component null is true. Stochastic increase of the noncentral chi-square distribution with its noncentrality makes its p-value valid at and beyond the appropriate boundary. Joint endorsement requires rejection of that true null. No assumption about the prior or the adequacy of the mechanistic family enters this argument. It is an intersection–union test. [Berger and Hsu, 1996, Theorem 1](https://www.public.asu.edu/~rlberge1/papers/statsci96.pdf#page=6)

There is no extra test penalty for the number of necessary rival exclusions within one fixed claim. Testing several candidate roles, choosing a sensor on the same data or stopping at the first favorable sample size is a different problem. The fixed comparison allocates $\alpha=0.05/9$ to each nominated question, including abstentions. Summing the bounds gives at most 0.05 for any false endorsement at a **single prespecified budget per question**. The illustrated power curves are not a sequential test.

Separately invert the noncentral laws at tail probability $\alpha/2$ for an upper limit $U_T$ on $d_T$ and a lower limit $L_j$ on each $d_{R_j}$. With probability at least $1-\alpha$, every tolerance in the open interval $(U_T+B,\min_j L_j-B)$ satisfies both clauses. The lower limit for the minimum fails only if the limit of the fixed true minimizer fails. This is simultaneous over tolerances for the fixed panel. It gives no license to optimize a Bayesian threshold on those data.

## 4. Planning independent repeats

A power statement always specifies an anticipated mean $m$. A pilot forecast leads to a planning scenario. The known clean benchmark response provides a different retrospective scenario. Neither estimates power uniformly over all unknown means. If $g(m)\le0$, a valid rule has power at most $\alpha$ at that mean. A value arbitrarily close to the boundary also rules out any fixed uniform power exceeding $\alpha$ there.

### Necessary information

Assume $0<\alpha<\eta<1$. For $g(m)>0$, take a nearest violating mean. The null family must allow this mean. The optimal simple Gaussian test uses projection onto the difference of the two means. Its power at $m$ is $\Phi(\sqrt n\,g(m)/s-z_{1-\alpha})$. For power at least $\eta$ this requires

$$
 \frac{n\,g(m)^2}{\sigma^2[\rho+(1-\rho)/r]}
 \ge (z_{1-\alpha}+z_\eta)^2 .
$$

Here $z_p$ is a standard normal quantile. This is necessary for **any** level-controlled rule. A correlation floor can make the target impossible.

The target alone admits a stronger bound when the direction of failure is unknown. Suppose $m\in T$. Average the bad means $m+\sqrt n l V$ for $V$ uniform on the unit sphere in the $k_T$-dimensional residual space. Each lies at the boundary. Under the mixture, the likelihood ratio relative to $m$ is a radial increasing function of residual length, by symmetry and monotonicity of the paired exponential terms. A level-$\alpha$ test against that mixture has maximum power

$$
 F_{\chi^2_{k_T}}\!\left(F^{-1}_{k_T,n l^2/s^2}(\alpha)\right).
$$

This is attained for the target clause alone. It bounds the joint decision from above. If $m$ is displaced from $T$, the sphere orthogonal to its residual of dimension $k_T-1$ and radius $\sqrt{n(l^2-d_T(m)^2)}$ works when $k_T>1$. A sphere of radius $\sqrt n(l+d_T(m))$ in the entire residual space also works. The null must allow these alternatives. A bound restricted to smooth ODE means may be different.

### The actual decision

The implemented test's marginal powers are exact evaluations of the noncentral CDFs at the null critical values. Their minimum bounds the power of the guard and of the full decision above. Write $G$ for one minus the sum of the marginal failure probabilities, clipped at zero. It lower-bounds the power of the guard alone. An upper bound on the posterior for all observations is the largest central target CDF at $n l^2/t_i^2$ across components. This follows by setting the target noncentrality to zero.

A first sufficient bound uses a ball around $m$. On $\|Y-m\|/\sqrt n\le b$, $D$ is at most $\exp(-n[g(m)-b]_+^2/(2s^2))$. To lower-bound $Z$ replace each $\|Y-a_i\|$ by $\|m-a_i\|+\sqrt n b$. If $D/[(1-\epsilon) Z]\le1-q$, the robust posterior passes. Subtract the probability of leaving the ball from $G$. The implementation allows for outward numerical rounding.

**Sharper sufficient calculation.** Allocate the remaining failure probability $G-\eta$ among the following Gaussian norm events, reserving a small numerical allowance.

1. Upper-bound $d_T(Y)$ and lower-bound each $d_R(Y)$. The test passing also caps $d_T(Y)$ at its critical value $c$ in physical units.
2. For every component, $m_i(Y)$ is Gaussian around $(1-b_i)a_i+b_i m$ with SD $b_i s$ under the planning mean. Bound its projected distances by noncentral quantiles. The target distance is also bounded by $(1-b_i)d_T(a_i)+b_i c$. Substitute these adverse distances in Section 2 to obtain $p_i^-$.
3. Bound both tails of $\|Y-a_i\|$ by noncentral quantiles. This gives $L_i^-,L_i^+$. Use the lower value for positive coefficients $p_i^- - q$, the upper for negative ones. A sufficient inequality at each prior vertex is

$$
 \sum_i w_i L_i^{\rm adverse}(p_i^- - q)
 \ge \frac{q\epsilon}{1-\epsilon}\,D^+.
$$

All bounds hold jointly except on the allocated tails, without assuming the tests and posteriors independent. Thus the probability of passing both gates is at least $\eta$. If the bound is loose, use one favorable component as a reference. Intersect its residual bound with an upper quantile for $\|P_T(Y-a_i)\|$. Divide by its likelihood. Two components with the same center share **exactly one distance**. Their log likelihood ratio is affine in its square. The worst ratio uses an endpoint of the allowed interval. The proof discards other positive terms. Trying different proof inequalities at the fixed planning mean selects no data and costs no additional type-I error.

With positive outside mass, even $p=1$ requires $D/Z\le(1-q)(1-\epsilon)/(q\epsilon)$. Bound $Z$ above by using lower quantiles for center distances, spend a probability $\delta$ on exceptions, and invert this inequality for a necessary observed gap. The minimum marginal probability of clearing those tighter distances plus $\delta$ is another upper power bound.

Scan integers. Exclude a repeat count only with an upper bound below the goal. Certify a count only with a sufficient bound above the goal. If they meet, it is the minimum for the **specified rule, panel, mean and equal-replication design**. None of these arguments assumes monotone posterior power. See [power bounds](../scripts/physical_evidence/design.py) and [sharper calculation](../scripts/physical_evidence/assurance.py). They are mathematical inequalities evaluated numerically. The code withholds unsupported scales, checks an error ball of probability $1-10^{-10}$ against explicit numerical cutoffs and debits the $10^{-10}$ probability outside the ball. It does not provide a formal floating-point proof.

### A prospective count when the actual mean is unknown

For a prior vertex with $0<\pi=\Pr(E)<1$ let $A_r$ denote passing the full procedure, and $c_r=\Pr(A_r\mid E)$. This latter probability averages power over the distribution of **admissible** means. For all prior vertices and any mixture used in the assessment,

$$
  \pi c_r\ \le\ \Pr(A_r)\ \le\
  \min\{1,\ \pi c_r+\alpha(1-\pi),\ \pi c_r/q\}.
$$

The first upper bound after 1 uses Proposition 2 on $E^c$. The other follows from $\Pr(A_r\cap E)=\mathbb E[\mathbf1_{A_r}\Pr(E\mid Y)]\ge q\Pr(A_r)$. It applies because every positive decision meets the posterior threshold at that vertex. For uncertainty in $\pi$ and $c_r$, maximize the middle expression over both endpoints of the $\pi$ interval using the largest allowed $c_r$. Even a perfect experiment under a skeptical prior can have low unconditional probability of endorsement. The right target for a detection study is conditional power.

The [predictive planner](../scripts/physical_evidence/predictive.py) uses rejection sampling from the full prior at each vertex, accepting only means satisfying **all** the clauses. Conditional on obtaining the requested count before the attempt limit, the retained means are independent with the desired conditional law. Success counts under fresh independent errors have an exact binomial model. The code reports an unresolved result if the condition is too rare. It uses a simultaneous error allowance across questions, priors, budgets, decisions and both tails of [Clopper–Pearson intervals](https://doi.org/10.1093/biomet/26.4.404). Common simulation draws across budgets are harmless for the union bound. For any mixture the conditional detection probability averages the vertex values with weights proportional to prior mass times $\pi$. Thus a lower bound at every vertex extends to the hull. The secondary outside-mass decision still averages over these base priors. It makes no average-power guarantee under arbitrary omitted distributions. The simultaneous numerical intervals cover integration error only.

These predictions depend on the chosen distributions of discrepancy. They do not replace the fixed-mean bounds, cover every good mean, or let the assessment sensor choose a stopping point. A new design can use a pilot to choose one fixed budget before seeing the subsequent readings.

## 5. Can the panel speak for the complete trajectory?

**Proposition 3.** Suppose each of $N$ grid positions admits a violating mean identical to a good mean outside that position, including all pilot and side information. Let $A$ be endorsement and $S$ the set of distinct positions measured by any nonanticipating rule. Couple both runs to the same randomness away from $i$. Until position $i$ is queried, the entire histories coincide. Hence $\Pr_m(A,\ i\notin S)\le\alpha$. Summing gives

$$
 (N-M)\Pr_m(A)\le {\mathbb E}_m[\mathbf1_A(N-|S|)]\le N\alpha
 \quad\text{when } |S|\le M.
$$

For power $\eta$, $M\ge\lceil N(1-\alpha/\eta)\rceil$. For arbitrary mean vectors, a sufficiently large spike at a site of target leverage below one supplies the witness. Repeating a site counts once. If *any* $k$-element subset can hide a violation, the same argument gives $\eta\binom{N-M}{k}\le\alpha\binom{N}{k}$. The one-site bound is sharp for a noiseless simple reference with unrestricted one-site violations, by sampling a uniform subset and randomizing endorsement after exact agreement. These assumptions concern uniform inference over unknown signals. They need not hold for restricted dynamical families.

**One way to earn a smaller budget.** On each event take a known reference curve from pilot data. Assume a predeclared bound $K$ on the absolute second divided difference of its sensor residual, using twice the usual second divided difference so the units match a second derivative. Between sampled endpoints $a,b$, linearly interpolate the residual. The error at $t$ is bounded by $K(t-a)(b-t)/2$, by applying discrete convexity to the residual plus and minus $Kt^2/2$. Take the RMS of this envelope over the full grid. With an interpolation matrix $W$, each row is nonnegative and sums to one. Jensen's inequality gives $\|We\|_2^2\le(\max_j\sum_i W_{ij})\|e\|_2^2$. For independent Gaussian measurement errors with common SD $s$ at $M$ distinct measured positions, add $s F_{\chi_M}^{-1}(1-\alpha)\sqrt{(\max_j\sum_i W_{ij})/N}$ to the interpolation radius. Each projected distance changes by at most this total radius. Only a margin exceeding the radius supports transfer. A bound calculated from a complete trajectory afterward is a sensitivity check. Without regularity, clean observations at a subset can still rule out accuracy when their **minimum possible** squared error alone exceeds the entire grid's error budget.

## 6. Measurement evidence and causal participation

For prespecified worlds $0,\ldots,J$ with strictly positive prior weights $\pi$, let measurement design $a$ yield independent blocks distributed as $N(f_{ia},\Sigma_a)$ in world $i$. Here the predicted vectors are fixed and the known positive definite covariance is common to the worlds. A contrast can contain two noisy arms. Define $D_a$ with rows $(f_{0a}-f_{ja})^\top$ for $j\ge1$. With independent blocks in quantities $r_a$, the log likelihood ratios in favor of 0 are jointly Gaussian with

$$
 K=\sum_a r_a D_a\Sigma_a^{-1}D_a^\top,\qquad
 X\mid 0\sim N(\operatorname{diag}(K)/2,K).
$$

Under rival $j$ subtract column $j$ of $K$ from the mean. The event $P(0\mid Y)\ge q$ equals $\sum_j (\pi_j/\pi_0)\exp(-X_j)\le (1-q)/q$. With one rival and threshold above the prior, write $b=\operatorname{logit}(q)-\operatorname{logit}(\pi_0)$. Then the exact required squared distance for power $\eta>1/2$ is

$$
 K_{11}\ge \left[z_\eta+\sqrt{z_\eta^2+2b}\right]^2.
$$

With two rivals and nonsingular covariance a one-dimensional conditional Gaussian integral evaluates the probability. Exact aliases can be handled separately. Degenerate configurations can otherwise require bounds. For a larger menu, each rival must individually clear the full odds budget. Giving each a share of that budget and using a union bound on failures is sufficient. [The finite search](../scripts/physical_evidence/worlds.py) enumerates bounded integer costs. It brackets the optimum when the necessary and sufficient answers differ. At total cap $C$ and costs $c_a$ there are at most $\prod_a(1+\lfloor C/c_a\rfloor)$ allocations. This is practical only for small menus. Fixed mean worlds are a special case. Composite parameters need a predictive distribution or a separately justified robust test.

If an alternative agrees on every accessible distribution, its posterior odds against 0 remain at the prior odds. The posterior for 0 cannot exceed its share among observationally identical worlds. This persists under adaptive choices of indistinguishable experiments. An independently measured copy and a true driver can therefore be impossible to distinguish. A causal conclusion depends on the observation map, the specificity of the intervention and the supplied competing predictions. Even a small unintended perturbation can have a large effect if an unmeasured transfer gain is unbounded.

The three-world example in the study illustrates this conditional calculation. Its minimum is for **relative posterior preference** among fully specified worlds. The separate absolute-error gate in Section 3, extra unidentified alternatives and interference budgets define different decisions. The optional goodness-of-fit veto for a fixed prediction can detect a gross miss. Failure to reject that prediction does not certify the RMS tolerance. Do not multiply a measurement posterior by a causal posterior computed from the same observations.

## 7. How much can one experiment endorse?

The same observation can support an association while failing to distinguish two explanations. Fix an ordered sequence of rival sets $\mathcal R_1\subseteq \dots\subseteq\mathcal R_K$ before measuring. The first may consist only of a constant. The researcher may add successively richer hypotheses. For the same target $T$, tolerance, bias allowance, readings and priors, define

$$
 E_i=\left\{d_T(\mu)<l,\quad
     \min_{R\in\mathcal R_i}d_R(\mu)>h\right\}.
$$

These events satisfy $E_1\supseteq\dots\supseteq E_K$. [Evaluate](../scripts/physical_evidence/nested.py) them in order using the two gates of Section 3. Stop on the first failure, including any missing or unsupported calculation. Return the strongest consecutive claim, or abstain if the first fails. A stopped comparison says nothing by itself about which clause failed.

**Proposition 4.** For a fixed experiment the probability of issuing any false claim along this sequence is at most $\alpha$. For any observed vector resulting in at least one endorsement, the posterior probability that all issued claims hold is at least $q$ under every prior covered by the joint lower bound.

**Proof.** For a fixed true mean, either all claims are true or there is a first false claim $E_j$. Any false endorsement requires passing $j$. By Proposition 2 this has probability at most $\alpha$, without assuming independence across comparisons. For the second statement, conditional on the observed vector the issued depth $k$ is known and the intersection of issued events is precisely $E_k$. Its posterior cleared the cutoff. This proves both statements. The Bayesian conclusion conditions on the complete observation and declared model for the sensor.

One can allocate $\alpha_i$ across separately assessed states and sum those error bounds. The sequence itself needs no further division. This does not protect an investigation that picks the tolerance, list of rival groups, physical link or most favorable design after looking at the same readings. A series of measurements with optional stopping also needs its own procedure. The empirical study used related follow-ups on familiar systems. Its results illustrate the sensitivity to those decisions.

### When two interpretations use the same information

Suppose $\dot y=(a+bz)y$ with shared coefficients, $b\ne0$, $y(0)\ne0$ and locally integrable $z$. The solution preserves sign, and almost everywhere

$$
 g=(\log|y|)'=a+bz.
$$

Known $a,b$ and a continuous exact trajectory determine the realized $z$ almost everywhere. With both unknown, this relation alone leaves affine ambiguity. The target calibration spaces $\mathrm{span}(\mathbf1,z)$ and $\mathrm{span}(\mathbf1,g)$ coincide. At $y(0)=0$ the output is identically zero and at $b=0$ it carries no information on $z$ through this equation.

**Proposition 5.** Let $R$ contain an intercept and let $\eta+\beta z$ be a best common calibration of the proposed state to $\mu$. Then

$$
 d_R(\mu)-d_T(\mu)\le |\beta|\,d_R(z).
$$

**Proof.** Approximate $\mu$ by $\eta+\beta P_R z\in R$ and apply the triangle inequality. Thus $|\beta|d_R(z)>2B$ is necessary for the bias-protected pair of strict inequalities. If $R$ contains the exact growth rate and an intercept, then $T\subseteq R$. In that case no amount of replication distinguishes the representations by this test. The weaker measurement claim can still hold.

The exact identity uses the **model's** $y$. Applying a backward log difference to the **recorded** public signal is an empirical comparison. For a true solution and $h_i=t_i-t_{i-1}>0$, the difference divided by $h_i$ is $a+b\bar z_i$, where $\bar z_i$ is the interval mean. Any within-interval perturbation of zero integral preserves the endpoints in this equation. Equality to instantaneous $z(t_i)$ therefore requires more information. With independent additive errors on the log scale of variance $\sigma_y^2$, the rate errors have variance $2\sigma_y^2/h_i^2$ and adjacent covariance $-\sigma_y^2/(h_i h_{i+1})$ by differencing. Level noise, especially near zero, needs an observation model on the original scale. A transformed record never supplies a second independent likelihood.

Finally let $\dot z=u-z$ and measure $z$. Replace $z$ in the growth equation by $c$ with $\dot c=u-c$ and $c(0)=z(0)$. All public and sensor records agree under every common input by uniqueness. A selective instantaneous change $\delta$ to $z$ versus a sham shifts $\log|y(t)|$ by $b\delta(1-e^{-t})$ under the first mechanism and by zero under the second. If the perturbation also changes $c$ by the same amount, this distinction vanishes. The information calculation in Section 6 must therefore describe actual selectivity and the competing mechanisms. A good observation map alone cannot establish a mediator.
