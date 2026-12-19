# Testing scientific requirements against families of differential equations

19 December 2026 · [Graph algorithm](PHASE_C_GRAPH_SEARCH.md) · [Controlled experiments](PHASE_C_GRAPH_CALIBRATION.md) · [Fit protocol](PHASE_C_GRAPH_PROTOCOL.md)

## Question and scope

Suppose a user says that one variable cannot influence another. How can an automatic constructor challenge the statement, even though the search has examined only some possible equations? An intervention can make a whole class impossible under precise physical assumptions. A probability for a statement also needs a probabilistic model of the alternatives. The two outputs should be labeled separately.

Consider a deterministic, causal initial-value problem with explicit algebraic outputs, a unique solution on the observation window, shared equations and parameters, known forcing histories and deployable initial conditions. Let $H$ denote a property of the input-to-output mechanism, $S$ a scientific statement, $A$ the events used to propose and fit candidates, and $B$ fresh events used to assess them. Throughout, condition on the design, declared starts and $A$. If a prior, covariance or model search uses outcomes, it must stop before seeing the corresponding assessment outcomes. A fully specified prior predictive law can instead process each observation once without a split. Hypotheses inferred from an experiment cannot be counted again as independent confirmations.

The examples use simulated measurements. The legacy public panel does **not** have a verified observation-error law. Its point tolerance is a sensitivity setting. There is no conversion of normalized forecast loss into a probability that a physical mechanism exists.

## 1. A statement likelihood and a joint posterior

Index model families by $g$ and parameters, including latent starts, by $\theta$. Define the truth value $h(g,\theta)$ explicitly. A path in an equation graph means a possible influence. Effective response requires a nonzero, identifiable transfer on the stated domain. In the Gaussian examples, vanishing or exactly cancelling coefficients have measure zero under the chosen continuous priors. Interpretations can still agree on every observed trajectory.

For a binary assertion $s$, the simple fallible-statement model is
$$
p(s\mid h,r)=r^{1[s=h]}(1-r)^{1[s\ne h]}.
$$
The reliability $r$ is a sensitivity input. Do not silently set a researcher's reliability from predictive accuracy. A list of statements needs a joint model of reporting. Our controls use two independent reporting errors given $g$. Ambiguous readings may be marginalized under an explicit prior. A missing requirement contributes no factor, while a hard safety or deployment condition remains a separate constraint on what can be issued.

Condition the branch weights and parameter laws on $S,A$ **once**. For a branch with fixed label $h_g$ and posterior parameter law $\pi_g$,
$$
m_g(B)=\int p_g(B\mid\theta)\,d\pi_g(\theta),\quad
q(B)=\sum_g w_g m_g(B),\quad
P(H\mid S,A,B)=\frac{\sum_{g:h_g=1} w_g m_g(B)}{q(B)}.
$$
For labels varying with $\theta$, split the integral by the label. Evaluate a conjunction using the indicator of the conjunction inside this sum. Multiplying marginal probabilities can give the wrong result. A Bayes factor is the posterior odds divided by the conditional prior odds. Report an unsupported comparison if one side has zero prior mass. Diagnostic alternatives can violate a scientific assertion even when the production solver enforces it.

In a whitened affine prediction family $Y=\mu+Xz+\epsilon$ with independent $z,\epsilon$ standard normal, $Y$ has covariance $I+XX^\top$. Singular vectors of $X$ give the integral without a determinant of a large observation matrix. To update from $A$, let $R^\top R=I+X_A^\top X_A$. Then
$$
\bar z=(R^\top R)^{-1}X_A^\top(Y_A-\mu_A),\qquad
Y_B\mid A\sim N(\mu_B+X_B\bar z,\ I+X_BR^{-1}R^{-\top}X_B^\top).
$$
This applies if the **predictions** are affine at fixed nonlinear rates. A nonlinear ODE fitted on $A$ can instead provide a fixed prediction, or a prior-weighted ensemble of parameter draws. A single fitted point only represents that point. The fit itself supplies no new independent likelihood.

**Why use the predictive mixture?** For any normalized competitor $q'$ and true distribution $p$, the expected log evidence advantage of $q$ over $q'$ averaged over the conditional prior equals $\mathrm{KL}(q\|q')\ge 0$. The denominator cancels. Against a component with prior mass $w$, the mixture loses at most $\log(1/w)$ in log density relative to that component, pointwise. These are log-score results under the stated comparison. They do not imply maximum power for every mechanism or design.

## 2. An intervention can exclude graphs without a fit

For a pair of events with the same time grid and a particular observed output, group post-start times having the same set $C_\ell$ of possible distinctions.

* A different current supplied value allows a path to that output, including through an evolving state.
* Equal current values with a past difference require a path through a dynamic state, possibly the output itself. The stronger public requirement of a delayed path needs an internal dynamic state distinct from the endpoints.
* Different exact starting observations allow paths through the initializations of upstream states. Different known covariates can also act throughout the trajectory.

**Lemma 1.** If a graph misses every alternative in $C_\ell$, the two predicted output values agree at each of its times. In the backward closure, every dynamic ancestor has the same initial inputs and the same relevant forcing history, including the interpolation between knots. Uniqueness implies equal dynamic ancestors. Remaining instantaneous arguments coincide, so evaluation in algebraic order gives equal outputs. An untracked reset, free trajectory-dependent initial, hidden input, stochastic dynamics, misaligned clock or uncertain initial observation invalidates this reasoning unless incorporated explicitly. The implementation skips different time grids.

With deterministic error at most $\delta_y$ per reading, an observed gap larger than $2\delta_y$ therefore forces the disjunction. The half-gap lower bound is sharp for one pair because the midpoint attains it. An empty disjunction with a gap disputes the assumptions or records. No graph extension inside that setup can resolve it. The method leaves the identity of the responsible pathway open.

### An anytime version for noisy measurements

For independent errors with known Gaussian scale $\sigma_y$ use standardized differences $D_i=(Y_{2i}-Y_{1i})/(\sqrt{2}\sigma_y)$. Under a missed clause their conditional means have magnitude at most $b=\sqrt{2}\delta_y/\sigma_y$. More generally it suffices that centered differences have conditional moment generating function bounded by $\exp(s^2/2)$. With a predictable forecast $f_i$ for the standardized difference define
$$
E_{\ell,t}(f)=\exp\sum_{i\le t,\ i\in\ell}
\left(f_i D_i-\tfrac12 f_i^2-b|f_i|\right).
$$
Each factor has conditional expectation at most one under the missed clause. At $b=0$, Gaussian noise and a fixed alternative make this a likelihood ratio. Mix the factors' **products** over templates issued before assessment. The code can use fitted models and a symmetric mixture of persistent and changing signs. Pair overlap does not license multiplying the pair likelihoods.

**Theorem 1.** Choose nonnegative contrast weights $w_\ell$ with sum at most one before observing responses. At a common time $t$ set
$$
S_G(t)=\sum_{\ell:\,G\text{ misses } C_\ell} w_\ell E_{\ell,t}.
$$
For any $\alpha\in(0,1)$ the probability of excluding **any compatible graph at any look** by the rule $S_G(t)\ge 1/\alpha$ is at most $\alpha$, even if graphs are proposed adaptively.

*Proof.* Sum the same terms over all contrasts whose population null is true. This is a single nonnegative supermartingale in the joint filtration starting at at most one, since observations arrive in synchronized batches and the conditional bound holds given the past of **all** events. Every compatible graph misses a subset of these contrasts. Its statistic is dominated at every look by this one process. Apply Ville's inequality. There is no multiplicity factor for the number of graphs. Summing each pair's maximum over time would invalidate the proof. The implementation caps individual contributions at the crossing threshold and rounds grouped contributions down to a dyadic grid. The theorem uses real arithmetic. Floating-point likelihood evaluation remains a numerical approximation. $\square$

For independent Gaussian errors of the assumed scale, a fixed component with weight $\pi$ in one missed contrast and actual standardized means $d$ gives a lower bound on rejection by the end
$$
\Phi\left(\frac{\|d\|^2/2-\|d-f\|^2/2-b\|f\|_1+
\log(\alpha w_\ell\pi)}{\|f\|}\right),\qquad \|f\|>0.
$$
This follows from the univariate normal distribution of $f^\top D$. The template mismatch term measures the value of the fitted equation directly. It explains the loss from fitting the wrong time course even if its peak magnitude is correct.

## 3. One predictive density tests every parameter in every family

Let $U_g(B)$ be any valid upper bound on $\sup_{\theta\in g}p_{g,\theta}(B)$, including all nuisance parameters. Use the normalized predictive density $q$, or a mixture of it with a fixed, more flexible diagnostic alternative, as the numerator. Retain $g$ unless $q(B)/U_g(B)>1/\alpha$. A large residual from a local optimizer does **not** upper-bound likelihood. A lower bound on the best possible residual, a relaxation, or a known fixed forecast can do so.

**Theorem 2.** Under any true law $p_*$ represented in the tested nuisance class, the chance of rejecting any family containing that law is at most $\alpha$. The result is simultaneous, including over adaptively enumerated families whose bounds are valid pointwise. With a coherent sequence of predictive densities and envelopes at every prefix the result holds over time as well.

*Proof.* For every such family $q/U_g\le q/p_*$ on the support of $p_*$. The latter has expectation at most one and its coherent prefix process is a nonnegative likelihood-ratio supermartingale. Apply Markov's inequality at one look or Ville's inequality over time. $\square$

**Two precise Bayesian consequences.**

1. With no outside component, at a given look any excluded set $R$ has $\Pi(R\mid B)\le\alpha\sum_{g\in R}w_g$, by $m_g\le U_g<\alpha q$ for each member. This is a pointwise posterior-mass guarantee. A closed mixture cannot reject all its own components. To diagnose an inadequate menu, an outside predictive alternative is necessary for this rule.
2. With any valid simultaneous test, under a correctly specified joint Bayesian law let $F$ mean the true family is ever rejected. Then $P(F)\le\alpha$. At a stopping time, posterior mass of all families rejected so far is bounded by $P(F\mid\mathcal F_t)$. Its expectation is at most $\alpha$ and the probability it ever exceeds $\varepsilon$ is at most $\alpha/\varepsilon$ by the maximal inequality for that posterior martingale. For a fixed named roster, conditioning on survivors changes joint belief in total variation by exactly the removed mass, provided some mass survives. This also bounds the absolute change for every claim. Under squared probability loss the excess conditional risk is bounded by its square.

These guarantees do not allow running several level-$\alpha$ tests and excluding on any failure while still claiming level $\alpha$. Preallocate error across different tests or use a fixed convex combination of statistics dominated by their respective common processes. Our tables report different methods separately. The statistical diagnostics do not override the public production gate.

### Power against a refittable family

In white coordinates let the competing means lie in an affine space of dimension $r$, at distance $D$ from the actual mean $\mu$. Suppose the numerator dominates weight $w$ times a standard-covariance forecast with mean $t$ satisfying $\|\mu-t\|\le e<D$. Let $a$ be the residual after projecting $\mu$ onto the affine space. For $\epsilon\sim N(0,I)$, twice the tested log ratio using the exact affine supremum is bounded below by
$$
2\log w+D^2-e^2+2(a-\mu+t)^\top\epsilon-\|P\epsilon\|^2,
$$
where $P$ projects onto the rival's tangent space. This follows by expanding the two squared residuals. For $e=0$ the scalar normal term and the chi-square penalty are independent. With $r=e=0$ and a single forecast the power is exactly $\Phi(D/2+\log(\alpha w)/D)$ at $w=1$ and a lower bound at smaller weights. With $r>0$, subtract the upper $1-\eta$ quantile of $\chi^2_r$ from $D^2-e^2+2\log(\alpha w)$, obtaining $m$. The union bound gives power at least
$$
\max\{0,\Phi(m/(2s))-\eta\},\qquad
s=D+e\ \text{if }m\ge0,\quad s=D-e\ \text{otherwise}.
$$
This uses no independence for a mismatched template. The guarantee weakens when nuisance parameters absorb the proposed mechanism. A looser optimization bound may further reduce power. For example, with rank zero, target power $1-\beta$ and repeated independent standardized separation $\Delta$, it suffices that $\sqrt{n}\Delta\ge z+\sqrt{z^2+2\log(1/(\alpha w))}$, where $z=\Phi^{-1}(1-\beta)$.

## 4. Robustness when the noise scale and serial correlation are unknown

A real discrepancy can look like serial noise. The following envelopes cover a stated noise class. They cannot distinguish unrestricted discrepancy from unrestricted noise.

Take the residual of each event to follow $e_t=\rho e_{t-1}+\eta_t$ with $|\rho|\le1$ and independent common $\eta_t\sim N(0,\tau^2)$, $\tau>0$ unknown. Condition on the first noisy observation in each event. For each candidate use the joint predictive density divided by the marginal of those first observations. A fixed finite mixture of stationary Gaussian priors in the **numerator** is a betting strategy. The **denominator** covers continuous values of both nuisance parameters. The test can be valid at a value absent from the predictive prior, although the corresponding posterior may be miscalibrated.

For an affine trajectory family subtract its offset and stack current values $a$, lagged values $b$, and their two design matrices $A,B$. The innovation residual is $a-\rho b-(A-\rho B)\theta$. Relax the linked coefficients of $A,B$ to separate vectors, project both observations off their combined span and minimize a scalar quadratic in $\rho\in[-1,1]$. This gives a lower bound $L$ on the best achievable residual sum of squares. For $n$ innovations an upper log likelihood, omitting the same normalizing constant everywhere, is $-n[1+\log(L/n)]/2$. If $L=0$ no finite cap follows.

**Proposition 3.** There is a certified refinement in real arithmetic. Split the correlation interval into cells with center $c$ and radius $h$. Fit $\theta_c$ at $c$. Write $M=A-cB$, $r=a-cb-M\theta_c$, $v=b-B\theta_c$, and $s=\sigma_{\min}(M)-h\|B\|_2$. If $s>0$ then throughout this cell the minimized RSS lies above
$$
\min_{|d|\le h}\|r-dv\|^2 -
h^2\left(\|v\|+\frac{\|B\|_2\|r\|}{s}\right)^2.
$$
The first term alone upper-bounds the cell minimum. Indeed the further reduction is the squared norm of the projection of $r-dv$ onto $M-dB$. Since $M^\top r=0$, the projection of $r$ has norm at most $h\|B\|_2\|r\|/s$, and the projection of $dv$ has norm at most $h\|v\|$. Minimize over cells, then use the stronger of this lower bound and the global relaxation. The enclosure gap is $O(h^2)$ if the smallest singular value stays uniformly positive over the interval. Otherwise the algorithm uses the safe global relaxation in unresolved cells. No uniform tightness claim survives rank loss. Numerical code checks dense solutions and uses a roundoff margin, without claiming formally verified floating-point arithmetic.

## 5. Stopping without finishing every marginal likelihood

Suppose the posterior numerator for evaluated branches is $Z$ and the sum of their unevaluated siblings' prior-weighted upper likelihood bounds is $R$. The omitted posterior mass and total variation error of the renormalized partial distribution are at most $R/(Z+R)$. With evaluated masses $A_+,A_-$ and unresolved caps $R_+,R_-$ for one assertion, its full probability lies in
$$
\left[\frac{A_+}{A_++A_-+R_-},
\frac{A_++R_+}{A_++A_-+R_+}\right].
$$
Both endpoints are sharp given just these separate mass bounds, by monotonicity. The evaluated mass $Z$ also lower-bounds the full predictive mixture in Theorem 2. A branch can be excluded immediately if $Z/U_g>1/\alpha$. The order of evaluation does not affect the certificates. Our implementation orders by remaining upper mass and stops on both a requested posterior tolerance and exclusion of every skipped family. It reports unresolved work when a call limit intervenes.

An outside diagnostic introduces its own uncertainty. Give it positive prior mass and let its posterior mass be $o$. If $p$ is a statement's probability conditional on the named models, its sharp interval under arbitrary outside labels is $[(1-o)p,(1-o)p+o]$. This is partial identification under a chosen reserve density. It cannot cover every unimagined model without assumptions. If only one side of a scientific assertion was searched, expose that gap before interpreting the odds.

## Scope and attribution

The use of a predictive density against a profile bound follows [Wasserman, Ramdas and Balakrishnan, Universal inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC7382245/). The sequential argument follows [Ramdas and colleagues on safe anytime-valid inference](https://arxiv.org/abs/2210.01948) and uses [Vovk and Wang on combining e-values](https://arxiv.org/abs/1912.06116). [CausalKinetiX](https://pmc.ncbi.nlm.nih.gov/articles/PMC6925987/) provides context for inference from invariant dynamics across interventions. Here the specific constructions are the causal contrast clauses, the shared domination argument across searched graphs, the combination of posterior budgets and family envelopes, and the continuous nuisance refinement. No priority claim is made for these results.

[Code for contrasts](../scripts/graph_release/contrasts.py) · [Sequential statistic](../scripts/graph_release/evidence.py) · [Joint update](../scripts/graph_release/bayes.py) · [Stopping rule](../scripts/graph_release/budget.py) · [Unknown-noise diagnostic](../scripts/graph_release/innovations.py) · [Continuous bound](../scripts/graph_release/envelope.py)
