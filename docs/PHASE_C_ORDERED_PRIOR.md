# When the mechanism may be weak

[Registration](PHASE_C_ORDERED_SCALE_PLAN.md) · [Likelihood calculation](../scripts/ordered_assessment/scale.py) · [Fresh evaluation](../scripts/ordered_assessment/scale_study.py) · [Results](PHASE_C_ORDERED_RESULTS.md)

A prior matters even when the observations have exactly the declared error
law and the right equation is available. If a proposed effect is usually
large under the prior, an almost flat response can make an incorrect
prohibition seem highly probable. This follow-up studies uncertainty
about that prior. It has no influence on either blinded evaluation.

## What can be guaranteed under an uncertain prior?

Use the [three response classes](PHASE_C_ORDERED_THEORY.md) N, C and H. Keep
their prior masses $\pi_h$ fixed and positive. In class $h$, let $Z_h(s)$
be the marginal likelihood after integrating the fitted equation
coefficients given a prior response scale $s$. Allow any probability
distribution on an interval of scales, independently chosen in each class.
There is no presumption that larger effects are more common.

For a proposed class set $S$ let $l_h=\min_s Z_h(s)$ and $u_h=\max_s Z_h(s)$.
Continuity on a compact interval ensures these extrema exist. Then

$$
\underline P(S\mid y)=
\frac{\sum_{h\in S}\pi_h l_h}
{\sum_{h\in S}\pi_h l_h+\sum_{h\notin S}\pi_h u_h},
\qquad
\overline P(S\mid y)=1-\underline P(S^c\mid y).
$$

**Sharpness.** Integrating a positive likelihood under any allowed
scale law gives a number in $[l_h,u_h]$. The ratio is increasing in
the contributions inside $S$ and decreasing in the others. Point masses
at the corresponding class-specific extrema attain both endpoints.
If the same scale law must be shared across classes these are still outer
bounds but the extremizers may be incompatible.

**Decision.** Among nonempty sets whose lower probability reaches
$1-\epsilon$, choose one of least size, breaking ties by larger lower
mass then a fixed order. The full set is always available. With three
classes we can check all seven subsets directly. A scientific statement
is supported only when it holds throughout the chosen set. A restriction
is challenged only when the set is disjoint from it. Otherwise abstain
on that statement. A user requiring a unique answer can allow only
singletons to speak.

**Proposition.** For every one of the allowed joint priors and every
positive-probability event $D$ determined by the evidence, the conditional
chance of any wrong scientific answer inferred in this way is at most
$\epsilon$, given $D$. For example $D$ could mean a singleton was issued.

*Proof.* At each observation the chosen set has conditional mass at least
$1-\epsilon$ for that prior. Any wrong conclusion for any of the five
wordings requires losing the true class from that single set. Average the
conditional inequality over $D$. The size rule uses the most specific
available cardinality satisfying the common constraint. $\square$

This is a prior-predictive guarantee. A specified class, one unknown fixed
coefficient vector or a new population with different class frequencies
need not obey it. Balanced draws in the control estimate the equal-mass
population risk. The [ordered Gaussian and permutation tests](PHASE_C_ORDERED_THEORY.md)
have different, class-conditional guarantees. Do not combine decisions
by selecting whichever is more decisive. See [Berger's overview](https://doi.org/10.1007/BF02562676)
for robustness to prior assumptions and [Franc, Průša and Voráček](https://www.jmlr.org/beta/papers/v24/21-0048.html)
for selective decisions. The application here is a set of graph implications.

## Computable likelihood bounds for the fitted equations

Let the whitened pooled measurement vector be $y$, subtracting the
exact start. Let $B$ contain the columns of the common no-response model
with their prior scales absorbed. Each active model adds columns $F_h$,
corresponding to an instantaneous effect and possibly ODE memory.
Conditional on scale $s$ the predictive covariance is
$C_0+s^2 F_hF_h^\top$, where $C_0=I+BB^\top$.
Write $W C_0 W^\top=I$ and $W F_h=U\operatorname{diag}(\sqrt{\lambda_j})V^\top$.
For $c=U^\top Wy$ and $t=\log s^2$, Gaussian integration gives

$$
g_h(t)=\log\frac{Z_h(s)}{Z_N}=
\frac12\sum_j\left[
 c_j^2\frac{e^t\lambda_j}{1+e^t\lambda_j}
 -\log(1+e^t\lambda_j)\right].
$$

Only the eigenvalues and the projected data are needed. This integration
uses each observation once. A spectral problem with zero eigenvalues is
allowed. The computation is exact in real arithmetic for the Gaussian
linear-in-coefficients family. The same envelope argument can use other
certified likelihood bounds when available.

**Numerical enclosure.** Set $r_j=e^t\lambda_j/(1+e^t\lambda_j)$.
As $r_j'=r_j(1-r_j)$,

$$
g_h''(t)=\frac12\sum_j r_j(1-r_j)
\left[c_j^2(1-2r_j)-1\right],\qquad
|g_h''(t)|\le K_h=(d_h+\|c\|^2)/8 .
$$

The linear interpolation error on an interval of length $\Delta$ is
at most $K_h\Delta^2/8$. To see this, subtract the secant line. Adding
or subtracting the quadratic $K_h(t-a)(b-t)/2$ gives functions of fixed
curvature with zero values at both endpoints, enclosing the error. Thus
the true log minimum belongs between the grid minimum minus this radius
and the grid minimum. The maximum is bounded analogously. A mesh of
$\lceil(b-a)\sqrt{K_h/(8\tau)}\rceil$ intervals suffices for error $\tau$,
with at least one interval. The rate in mesh width is quadratic. The
likelihood ratio envelope and log-sum-exp monotonicity then bound the
worst-case log odds within $2\tau$. Since the logistic derivative is at
most $1/4$, the posterior endpoint gap is at most $\tau/2$.
For the whole set the probability is identically one.

Compute the lower mass twice using the outer and grid extrema. If a smaller
set could meet the threshold according to the grid, but the conservative
enclosure cannot certify it, label minimality unresolved at the current
resolution. Never round a threshold up to an exclusion. The requested
$\tau=0.001$ targets a probability gap no larger than 0.0005. The code
checks the resolution budget. These are real-arithmetic discretization
bounds. There is no directed-rounding certificate for floating-point
factorizations.

Let $M$ be the number of observations. For each design the dense implementation
takes $O(M^3)$ to obtain a whitening factor and $O(M^2d_h+Md_h^2)$ for each
tall projected basis. Per measurement vector it takes $O(Md_h)$ for
projection and $O(d_h(b-a)\sqrt{K_h/\tau})$ for each model's grid.
Reuse the factorizations across simulations. Seven comparisons suffice
for the three scientific classes studied here.
