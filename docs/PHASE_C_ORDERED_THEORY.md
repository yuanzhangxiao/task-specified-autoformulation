# From a fitted ODE to an assessment of its specification

[Registered study](PHASE_C_ORDERED_ASSESSMENT_PLAN.md) · [Evidence](PHASE_C_ORDERED_RESULTS.md) · [Observation-law follow-up](PHASE_C_ORDERED_EXCHANGE_PLAN.md) · [Code](../scripts/ordered_assessment)

**Two different products.** A posterior answers a question under a probabilistic
model of the science. A simultaneous set of possible responses tells us which
restrictions the experiment can challenge with a specified error budget.
Both can use the same fitted equations. They can disagree. Only the second
licenses a proposed change here. Neither identifies the author's intent.

The following analysis treats **one external driver and one observed target**.
In a larger graph, test an implication of the paths, collapse candidates
with identical implications and report all remaining hypotheses. A high
score cannot by itself license changes to units, allowed measurements,
requested forecast targets or other rules of the experiment.

## 1. What the graph and the design imply

Let the noise-free output $m_e(t)$ be determined by the initial preparation,
context, supplied histories up to $t$, and a shared dynamical system with a
unique solution. Assume the declared shared preparation actually holds,
including any otherwise hidden starts. We allow known common initialization
maps. Match their arguments. Denote the queried input by $u$. The other
histories include every prescribed auxiliary, even those responding to $u$ in
the original apparatus. The question is conditional on those histories.
It need not answer a question about the **total** response to an intervention
that also changes the auxiliaries.

| Class | Scientific statement about allowed interventions | One implication for two events at the same time with matched context |
|---|---|---|
| N | Changing $u$ alone never affects the output | Outputs agree regardless of the supplied $u$ |
| C | Some changes matter, but only the current value can matter | Outputs agree whenever current values of $u$ agree |
| H | At least one effect of earlier $u$ can persist at equal current values | Agreement is still necessary if entire supplied histories agree |

For the ordered tests the first null is N. The second is the union N or C.
Use exactly the interventions and target type in the scientific question.
An instantaneous readout can depend on the current input. A continuous state
cannot jump in response to a step in its derivative. A state using $u$ in its
own ODE can itself carry memory. No explicit new latent coordinate is needed.
A graph with no path implies N under these assumptions. A path through a
dynamic state permits H, but a zero coefficient or cancellation can suppress it.
Our graph labels in the proper continuous prior have active terms almost
surely. Truth in the independent controls refers to counterfactual behavior.

All five wordings are *queries* on this same experiment. For example, when
the remaining set is $\{C,H\}$, a ban on any effect conflicts with the data,
an omission suggests requiring a response, a requirement for an effect is
supported and a choice between current and historical influence remains open.
When only H survives, the restriction to current influence is challenged too.
When all survive, report the competing explanations. An original requirement
for an effect could itself be wrong if the true class is N. This one-sided
procedure **cannot establish absence**. If arbitrary weak nonzero effects
are allowed, their Gaussian distributions approach a null distribution in
total variation. A rule removing every active explanation with probability
at most $\alpha$ under each such alternative can do so with probability at
most $\alpha$ under the limit. Specify a minimum relevant effect and a design
covering it before asking for a certificate of practical absence.

### Geometry of a matched experiment

Use separate groups of *whole* events A for constructing fitted predictions
and B for assessment. Condition on A and both fixed designs. In B, group
measurements by time, exact observed starts, initial inputs and fixed
covariates, and complete prefixes of all remaining histories. Refine each
group first by the current queried value, then by its earlier history.
For a split between $s$ previous events and $t$ new events, use
$(\bar y_s-\bar y_t)/\sqrt{1/s+1/t}$. The successive weighted differences
span the new mean directions, one per additional child. They are orthogonal
because earlier differences sum to zero within a later block. Duplicates
produce no spurious extra direction. Call the first block $X$ and the second
$Z$. $X$ compares current levels but need not isolate an instantaneous
mechanism because the past can also differ. $Z$ isolates history dependence
under the stated assumptions. The test does not treat all pairwise
differences as independent observations.

For known positive definite Gaussian measurement covariance, whiten the
stack in **Z then X order** by a lower triangular inverse square root of its
covariance. This cannot feed unrestricted current differences into Z. With
dimensions $p,q$, the implications become
$$
 N:\quad (X,Z)\sim\phi_p\phi_q,\qquad
 N\cup C:\quad Z\mid X=x\sim\phi_q ,
$$
where $\phi_j$ is the standard Gaussian law in dimension $j$. The code uses
a common known measurement SD and, where specified, a stationary correlation
within each event. Post-start errors across events are independent. Exact
inputs, shared starts and an exogenous design enter the conditioning. An
uncertain initial reading reused as an exact covariate need not preserve
these implications. Model its joint error or abstain.

## 2. Where the proposed model enters

For a model $M$ with parameters $\theta$, let $m_{M,\theta}(D)$ be its
forecast at a known design $D$. The posterior predictive is the integral
of the observation law about this forecast against $p(M,\theta\mid A)$.
For class $h$ write its conditional predictive density as $q_h(B\mid A)$.
Then
$$
 P(h\mid A,B)=\frac{P(h\mid A)q_h(B\mid A)}
 {\sum_j P(j\mid A)q_j(B\mid A)}.
$$
For a statement permitting classes $S$, sum their masses. The log Bayes
factor from B alone equals the difference in log odds between the full
posterior and the A posterior. This explicitly depends on the proposed
equations and their parameter distributions. Multiplying probabilities
of overlapping clauses counts the same observations repeatedly. The
statement itself contributes no independent evidence in this study.
See also [the alternative with a reliability model](PHASE_C_SPECIFICATION_EVIDENCE.md).

**Computed model.** Subtract the shared start, normalize time to the unit
interval, and normalize each supplied signal by the maximum absolute
departure from its start using both *designs*. Leave an unchanging signal
at zero. Write $v$ for the other input and $L_r(f)$ for the solution of
$\dot z=r(f-z)$, $z(0)=0$. For held inputs the exact update is
$z_{j+1}=z_j+(1-e^{-r\Delta t_j})(f_j-z_j)$. Define $F(v)=(v,v^2,\tanh(2v))$
and $G(u,v)=(u,u^2,\tanh(2u),uv)$. The broad bank is linear in coefficients.

$$
\begin{aligned}
m_N &= \beta_t t + \beta_v^\top F(v)
               +\textstyle\sum_{r\in\{1,4,16\}} \gamma_r^\top L_r(F(v)),\\
m_C &= m_N + \beta_u^\top G(u,v),\\
m_H &= m_C + \textstyle\sum_{r\in\{1,4,16\}} \eta_r^\top L_r(G(u,v)).
\end{aligned}
$$

Each block has independent centered Gaussian coefficients totaling one
unit of variance across its components, pooling rates within a block.
The external control uses a unit of twice the supplied SD for the prior
standard deviation. The smaller menu retains levels and rate 4. The
incomplete menu omits H. Class masses are equal over the included models.
All scale choices precede the assessment, including the external design
normalization. The small model bank is for this assessment study. It does
not replace the frozen forecasting method.

With prior scales absorbed into a loading matrix $L$, whitened fitting
features $L_A$ and whitened fitting response $a$, augment $L_A$ with
the identity before computing a thin QR factorization $[L_A;I]=QR$.
Let $s=Q_A^\top a$. The posterior coefficient is distributed as
$R^{-1}(s+\xi)$ with $\xi\sim N(0,I)$. The log evidence relative to
noise alone is $-\sum_i\log|R_{ii}|+\|s\|^2/2$. Compute the same expression
on the two panels together to update the posterior once. Any contrast
of B with whitened features $L_*$ has predictive mean $L_*R^{-1}s$
and covariance $I+(L_*R^{-1})(L_*R^{-1})^\top$. These formulas follow
by completing the square in the prior and likelihood. They integrate
over the uncertain coefficients. More general equations
can supply simulations or other scores to the tests below. Exact Gaussian
integration does not extend automatically to a nonlinear parameterization.

**Calibration claim.** If the full joint law is the one generating the
data, $P(h\mid A,B)$ is calibrated by iterated expectation. For any issued
vector $r$ and true conditional class probabilities $p$ the expected
three-class Brier loss is $1-\|p\|^2+\|p-r\|^2$. This follows by expanding
$\|r-e_h\|^2$. It gives the cost of using a wrong posterior.
A deterministic disclosure rule based only on the evidence preserves
conditional calibration when the full joint law is correct. A different
prevalence, effect-size distribution, process family or noise law can break
it. An adequate residual test cannot certify the prior.
[Proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
provide the general background.

## 3. A finite ordered test guided by the posterior predictive

Let $\alpha=k/n$. The study uses $\alpha=0.025$ for rejecting scientific
restrictions. Draw $n$ rows of independent standard $X_i$, and for each
row draw $n$ fresh independent $Z_{ij}$ from the standard Gaussian.
Insert the observed $X,Z$ at $i=1$ and $(i,j)=(1,1)$ in place of one
row coordinate and one cell coordinate. All other simulated coordinates
are independent of the evidence. No history draws are reused across rows.
Rank using two nonnegative likelihood ratios
$$
 a_i = \pi_C\,q_C(X_i)/\phi_p(X_i),\qquad
 b_{ij} = \pi_H\,q_H(X_i,Z_{ij})/
       [\phi_p(X_i)\phi_q(Z_{ij})].
$$
Here $q_C$ has standard independent $Z$ and $\pi$ are A-updated masses
conditional on an effect. We mix 90% of those alternatives with two
5% diffuse alternatives. One inflates the variance of X by
$4/\sqrt{p}$, the other inflates that of the combined vector by
$4/\sqrt{p+q}$. An empty block contributes a unit density ratio. These
terms enter the working alternatives only. If H was omitted, its diffuse
component still competes. No missing class is assigned a scientific prior
by this operation.

| Step | Action on the table |
|---|---|
| 1 | Mark the largest $k$ values of $b$ in each row, with marker $m_{ij}$. |
| 2 | Select the largest $kn$ values of $a_i+(1+m_{ij})b_{ij}$ in the whole table. |
| 3 | If the observed cell is unselected, retain N,C,H. If selected, exclude N. Exclude C too only when the cell is also marked. |

With no history contrasts the procedure never excludes C. If neither
contrast exists, it excludes nothing. The implementation drops boundary
ties and near ties, and never breaks them using the observed position.
The error guarantee holds for real-arithmetic exchangeable draws with
equivariant conservative handling of ties. The exact reward comparison
below takes tie-free rankings or symmetric randomized tie breaking.
Pseudo-random seeds make the experiment reproducible. The probability
guarantee averages over independently drawn reference randomness and
measurements. A particular fixed pseudo-random file can have different
conditional performance.

### Theorem 1. Simultaneous protection for all five readings

For a fixed system and a valid measurement law as above, conditional on A
and design, the chance of removing its true response class is at most
$\alpha$. This holds even if the predictive equations are all wrong.

*Proof.* Under N the table law is invariant to permuting rows and independently
permuting cells within each row. This group moves any cell to any other.
At most $kn$ of $n^2$ cells are selected. Under C, condition on the observed
X and all other rows. Every history assignment in the observed row is
exchangeable. At most $k$ of the $n$ can remove C. Under H the truth is
never removed. A false exclusion-based conclusion for any of the five
queries implies that the one surviving set lost the true class. This
argument uses one experiment, without five independent error charges.
A separate target, driver or repeated assessment needs a separate joint
error plan. $\square$

**Family warning.** On both whitened panels project off the
predeclared largest feature span. With $d$ measurements and projector
rank $r$, the residual squared norm has the $\chi^2_{d-r}$ law when the
true mean lies in that span. This follows from an orthogonal rotation.
Extra QR completion directions on deficient designs enlarge the null.
No residual dimensions means no warning. Spend 0.025 on this independent
*question*, without assuming its statistic independent of the path test.
By a union bound a false exclusion or false warning costs at most 0.05
when both models of the observations are applicable. The residual guarantee
is over both panels. It need not hold conditional on observed A. Withhold
probabilities for an incomplete bank, a missing block of comparisons,
a family warning or no noise law. A warning can reflect the observation
law, the dynamics or initialization. It cannot uniquely diagnose a cause.

### Theorem 2. Best joint allocation and finite-simulation loss

Count one unit for establishing an effect under C or H and one additional
unit for establishing a history effect under H. Equivalently the utility
is the number of true exclusions, scoring the first correct exclusion
even if a later one was wrong. Report false exclusions separately.
Assume both contrast blocks are available, with exact rankings and symmetric
randomization at ties. Conditional on the fitted alternative, the table rule maximizes the
expected utility among permutation-equivariant rules with the same two
hard table capacities and nested decisions.

*Proof.* Randomize the special location uniformly. Against an all-null
reference table, the density for a special location $(i,j)$ under the
current-only alternative is proportional to $a_i$ and under the history
alternative to $b_{ij}$. Thus selecting a cell earns $a_i+b_{ij}$ and
assigning a second exclusion earns another $b_{ij}$, up to a common
positive factor. Fix the number $r$ selected in a row. Since $a_i$ is
constant, the best assignment selects the largest $r$ entries of $b$
and doubles the first $\min(r,k)$. Its successive marginal gains are
nonincreasing. Taking the highest $kn$ marginal gains across rows solves
the joint allocation. This also proves that adding the bonus can never
hurt **the assumed mixture's expectation** under exact ranking. An advantage
on different physical systems does not follow. $\square$

**Comparison to unlimited computation.** Consider randomized decisions
$D(X,Z)\in\{0,1,2\}$ using these contrasts with
$P_N(D\ge1)\le\alpha$ and $P_{Z\sim\phi_q}(D(x,Z)=2)\le\alpha$ for every
$x$. This is a conditional class of competitors. A method using other
measurements or weaker average constraints is outside the comparison.
Assume both blocks are available. Let $V^*$ be the supremum of expected
utility under the working mixture. An ideal solution would mark the
upper $\alpha$ null tail of $b(x,Z)$ at each $x$ and select the upper
$\alpha$ null tail of $a(X)+(1+\mathrm{mark})b(X,Z)$. The row exchange
argument above also works for integrals, by filling equal-probability
pieces in descending order and randomizing at boundaries.

Write $V_n$ for the finite table value in real arithmetic, allowing full
symmetric randomization at exact ties. Then
$$
  \tfrac12 (c_n+c_n^2)V^* \le V_n \le V^*,\quad
  c_n = 1-(1-\alpha)P\{\mathrm{Bin}(n,\alpha)=k\}.
$$

*Proof.* The upper bound follows by viewing the table as a randomized
decision conditional on the observed cell. Theorem 1 gives both constraints,
including the bound for fixed $x$. For the lower bound, apply any feasible
ideal comparator independently to each cell (fresh decision randomness).
Cap the first exclusions uniformly at $k$ **per column**. Independently
cap second exclusions uniformly at $k$ **per row**, retaining a second
only if its first survived. This gives a feasible table. Column alignment
may be randomized within rows. Alternatively, the table maximum dominates
every feasible allocation pointwise, including one with fixed columns.

Conditional on a distinguished cell's coordinates and its proposed first
exclusion, the other $n-1$ cells in its column are independent null
draws. At most a $\mathrm{Bin}(n-1,\alpha)$ count in stochastic order
competes with it. Its retention probability is at least
$$
 E\min\{1,k/(1+\mathrm{Bin}(n-1,\alpha))\}=c_n.
$$
To see the equality, split at $k$ and use
$kP(B=j)/(j+1)=P(Y=j+1)$ for
$B\sim\mathrm{Bin}(n-1,\alpha)$ and $Y\sim\mathrm{Bin}(n,\alpha)$.
The expression becomes $P(B<k)+P(Y>k)$, which is
$1-(1-\alpha)P(B=k)$, with $P(B=k)=P(Y=k)$.
In the distinguished row, conditional on its $x$, the other history
draws are independent null draws as well. The conditional constraint
gives the same retention bound for a proposed second exclusion. Its
competitors use disjoint randomness from the other rows in the column.
The joint survival probability is at least $c_n^2$. If the two expected
reward components are $v_1,v_2$, then $v_2\le v_1$ by nesting and
$c_nv_1+c_n^2v_2\ge(c_n+c_n^2)(v_1+v_2)/2$. Apply Theorem 2 and take the
supremum. $\square$

| Grid | First component retention in the proof | Joint survival floor | Bound on total value relative to $V^*$ |
|---|---:|---:|---:|
| 200 by 200 | 82.67% | 68.35% | **75.51%** |
| 400 by 400 | 87.65% | 76.82% | **82.23%** |

These are worst-case **fractions of expected utility**. They are neither
absolute detection rates nor per-mechanism guarantees. The proof does
not require estimating a transition kernel. At fixed $\alpha$, the central
binomial mass is $O(n^{-1/2})$, so the value bound converges to one.
For a changed joint alternative within total variation $\delta$ of the
working mixture, a [0,2]-valued reward changes by at most $2\delta$.
Writing $r=(c_n+c_n^2)/2$, the same policy thus earns at least
$rV^*_{\rm changed}-2(1+r)\delta$. There is no assumption that $\delta$
is small on the external systems. Conservative numerical tie handling
can forgo utility without increasing the idealized exclusion capacity.

### Design limit independent of the fitted family

Under a fixed true Gaussian mean in whitened coordinates $(\mu_X,\mu_Z)$,
a level-$\alpha$ test based on these coordinates cannot have more power
against N than
$$
 \Phi\big(\Phi^{-1}(\alpha)+\sqrt{\|\mu_X\|^2+\|\mu_Z\|^2}\big).
$$
For the second decision under the conditional constraint the bound uses
only $\|\mu_Z\|$. The simple Gaussian shift likelihood is monotone in the
scalar projection along the mean shift. Among rejection sets of given null
mass the highest likelihood ratios give maximum alternative mass. Apply
this at each $x$ for the second decision. This gives both formulas, including
the no-information limit at zero shift. Only an evaluator with the true
mean can compute these oracle bounds. If two different classes have identical
observation laws, a comparison cannot identify the class by better fitting.
For a pair of equally likely indistinguishable labels, every probabilistic
prediction has average three-class Brier loss at least $1/2$ on that pair.
The statement concerns the expectation over the common law.

## 4. If time correlation is unknown

Assume instead that after conditioning on A and the exogenous design,
the joint distribution of **whole measurement-error vectors** is invariant
to permuting events within each block of equal complete other histories
and equal preparation. Temporal dependence is allowed. A known marginal
scale does not imply this symmetry.

1. Keep only groups where a driver prefix differs. Within groups, center
   whole vectors at each retained time. For the memory comparison keep
   just times with earlier differences and the same current level across
   the entire group. The masks and groups depend only on design.
2. Permute event assignments jointly over all retained times. Compute
   the working likelihood ratio of H on the memory coordinates alone
   for each assignment. Mark at most $\lfloor\alpha G\rfloor$ out of $G$
   assignments. No other coordinates may enter this gate.
3. On all eligible times rank $a+(1+\mathrm{mark})b$ as above, using
   A-only weights and coefficient distributions without a diffuse reserve.
   Allow at most $\lfloor\alpha G\rfloor$ effect decisions. The observed
   assignment must pass both gates to exclude C. Return no posterior.

**Proposition 3.** The probability of removing the true class is at most
$\alpha$ under event exchangeability, for any fixed A-fitted scores
satisfying the masking rules above.

*Proof.* Under N the observed assignment is uniform on the orbit, counting
group elements with multiplicity. Both masks and both scores are taken
along the same orbit. At most the capacity can exclude N. Under C the
memory data alone are invariant and at most the capacity can be marked
there. The full decision can only reduce this number of false memory
claims, even if the two data blocks are correlated arbitrarily. H always
survives. When the orbit is large, randomly transform the observed data
by an independent uniform group element to represent its null law.
The identity and independent uniform draws acting on this randomized
representative give exchangeable assignments. This proves the same
bound for the identity plus 399 random permutations. The latter bound
averages over the random permutations as well as the data. It need not
hold for a fixed list. $\square$

For an exact orbit with a **fixed** memory gate, using exact ranks with
symmetric randomization at ties, the effect ordering is optimal among rules
using only the same centered, masked contrasts and the same overall capacity
under the projected working Gaussian alternative. Sum assignment rewards
conditional on that orbit. The projected null working density is constant
there. Taking the largest values maximizes the sum. A competing rule with
access to group means or discarded observations could update its coefficient
distribution and choose a different assignment. The memory-only ordering
also maximizes its own ungated power on the restricted memory coordinates
under its projected working model.
This does not establish global optimality of both gates together under
arbitrary dependence. With fewer than 40 possible permutations, the
nonrandomized rule at 2.5% cannot reject. Repeated histories can produce
additional ties. Forty is necessary and need not suffice.

## 5. Relation to previous work and costs

The previous [single-rank study](PHASE_C_GRAPH_RANK.md) and
[conditional graph evidence](PHASE_C_GRAPH_CONDITIONAL.md) treated
individual constraints, closure and disjoint paired signs. Here the
graph creates **two nested restrictions**, allowing a coupled allocation
and a joint value bound. The second rule replaces sign unanimity with
whole-event rankings while keeping the two null implications separate.

Monte Carlo tests and nuisance parameters have a substantial literature,
including [Dufour](https://doi.org/10.1016/j.jeconom.2005.06.007).
For sequential control see [Goeman and Solari](https://doi.org/10.1214/10-AOS829).
For optimal multiple testing under explicit criteria see
[Rosset, Heller, Painsky and Aharoni](https://arxiv.org/abs/1804.10256).
The permutation argument builds on the invariance and random-assignment
principles in [Hemerik and Goeman](https://pmc.ncbi.nlm.nih.gov/articles/PMC6405018/).
These are antecedents. No general priority claim is intended.

For $m$ observations and $d$ basis coefficients, a tall Gaussian update
costs $O(md^2+d^3)$ per family. The extra rank allocation uses selection,
not a full sort. It takes $O(n^2)$ time once scores exist. Sampling and
evaluating compressed Gaussian ratios takes $O(n^2(d^2+1))$ time and
$O(n^2(d+1))$ working memory with the current vectorization, after
design and factorization. The correlated Gaussian branch also factors
the covariance of the contrast rows, with cubic worst-case cost in their
count. The permutation variant uses $O(Gmd)$ for dense applications of
prepared likelihood factors and $O(Gm)$ for the replicated measurements.
Here $G$ is the number actually scored, capped through random sampling.
These costs concern an assessment of one input and output. They exclude
generating or refitting an arbitrary ODE bank.
