# Testing a scientific claim with the ODE we actually fitted

18 December 2026 · [Original probability model](PHASE_C_SPECIFICATION_EVIDENCE.md) · [Training-only report](../output/specification-evidence-20261218/study/REPORT.html)

[Joint assessment of requirements](PHASE_C_JOINT_MECHANISMS.md) extends this pilot to automatically generated competitors, dependent claims and incorrect statements.

**Question.** Once a search has returned equations and coefficients, what would we observe differently if one proposed mechanism were absent? Can the rest of the model generate that same difference? Only the part that distinguishes the alternatives should count as evidence.

The pilot answers a restricted version of this question exactly. It does not change model acceptance, revise a public requirement or assign a probability to an entire prompt.

## What conditioning on the fitted model means

Write $M_*,\theta_*$ for the unknown data-generating system. A definite property $H=h(M_*,\theta_*)$ is already true or false if that system is known. Our proposed $R=(\widehat M,\widehat\theta)$ is a different object. It is computed from the statement $S$, training events $A$ and possibly random seeds independent of the truth. Given those inputs, the search output provides no independent observation about $H$. Repeating the fit does not produce another experiment.

**Use the fit to define the competing predictions.** Before observing outcomes on separate events $B$, freeze two sets of models around $R$, the possible adjustments to each model, their weights and a common observation protocol. Say which interpretation of a mechanism each set represents. The set without a required mechanism is allowed in the diagnostic even when it would be inadmissible as a final recommendation.

Let $X$ contain allowed initial readings and supplied signals. In each set $h$, let $\Pi_{h,A}^R$ be the distribution over equations, coefficients, allowed latent initials and observation laws after learning from $A$. Apply the **same** contrast $Z_B$ to the observations under both hypotheses. Using the full observations is an option if their joint distribution is specified.

$$
p_{h,R}(Z_B)=
\sum_{M}\int p(Z_B\mid M,\theta,X)\,d\Pi_{h,A}^R(M,\theta),
\qquad
K_R=\frac{p_{1,R}(Z_B)}{p_{0,R}(Z_B)}.
$$

$$
\underbrace{\frac{P_R(H=1\mid S,A,X,Z_B)}{P_R(H=0\mid S,A,X,Z_B)}}_{\text{updated odds}}
=
\underbrace{\frac{P_R(H=1\mid S,A,X)}{P_R(H=0\mid S,A,X)}}_{\text{odds before observing B}}
\ K_R .
$$

Here $K_R$ is a **predictive Bayes factor**. A ratio of the likelihoods of two frozen parameter vectors is the point-distribution case. Posterior odds include the starting odds. If the assertion was used to form those odds, do not count it again. For a coherent family specified from the beginning, $K_R=K(A,B)/K(A)$. If search on $A$ generated only a local comparison and we lack justified starting odds, report the conditional evidence alone. A posterior over every possible scientific explanation would require additional assumptions on unexamined models and their prior mass.

**Why split by whole events?** In a one-observation example let $Y\sim N(0,1)$ under the null. If we fit the alternative mean to the same observation, $\hat\mu=Y$, the plug-in likelihood ratio is $\exp(Y^2/2)$. It always favors the alternative except at zero and has infinite null expectation. Independent prediction after fitting avoids this error. A joint Bayesian analysis can instead use all observations once with a proper prior fixed in advance. Multiplying results from overlapping training folds is invalid.

## The ODE supplies a testable difference

Take a particular contribution in the fitted equation. Use the ODE solver to obtain the predicted observations $f_1$ with it and $f_0$ with its coefficient set to zero. The initial conditions and upstream dynamics must be treated consistently. Write $\delta=f_1-f_0$. A switch inside a nonlinear feedback loop can be compared at these two frozen endpoints. Scaling the whole response continuously requires a separate affinity argument.

In the pilot the following family is affine in the **forecasts** at fixed rates. Both explanations allow the same competing contributions $N\gamma$, for instance an instantaneous input response, a shared intercept or a different gain on another pathway. A single coefficient shared by all events produces one column. Separate event offsets would produce separate columns.

$$
Y_B=f_0+N\gamma+\eta\delta+\epsilon,\qquad
H_0:\eta=0,\quad H_1:\eta\sim\pi_A,\qquad
\epsilon\mid A,S,X\sim N(0,\Sigma).
$$

1. Choose $W$ such that $W\Sigma W^\top=I$. Compute an orthonormal basis $Q$ for the complement of the column space of $WN$.
2. Compute $z=Q^\top W(Y_B-f_0)$ and $d=Q^\top W\delta$. Both remove any common coefficient vector $\gamma$. The code applies the equivalent projection $QQ^\top$ without forming a dense complement.
3. Measure $J=d^\top d$ and $s=d^\top z$. The first is how much distinguishable signal this design provides. The second is its agreement with the measured difference. The ratio $J/\|W\delta\|^2$ reports the fraction of weighted squared response that survives the competition.
4. Under $H_0$, $z$ is standard normal. Under $H_1$ its conditional mean is $\eta d$. Subtract the two Gaussian log densities to obtain

$$
\log L_R(\eta)=\eta s-\tfrac12\eta^2 J,\qquad
K_R=\int L_R(\eta)\,d\pi_A(\eta).
$$

**A useful compression result.** Once the design and the fitted ODE are fixed, every likelihood ratio in this family depends on the observations only through one number, $s$. To see this, decompose $z$ along $d$ and orthogonally to it. The orthogonal coordinates have the same distribution under every gain and cancel. For several proposed terms with projected differences in the columns of $D$, replace $s$ and $J$ by $D^\top z$ and $D^\top D$. At most $\mathrm{rank}(D)$ independent directions can separate the terms. A proposal whose column lies in the span of its competitors adds no identifiable direction at this resolution, however different its equation looks. This suggests a way to identify redundant fitting work under the stated assumptions.

**Two ways the data cannot answer the question.** The input may never change, yielding $\delta=0$. Or competing terms may reproduce the entire response, giving $\delta\in\mathrm{span}(N)$. Either way $J=s=0$, so $K_R=1$ for every gain distribution. One should retain the starting odds. This is an exact statement about the retained contrast. Measurements in discarded directions could still distinguish explanations under tighter constraints or informative priors on $\gamma$. Near-zero numerical rank is reported separately from identical predictions.

For a fixed fitted coefficient use $\eta=1$. Then the expected log evidence is $J/2$ if the fitted prediction holds, and $-J/2$ if the term is absent. This suggests which **unused** interventions could distinguish the alternatives even before seeing their target values. For $\eta\sim N(m,v)$, completing the square gives

$$
\log K_R=
-\tfrac12\log(1+vJ)
+\frac{2ms-m^2J+vs^2}{2(1+vJ)} .
$$

If the prior is truncated to positive gains with $v>0$, multiply by the posterior positive mass divided by the prior positive mass. The untruncated posterior mean and variance are $(m+vs)/(1+vJ)$ and $v/(1+vJ)$. For $n$ observations and $p\ll n$ adjustable columns, the implementation uses a forecast per column plus a small fixed number of replays, linear-time whitening per column, and $O(np^2)$ time and $O(np)$ memory for the projection. A tangent to a nonlinear trajectory is insufficient to certify a global span.

### Worked update

Suppose a pathway gain starts at $N(0,1)$ under $H_1$, with no gain under $H_0$. Event A gives $s_A=2,J_A=3$. The fitted gain under $H_1$ has posterior mean 0.5 and SD 0.5. Event B gives $s_B=4,J_B=4$ for the unit-gain ODE response. With the fitted distribution, B contributes a factor of 4.07. Plugging in only the fitted mean gives 4.48. Event A supplied a factor of 0.824. With equal class priors and an independent positive assertion of sensitivity and specificity 0.8, the final odds are $4\times0.824\times4.07$, about 13.4 to 1, or probability 0.931. These are illustrative inputs.

### A guarantee without a cost of abstention

Condition on everything fixed before the outcomes in B. If the null holds and the projected noise has moment generating function at most $\exp(\|v\|^2/2)$ in every tested direction $v$, then

$$
\mathbb E_0[L_R(\eta)\mid A,S,X]\le 1,\qquad
\mathbb E_0[K_R\mid A,S,X]\le 1,\qquad
P_0(K_R\ge 1/\alpha\mid A,S,X)\le\alpha.
$$

**Proof.** Apply the moment bound to $v=\eta d$. The quadratic term cancels. Integrate over a distribution chosen before B, then use Markov's inequality. Gaussian noise gives equality of the expectations. Under a more general moment bound the statistic remains an e-value, while the Gaussian posterior interpretation needs the likelihood model. This is a false-support bound under the specified null, not a probability that a particular assertion is false.

Any average with nonnegative weights summing to one fixed before B inherits this guarantee under a common null. Maximizing over proposed equations after seeing B does not. A Bayesian mixture additionally needs compatible probability laws for the same observations. In the 24-rate control, if $w_j$ are the prior masses and $K_j(A)$ are the factors for A relative to the same null, use

$$
w_j(A)=\frac{w_jK_j(A)}{\sum_k w_kK_k(A)},\qquad
K(B\mid A)=\sum_j w_j(A)K_j(B\mid A).
$$

The model index and the gain are shared by both events. Do not use the uniform prior again for B. A single model with 24 alternative spellings is still one hypothesis.

**A connection to the pre-fit checks.** Suppose a deterministic check proves all null mean responses lie in a closed convex set $C$ after whitening. The alternative ODE predicts a point $a$. Project it to $c$, the nearest point in $C$, before observing B. Put $d=a-c$. Then $\exp(d^\top(Y_{\rm white}-c)-\|d\|^2/2)$ has expectation at most one under every allowed null mean $\mu$, because $d^\top(\mu-c)\le 0$ by the projection inequality. This yields a valid diagnostic for justified equalities or order restrictions. In general it is an e-value, without being the Bayes factor for a composite null. The pilot implements the affine case. It never assumes two trajectories must coincide simply because one of several inputs is identical.

## What the experiments show

### Exact calibration controls

These are simulated systems with known truth. For each draw $H$ is Bernoulli with probability 0.5, $g=0$ if absent and $g\sim N(0,1)$ otherwise. Independently given $H$, a binary assertion is wrong 20% of the time. Each of two events has its own unknown offset and a shared gain. A unit pulse acts over [1,3) and then in a separate event over [2,6). Each event has 65 measurements over [0,8] with stationary Gaussian noise of SD 0.5 and correlation $\exp(-|t-s|)$, independent across events. The measured response is $b_e+gx(t)$ plus noise, where $\dot x=k(u-x)$, $x(0)=0$. The exact pulse solution is used.

* **Known rate, 20,000 draws.** With $k=1$, statement alone, statement plus A and statement plus both events gave Brier scores of 0.1616, 0.1379 and 0.1178 respectively. A Brier score is the mean squared error of a probability forecast against the true zero or one. Among 9,954 systems with no pathway, the data alone gave $K(A,B)\ge20$ in 24 (0.24%). Assuming independent samples instead gave 2,852 (28.65%). Using $K(B\mid A)$ alone the corresponding rates were 0.12% and 21.95%. Among predictions above 90% from the combined analysis, the mean reported probability was 98.13% and the observed frequency was 98.00%. Assuming independence gave 99.28% and 72.44%.
* **Unknown rate, 6,000 new draws.** The true rate is uniform over 24 log-spaced rates from 0.125 to 8. Add an immediate input term $cu$ with $c\sim N(0,4)$ under both hypotheses. Allowing it as a competing term and averaging over rates gave false support at 20 in 3 of 2,964 systems without memory. Reporting the largest factor gave 21. Leaving out the immediate term and averaging over rates gave 847. The last procedure tests a different, inadequate null. A large factor can reflect a missing competitor. The 24 rates here are controlled synthetic alternatives, separate from Orion's proposed 24 parents.
* Updating the gain and model weights on A, then predicting B, agreed with joint integration to within $3\times10^{-14}$ in log factors. Tests also compare the projected calculation against a multivariate normal density on first differences and an independent numerical integral.

The false support bound at 20 is 5% for a valid null. The threshold is for illustration. It does not determine a forecast acceptance rule. No statement accuracy was assumed for the archived models below.

### Retrospective comparison of five fitted ODEs

These were existing fits to 12 of 16 training events. Only the four omitted training events in each split enter the score. Model selection and fitting did not use those four events, but we had seen results of prior investigations before choosing these questions. No official validation or test data were loaded. The analysis uses the actual equations and parameter vectors and conditions on the fitted upstream dynamics. It does not integrate uncertainty in all nonlinear rates or compare every topology.

The example assumes stationary Gaussian discrepancy **after** the initial reading, independent across events, with SD 0.25 times the fitting scale of the output and correlation length 0.05 times event duration. The initial readings are given exactly. Use a gain multiplier centered at 1 with SD 0.5, truncated to positive for the positive delayed contribution. The sensitivity analysis crosses SD fractions 0.1, 0.25 and 0.5, length fractions 0, 0.05 and 0.20, and gain spreads 0, 0.5 and 1. Zero length means independent samples. These working assumptions were chosen to test sensitivity and have no calibration on these benchmarks.

| Fitted model and term | Events with a changed prediction out of four | Energy remaining in example | Example $\log_{10}K$ | Minimum $\log_{10}K$ over 27 settings |
|---|---:|---:|---:|---:|
| T2-easy fold 1, additional filtered infusion into disposal | 0 | No change | 0 | 0 |
| T2-easy fold 1, delayed insulin in disposal | 4 | 2.18% | 5.51 | 1.18 |
| CSTR-hard fold 0, linear feed temperature | 2 | 78.61% | 38.78 | 8.89 |
| CSTR-hard fold 1, linear feed temperature | 3 | 61.12% | 32.78 | 7.59 |
| CSTR-hard fold 2, linear feed temperature | 0 | No change | 0 | 0 |
| CSTR-hard fold 3, linear feed temperature | 1 | 83.71% | 47.56 | 9.80 |

**T2.** Let $x_I$ be the fitted first-order filter of standardized predicted insulin, and $z$ the zero-initialized filter of administered insulin. The terminal disposal equation, with bars denoting the fitted standardization, is

$$
U=U_{ii}+2.443+2.053(a+|b|x_I+c\overline{\mathrm{EGP}}+d\bar G_p+e\bar G_t)+h z .
$$

The archived $|b|=1.196$ and $h=-0.262$. Neither coefficient feeds back into the other equations. Varying either changes the output affinely at a fixed upstream trajectory. In each comparison, project out the other readout coefficients **and allow an instantaneous predicted insulin response** as a competitor. Here $\overline{\mathrm{EGP}}$ denotes standardized EGP. Actual target histories never replace predicted insulin or glucose.

* For $h$, the input to $z$ is identically zero on all four omitted schedules. Both variants therefore agree exactly. The only administered trajectory was used for fitting. This cannot independently validate the earlier insulin response and says nothing against the other infusion paths.
* For $|b|$, only 2.18% of the squared weighted signal remains in the example after competitors adjust. Its timing still aligns with the observed residual. The weakest factor is about 15, below 20. The effect is specific to this fixed upstream model and the alternatives considered. Even a strong comparison would not establish a unique physiological mechanism.

**CSTR.** The tested term is $b_1(T_f-350)$ in $\dot T$. Hold the feedback rate and two memory rates fixed. Free the intercept, other linear and quadratic gains, memory driver gains and memory initials. The memories are linear driven equations that enter temperature additively. By superposition the temperature forecast is affine in these coefficients. In fold 2 the model also includes a quadratic feed-temperature term, but all four omitted schedules have $T_f=350$. Removing the linear term leaves every prediction unchanged. The other folds support a feed-temperature contribution within these alternatives. This does not verify the complete reactor balance.

**Scope of the diagnostic.** A term deletion with every other coefficient frozen can violate a sign constraint. In T2 it would produce a negative disposal contribution. The reference $f_0$ is an algebraic origin for a subspace. Neither a deleted equation nor an unconstrained coefficient change is admitted as a model. The projection deliberately allows a superset of the physical adjustments and discards information along those directions. This gives a test valid for the smaller null under the noise assumptions. It need not give a lower bound on Bayes factors under other priors.

## What is established and what is still research

There is prior work on [Bayesian reduction of fitted dynamical models](https://arxiv.org/abs/1805.07092), [marginal likelihood and prediction](https://arxiv.org/abs/1905.08737), [split likelihood ratios](https://arxiv.org/abs/1912.11436), [invariance and e-statistics](https://arxiv.org/abs/2208.07610) and [affine tests for convex hypotheses](https://arxiv.org/abs/1604.02576). The opportunity for Autoformalism is to compile a fallible scientific claim into competing executable equations and **certify which interventions distinguish them after compensation**. This pilot supplies a calculation, a guarantee under explicit assumptions and counterexamples. It makes no claim of priority.

For nonlinear models where only a bound on the null likelihood is available, another safe option is $e(Y_B)=p_{1,R}(Y_B)/U_0(Y_B)$ with $U_0$ a **pointwise upper bound** on all allowed null densities. Every null expectation is at most one by integrating the numerator. A pre-fit proof of unavoidable error can supply such a bound under a known Gaussian law. A failed optimizer cannot. This approach sacrifices evidence when the bound is loose. It usually does not give posterior odds.

Next, freeze the claim, competitors and discrepancy model without inspecting B. Generate legal removals and substitutions from the graph, certifying affine dependence or returning unresolved. Stress-test calibration on deliberately missing competitors, unmodeled dynamics, uncertain initial readings and incorrect specifications. A comparison of 24 fitted parents with different projected coordinates needs a common observable statistic or a common null guarantee. Averaging arbitrary per-parent posterior probabilities has no such justification.

## Reproduction

From the project root with the project environment active, the first command runs both independent synthetic studies. The second adds retrospective comparisons when the December 17 archives are available. Each run resumes by simulation and fold. Use a fresh root if inputs or code change.

~~~bash
export PYTHONPATH=src:.
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.run_specification_evidence --root output/specification-controls
root=output/specification-evidence-20261218/study
python -m scripts.run_specification_evidence --root "$root" \
  --revised output/compensation-rehearsal-20261217/verified \
  --source output/protected-rehearsal-20261217/rehearsal
python -m scripts.report_specification_evidence --root "$root"
~~~

The [evidence calculation](../scripts/specification_contrast.py) has no benchmark names. The [study](../scripts/run_specification_evidence.py) pins the archive and explicitly names the scientific questions and affine coefficients. The [simulations](../scripts/specification_simulation.py) use an independent random seed for each design. The [report](../scripts/report_specification_evidence.py) renders sealed results only.
