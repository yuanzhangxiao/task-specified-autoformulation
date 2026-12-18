# Experiment D2 · Replacing cell division clocks with stochastic driver counts

The reduced population model tracks **one integer per driver class**. Keeping
random births, losses and mutation events recovered the characteristic early
peak and suppression, the clustering of late expansion times, the population
size effect and the possibility of extinction. On four new simulation settings,
the error in mean driver fractions fell from **8.49 to 1.92 percentage
points** compared with the earlier two-variable ODE. In the most demanding
combination of parameters the reduced model still predicted too few cells
with four or more drivers near age 100.

This is a mathematical comparison against synthetic cell populations. We
used no European incidence, diagnosis, blood or individual patient data in
this work. The results say how much of the chosen simulation the approximation
preserves. They cannot establish the true timing of selection in human tissue.

## Reference, objective and separation

The [original D report](DEGREGORI_REDUCTION.md) describes our independent
implementation of the [Rozhok and DeGregori paper](https://elifesciences.org/articles/39950)
and [MATLAB supplement](https://doi.org/10.7554/eLife.39950.015). We use
its weekly driver-by-clock population histogram as the reference. With the
published rules, the cell's current clock and the known calendar determine
its last division time and stored fitness for cells descended from the
initially wild-type population. Neutral mutations do not affect those rules.
Independent division and retention events can therefore be summed as binomial
draws in each group, conditional on the group counts at each step. This
aggregation preserves the transition law for the specified driver-count
outputs, up to numerical precision. It does not preserve individual identities.

**Use the full histogram when rare lineages or late multi-driver frequencies
matter.** It retains the actual renewal clocks, the effect of recent
population fluctuations on division and the fitness last assigned to each
group. It is the natural fallback for these observables. Neither version
simulates clinical diagnosis.

D2 compares four count models with the same state size. We examined the
earlier D results and piloted the variants on the D development data. We
then simulated 256 populations per training or validation setting per variant,
without numerical parameter fitting. The prespecified choice for the recorded
run was the lowest validation root mean squared error (RMSE) in mean fractions,
breaking ties by training RMSE. Development was exploratory. The same annual
ages 0–100, nested fractions with at least 1, 2, 3 or 4 drivers, and scenarios
within a split have equal weight. First compute each individual's fraction,
then average individuals. The fractions in a given population overlap.

| Model | Training RMSE | Validation RMSE | Validation error in standard deviations |
|---|---:|---:|---:|
| Geometric division clock | 7.85 | 6.36 | 3.38 |
| Renewal timing, geometric noise | 2.68 | 5.42 | 4.06 |
| Renewal timing and projected noise | 1.80 | 2.11 | 2.06 |
| Same with delayed fitness update | 1.67 | 1.75 | 2.24 |

The last column is the RMSE of the difference in across-population standard
deviations. All errors here and below use percentage points. The last variant
won on mean trajectories. Its dispersion was less accurate on validation
than that of the third candidate.

We froze the four new settings and model choice before computing the new
reference trajectories. Each uses 100 independent full simulations and 512
independent D2 histories. The earlier six test scenarios were already visible
when developing D2, so we report them separately as a retrospective check.
The original ODE comparator uses the previously frozen four-driver cap,
mutation gain 1 and selection gain 0.6 throughout.

## The count process

The [implementation](../scripts/deg_finite.py) is stochastic and discrete in
weekly time. It keeps counts $n_k$ of cells with exactly $k$ drivers for
$k=0,1,\ldots$. It allocates a new class on demand. No driver count cap or
individual division clocks enter the state. We use the same capacity schedule
and initial counts as the reference and estimate each week's nominal division
interval $c$ from the preceding capacity. We interpolate the following
coefficients between integer intervals. The approximation assumes the
division clock distribution has had time to equilibrate locally.

### Reproductive value and the effective division rate

Immediately after a division the reference starts the next week's clock at
2. Let $j$ count completed weeks since then, starting at 0. For a fixed
interval $c$, define the conditional division probability, probability of
reaching that clock without division, and distribution of interdivision
times $L$ by

$$
h_j=\Phi\bigl(8(j+2-c)/c\bigr),\qquad
A_j=\prod_{i<j}(1-h_i),\qquad
P(L=j+1)=A_j h_j .
$$

For the coefficient calculation we force division at $j=2c+1$, in the
extreme Gaussian tail. These calculations only use the reference clock
rule. Let $q$ solve the binary renewal equation
$2\,E[q^L]=1$. This is the per-week survival probability that would give
stable expected abundance in the neutral, fixed-interval population.
The unconstrained weekly growth rate is $g=1/q-1$.

Define $T=2\,E[Lq^L]$. This is the mean interdivision time weighted by
contribution to future generations. The effective probability of advancing
one driver class in a week is $u=\mu/T$ for per-daughter mutation probability
$\mu$. For example, removing a fraction $\epsilon$ of offspring from the
parent class changes the renewal equation to
$2(1-\epsilon)E[q(\epsilon)^L]=1$. Differentiating at zero gives
$d\log q/d\epsilon=1/T$. We use the resulting first-order approximation
for mutation. At an interval of 40 weeks, $1/T$ is 0.02875 per week,
whereas the simple geometric rule gives 0.04878.

Let $x_j$ be the stable age proportions, proportional to $A_jq^j$, and
$v_j$ be reproductive value at that clock. Normalize so that
$\sum x_j v_j=1$. Then

$$
v_j=q\,[2h_jv_0+(1-h_j)v_{j+1}] .
$$

The reference draws the number of surviving daughters after division and
retains one cell or none when there is no division. Conditional on clock $j$,
the variance of the resulting reproductive value has two contributions,
one from retention and one from whether division occurred. Averaging gives

$$
B=\sum_j x_j\left[
q(1-q)\{2h_jv_0^2+(1-h_j)v_{j+1}^2\}
+q^2 h_j(1-h_j)(2v_0-v_{j+1})^2\right].
$$

At $c=40$, $B=0.02059$. The selected variant also uses a mean lag
$\ell=\sum_j j x_j v_j$ of about 17 weeks there. This approximates retaining
the original fitness until division. The [tests](../tests/test_deg_finite.py)
recover these coefficients independently from left and right eigenvectors
of the division matrix.

### Weekly updates and competition

At week $t$ use fitness $w_k=(1+s(\max(0,t-\ell)/52))^k$ under the
given annual selection function $s$. For capacity $C$, set each class's
expected number of descendants per cell before mutation to

$$
m_k=1+\delta_k=\min\left(1+g,\,\frac{C w_k}{\sum_i n_iw_i}\right).
$$

This is a mean-field approximation to thinning after division. Relative
fitness changes every class's share through the common denominator. For
each cell let $J$ be its surviving descendant count. Set

$$
b_k=\min(1,\max(|\delta_k|,B+\delta_k^2)),\qquad
P(J=0)=\tfrac12(b_k-\delta_k),\quad
P(J=1)=1-b_k,\quad
P(J=2)=\tfrac12(b_k+\delta_k).
$$

This preserves the desired mean and chooses the closest feasible variance
to $B$ on the support $0,1,2$. Two binomial draws per class implement the
multinomial outcomes. Each surviving descendant advances one driver class
with probability $u$. A class with no members and no incoming mutations
stays empty. The expected number of new class-$k$ entrants from mutations
given the counts is $u m_{k-1} n_{k-1}$ per week. This differs from both
the change in class size and the accumulated number of carriers. Interpreting
any of them as diagnoses requires an additional observation model.

The first control uses $g=1/c$, $u=2\mu g/(1+g)$ and the variance
$2g/(1+g)^2$ of a binomial division then thinning process in neutral
equilibrium. The second uses the renewal growth and mutation rates and keeps
that variance formula. The third substitutes $B$. The first three all
take $\ell=0$. These controls use the same moment-matching update.

The projection ignores the transient distribution of initial clocks, the
exact dependence of division on realized pool size, and associations between
driver counts, clock ages and stored fitness. Even with the correct neutral
moments, exact equivalence to the original stochastic process would require
more information.

## New simulation settings

The original reference uses 10,000 adult capacity, 40-week adult interval,
$\mu=0.001$ and $s(a)=0.01[\operatorname{logistic}(0.1456(a-50))-0.4]$.
In the table, a midpoint change translates this selection schedule. The
weaker schedule has midpoint 60, scale 0.006 and offset −0.25 inside the
brackets. The combined setting changes capacity, interval and mutation rate
together, leaving the selection schedule unchanged.

| New condition | ODE RMSE | D2 RMSE | Full ages reaching 10% for 1+, 2+, 3+, 4+ | D2 ages |
|---|---:|---:|---|---|
| Midpoint 40 | 6.60 | 1.96 | 50, 57, 62, 69 | 50, 57, 63, 70 |
| Midpoint 60 | 6.77 | 1.08 | 70, 77, 82, 90 | 70, 77, 83, 90 |
| Weaker selection | 6.25 | 1.43 | 66, 75, 81, 89 | 66, 75, 82, 91 |
| Capacity 20,000, 50 weeks, $\mu=0.0003$ | 12.64 | 2.77 | 66, 74, 82, 92 | 66, 73, 84, 94 |
| Pooled | **8.49** | **1.92** | | |

Each age is the first annual census where a mean fraction reaches 10%.
All 16 event ages were within two years. RMSE on standard deviations
was 1.34 points. Mean total variation over the five disjoint classes
0, 1, 2, 3 and 4+ was 1.61 points. The RMS sampling contribution to errors
in estimated means, using the sum of each model's sample variance divided
by its cohort size, was approximately 0.92 points.

**Where accuracy breaks down.** At age 100 in the combined setting, the
mean 4+ fraction was 42.12% in the full simulation (Monte Carlo standard
error 3.57 points) and 28.48% in D2 (1.37 points). The difference was
−13.64 points (standard error 3.83). This was the largest absolute
difference among all 1,616 fresh setting, age and threshold combinations.
A pointwise Welch 95% interval of −21.21 to −6.07 would ignore that selection.

For a [post-hoc simultaneous check](../scripts/deg_finite_precision.py)
we resampled whole histories independently within each setting and model,
with replacement, using 5,000 draws and seed 526401. At each draw we took
the maximum absolute error of the centered differences across those 1,616
coordinates. Its 95th percentile was 9.29 points. The resulting approximate
simultaneous interval at the largest discrepancy was **−22.94 to −4.35
points**. The residual exceeds the estimated Monte Carlo noise in this
comparison. These intervals condition on the selected models and scenarios.
They do not include selection uncertainty across model families, structural
uncertainty about the reference or uncertainty about human biology.

## Retrospective check on earlier D behaviors

We reused the 50 reference histories per D setting, then generated 512
independent D2 histories per setting. The mean fraction RMSE was 1.01
points, compared with 9.06 for the two-variable ODE. The estimated sampling
contribution alone was 1.25 points. The observed RMSE can fall below this
quantity by chance, so these particular data cannot resolve a small residual
bias reliably.

| Earlier setting | ODE RMSE | D2 RMSE | Full ages at 10% for 1+, 2+, 3+, 4+ | D2 ages |
|---|---:|---:|---|---|
| Midpoint 50 | 6.93 | 1.35 | 60, 67, 73, 80 | 60, 67, 73, 80 |
| Constant advantage | 3.64 | 1.06 | 9, 36, 59, 79 | 8, 38, 59, 80 |
| Midpoint 70 | 4.32 | 0.40 | 80, 87, 93, 100 | 80, 87, 93, 100 |
| Tenfold lower mutation rate | 17.38 | 1.14 | 69, 82, 95, unreached | 69, 81, 98, unreached |
| Fivefold larger capacity | 5.14 | 0.46 | 60, 67, 71, 77 | 60, 67, 71, 77 |
| Sixty-week adult interval | 9.16 | 1.22 | 62, 69, 76, 84 | 62, 69, 76, 84 |

* **Early rise, suppression and eventual expansion.** For midpoint 50, the
  highest 1+ mean through age 15 occurred at age 5 in both simulations,
  with 3.56% in the full reference and 3.95% in D2. The minimum from 15 to
  45 was 0.80% at age 32 and 0.81% at 31 respectively. The older ODE gave
  7.98% at 6 and 2.64% at 34. These are simulated cell fractions.
* **Synchronization across driver counts.** The span between the 1+ and 4+
  crossings changed from 70 years under the specified constant advantage
  to 20 years under shifting selection. D2 gave 72 and 20 years. The
  constant and shifting schedules also differ in strength. This comparison
  alone cannot attribute the whole contrast solely to age dependence.
* **Finite population size.** Increasing the capacity by five moved the 4+
  crossing three years earlier in both simulations. Independent resampling
  of whole histories gave 95% percentile intervals of −5 to −1 years for
  the reference and −4 to −2 for D2. Averaged over all ages, the 4+ mean
  increased by 3.77 and 4.56 points respectively. The earlier ODE has no
  dependence on absolute size.
* **Life history.** Moving the assumed selection schedule by 20 years moved
  the first 1+ crossing by 20 years in the original settings and in the new
  40-to-60 experiment. We supplied both models with the age-dependent
  fitness function. This tests their response to shifted physiological
  aging. It does not derive a species' aging schedule from lifespan or
  reproductive ecology. Independent cross-species comparisons would need
  species-specific tissue dynamics or physiology, denominators and incidence
  under comparable diagnostic protocols.

### Extinction with recurrent mutation switched off

In this separate assay a single mutant starts among 299 wild-type cells.
With no new mutations, zero descendants is an absorbing event. We compared
2,048 D2 histories per setting with the existing 500 reference histories
per setting. The intervals are individual 95% Wilson intervals for the
simulation probability conditional on each model.

| Schedule | Lost by age 1, full / D2 | Lost by 100, full (interval) | Lost by 100, D2 (interval) |
|---|---|---|---|
| Midpoint 50 | 88.6% / 86.4% | 100% (99.24–100%) | 99.85% (99.57–99.95%) |
| Constant advantage | 82.6% / 85.9% | 91.2% (88.39–93.38%) | 92.82% (91.62–93.86%) |
| Neutral | 81.4% / 84.8% | 91.4% (88.62–93.55%) | 93.95% (92.83–94.90%) |

D2 can lose lineages permanently. It overpredicts early losses under fixed
or neutral fitness in these samples, and the neutral loss excess by age
100 is 2.55 points. Counts alone cannot identify a particular family's
extinction when other carriers of the same mutation can appear.

## Reproduction

The [selection and checkpoint code](../scripts/deg_finite_study.py) uses
the original D data and source hashes. Recreate D using the instructions in
[the reduction report](DEGREGORI_REDUCTION.md) first if the local archives
are absent. Run in the project environment from the checkout root.

```sh
python -m scripts.deg_finite_study select
python -m scripts.deg_finite_study test
python -m scripts.deg_finite_study fresh
python -m scripts.deg_finite_study founder
python -m scripts.deg_finite_study reference
python -m scripts.deg_finite_metrics
python -m scripts.deg_finite_precision
python -m pytest -q tests/test_deg_finite.py
```

The first command freezes the winner. Later phases require that lock.
The [metrics script](../scripts/deg_finite_metrics.py) rechecks or fills
the evaluation archives. Repetition reuses hash-checked 128-history batches
with deterministic split, scheme, setting and batch seeds. The new full
references use the earlier histogram code with distinct scenario names and
the fresh split. The [local outputs](../output/deg-study/finite/) contain
the lock, metrics and precision records and integer archives indexed by
setting, with dimensions history × 101 annual censuses × 5 counts (total and
nested 1+, 2+, 3+, 4+). Each history starts at birth. These artifacts stay
out of version control.
