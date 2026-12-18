# A deterministic ODE for the probability of losing one founder

The observable here is the probability that **no descendant of one tagged
cell remains** at a specified age. A positive mean cell fraction can coexist
with frequent lineage loss. Keeping only the mean gives no way to tell
whether its value reflects many small families or a few large ones. The
additional scalar ODE addresses that distinction in the separate
[single-founder assay](DEGREGORI_FINITE.md#extinction-with-recurrent-mutation-switched-off).
It predicts a probability for a cohort of simulated tissues. It does not
generate random extinction paths or a hazard for patients.

## Assumptions and equations

Start with one carrier among 299 wild-type cells at birth. Turn off
recurrent mutations. Assume the tagged lineage stays sufficiently rare
that the rest of the pool determines competition. Its descendants evolve
independently, with per-cell division into two cells at rate $b$ and death
at rate $d$, in weeks. These rates may change each week. The following
choices use the earlier [D2 renewal calculation](../scripts/deg_finite.py)
without fitting to extinction data.

Let $C_j$ be the prescribed capacity for week $j$, $g_j$ the potential
growth per cell, $s_j$ the selection increment using the D2 division lag,
and $B_j$ the renewal variance from the neutral approximation. The
population at the previous week is approximated by its capacity. The
target mean offspring and logarithmic growth in one week are

$$
m_j=\min\{1+g_j,(1+s_j)C_j/C_{j-1}\}, \qquad r_j=\log m_j.
$$

For one constant-rate week the lineage count has mean $M$ and variance $V$
satisfying $M'=rM$ and $V'=2rV+(b+d)M$ with $M(0)=1$, $V(0)=0$ and
$r=b-d$. Each birth or loss changes the count by one, which gives the
sum of the two rates in the variance equation. Solving at one week and
setting $V(1)=B$ gives

$$
b-d=r,\qquad b+d=\frac{Br}{m(m-1)}.
$$

At $m=1$ use $b+d=B$. The code rejects incompatible moments requiring a
negative rate. These two moments do not determine the full offspring law.

For a fixed horizon $H$, let $q(u)$ be the probability of zero descendants
at $H$ for one cell present at week $H-u$. On extending the interval by a
short time at its beginning, death gives probability one, a split gives
$q^2$ and no event gives $q$. Thus

$$
\frac{dq}{du}=d(H-u)(1-q)+b(H-u)(q^2-q)
=(1-q)\big[d(H-u)-b(H-u)q\big],\qquad q(0)=0.
$$

The requested probability is $q(H)$. The [Autoformalism implementation](../scripts/deg_ode_founder.py)
validates the graph and formula and compiles the scalar ODE with the
existing trajectory engine. It applies the compiled Runge–Kutta step to
weekly inputs in **reverse chronological order**, holding the rates constant
within each week. Increasing the substeps per week from four to eight
changed probabilities by less than $2\times10^{-10}$. An [independent
test](../tests/test_deg_ode_founder.py) checks the integrating-factor solution
obtained by substituting $1/(1-q)$.

## Retrospective check

The [prior simulations](DEGREGORI_FINITE.md) used 500 full histories and
2,048 stochastic D2 histories per schedule. Each entry below gives the
percentage of lineages lost by the indicated age. The final column is
the ODE minus the full simulation, in percentage points.

| Selection | Age | Full | D2 | ODE | Difference |
|---|---:|---:|---:|---:|---:|
| Neutral | 1 | 81.40 | 84.77 | 84.30 | +2.90 |
| Neutral | 10 | 90.80 | 93.26 | 92.84 | +2.04 |
| Neutral | 100 | 91.40 | 93.95 | 93.55 | +2.15 |
| Constant advantage | 1 | 82.60 | 85.94 | 83.91 | +1.31 |
| Constant advantage | 10 | 91.20 | 92.72 | 92.16 | +0.96 |
| Constant advantage | 100 | 91.20 | 92.82 | 92.29 | +1.09 |
| Midpoint 50 | 1 | 88.60 | 86.43 | 85.83 | −2.77 |
| Midpoint 50 | 10 | 96.80 | 95.17 | 95.52 | −1.28 |
| Midpoint 50 | 100 | 100.00 | 99.85 | 99.91 | −0.09 |

All nine ODE predictions fall inside the individual 95% Wilson intervals
for the full simulations. The neutral prediction at 100 almost touches the
upper limit. Repeated ages refer to the same histories. These checks have
limited power for small differences and do not establish equivalence.
Most of the loss occurs early. Switching to positive selection later cannot
restore a family already lost. The approximation ignores dependence between
related cells due to shared competition, the exact distribution of division
clocks and the feedback of a large surviving lineage on its competitors.

## Reproduction

After creating the D2 metrics as described in the [finite study](DEGREGORI_FINITE.md#reproduction),
run `python -m scripts.deg_ode_founder` in the project environment. Run
`python -m pytest -q tests/test_deg_ode_founder.py` for the synthetic checks.
The [local run](../output/deg-study/ode-founder/) binds the equations,
source hashes, versions, schedules and endpoints. It checkpoints each
schedule and locks the three sets of probabilities before loading the
prior metrics. Replay checks the metrics digest and the frozen outputs.
No European incidence observations enter this calculation.
