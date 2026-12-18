# Experiment D · Reducing a simulated population of competing stem cells

We asked how few ODE variables can reproduce the **mean fractions of cells with
at least 1, 2, 3 and 4 drivers** under different mutation and fitness schedules.
The targets are synthetic. An individual simulated with 20% mutant cells
contributes 0.2 to the first fraction regardless of the total stem cell count.
These fractions differ from the percentage of people with detectable clones
and from cancer incidence. There is no malignant or diagnostic event in the
simulation.

**Main result.** An ODE with two scalars recovered a 20-year change in the
timing of expansion when we moved the selection schedule by 20 years.
Its held-out error was 9.06 percentage points across four driver fractions.
It missed the response to changing population size and predicted too many
high-driver cells when mutations were rare.

## Reference population

The [2019 Rozhok–DeGregori paper, Figure 2 and Methods](https://elifesciences.org/articles/39950)
defines a weekly simulation of a single self-renewing cell pool.
We read [Supplementary file 1](https://doi.org/10.7554/eLife.39950.015) via
[the NLM archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC6488293.1/elife-39950-supp1.docx).
The retrieved DOCX had SHA-256
`d684c3432b3106c098d75547065efbd0d8cda2ff2fde1c73270d1f7560f088bd`.
We inspected the listing without executing the MATLAB. The independent
[Python implementation](../scripts/deg_simulation.py) follows these rules.

1. Start with 300 wild-type cells for an adult capacity of 10,000. Randomize
   weeks since division uniformly over 1, 2 and 3. Start larger pools at the
   same 3% ratio. Advance capacity with the listing's rounded weekly logistic
   increment and growth coefficient 0.007. Retention uses the capacity before
   this increment. Rounding can stop growth slightly below the nominal plateau.
2. Each week, compare the cell clock to a fresh normal threshold. Its mean
   interpolates from 3 weeks to the adult interval using the **realized** pool
   size. Its standard deviation equals the mean divided by eight. The listing
   recognizes dividing cells by the reset clock value 1. This includes
   cells initially assigned 1 even if they fail the first threshold test.
3. Replace dividing cells with two daughters. Each independently gains one
   driver with probability $\mu$. A daughter with $m$ drivers receives fitness
   $(1+s)^m$ at the current age. Nondividers retain their previously stored fitness.
4. Conditional on the resulting list, each cell independently remains in the
   pool with probability $\min(1,Cw_i/\sum_j w_j)$ for capacity $C$ and fitness
   $w_i$. The actual total can exceed capacity. Increment clocks by one.
5. Repeat for 5,200 weeks. Record nested driver counts at birth and annually.

**Why an exact reduction is available before fitting an ODE.** For these
outputs one can discard the neutral mutation counter, which never changes
transition probabilities. In a known fitness schedule, the current week
and cell clock recover the last division week for every mutant. Initially
all cells are wild type. Members of a group defined by driver count and clock
therefore share division and conditional retention probabilities. Summing
independent Bernoulli trials within each group gives the binomial draws in
the Python port. A stochastic recurrence for that histogram preserves the
transition law for driver counts, subject to numerical precision. It uses
different random draws from MATLAB. There is no claim of pathwise or empirical
replication of the paper's figures. Two populations with the same number of
mutants can have different clocks and different driver multiplicities, so
normal and mutant totals alone generally lose predictive information.

The supplement supplies an example parameter sweep with the fixed-fitness
flag on. It indexes initial size with the loop variable even when varying
mutation rate. We held that ratio fixed per Figure 2, varied one intended
factor at a time, and chose explicit scenarios. In particular our shifted
schedule is $s(a)=0.01[\operatorname{logistic}(0.0028\cdot52(a-T))-0.4]$
at age $a$ in years. The label `shift50` names the midpoint $T=50$. The sign
changes around 47.2 years. This illustrates the model's assumptions, without
inferring when selection changes in humans.

## Candidate ODEs

For each candidate the initial condition is all wild type. Let $p_k$ be the
fraction with $k$ drivers, grouping all $K$ or more in the last class.
Mutation feeds the next class. Competition changes representation relative
to the mean driver count $\bar k$.

$$
p'_k=u(p_{k-1}-\mathbf{1}_{k<K}p_k)+v(k-\bar k)p_k,
\qquad p_{-1}=0,\qquad \bar k=\sum_j j p_j.
$$

The rates per year are $u=g_u 104\mu/c(a)$ and $v=g_v 52\log(1+s(a))$.
The interval $c$ in weeks is either the adult interval or an interpolation
from 3 weeks to that interval by deterministic logistic growth from 3%
of carrying capacity. This approximates division timing, competition and
fitness updates. In particular, scaling both initial and adult sizes gives the
same fraction curves in this approximation. The size comparison tests that
consequence.

**The ODE itself simplifies.** Without a cap, these dynamics preserve a
Poisson distribution of driver counts with mean $\lambda'=u+v\lambda$,
$\lambda(0)=0$. With a cap, set $r_k=p_k/p_0$. Differentiating the ratios
cancels the mean fitness. For $k<K$, $r_k=\lambda^k/k!$. At the cap the
outgoing mutation flux disappears, so $B=r_K$ satisfies

$$
B'=u\frac{\lambda^{K-1}}{(K-1)!}+(u+Kv)B,\qquad B(0)=0.
$$

Normalizing $(1,\lambda,\ldots,\lambda^{K-1}/(K-1)!,B)$ recovers the
fractions for $K\ge2$. This gives **at most two dynamic variables** even
when there are many driver classes. At $K=1$, $B$ alone suffices. When
selection is zero, all caps also admit a one-variable Poisson tail
representation. The size convention for search uses the general capped
equations, including the neutral controls. These identities are exact for
the candidate ODE under the stated initial condition. They do not imply
equivalence to the weekly stochastic model.

## Frozen comparison

The [search](../scripts/deg_reduction.py) enumerates 28 structures from
the uncapped Poisson case or $K\in\{1,2,3,4,6,8\}$, two interval profiles
and presence or absence of selection. We fitted $g_u$ on 0.40 to 1.60 in
increments of 0.15 and $g_v$ on 0.5 to 1.2 in increments of 0.1, or fixed it
at zero. Gains are shared across scenarios. We used integrating factors and
trapezoidal quadrature at eight intervals per year, checking predictions at
sixteen. The objective is root mean squared error (RMSE), weighted equally
over all 101 annual censuses, four nested thresholds and reference settings.
We used 50 independently seeded simulated individuals per setting and split.
The default mutation probability is 0.001 per daughter and the adult interval
is 40 weeks.

| Split | Settings |
|---|---|
| Training | Fixed $s=0.001$, neutral, shift50, shift50 with $\mu=0.002$, shift50 with 25,000 capacity |
| Validation | Shift30 and fixed $s=0.0025$ |
| Test with fresh seeds | Shift50 and fixed $s=0.001$ |
| Test with new settings | Shift70, shift50 with $\mu=0.0001$, capacity 50,000 or adult interval 60 weeks, changed separately |

After fitting each structure on training only, we selected the smallest
representation within one percentage point of the best validation RMSE,
breaking ties by lower validation RMSE and then enumeration order.
The restricted grammar cannot establish global minimality.
The selection uses no measured tissue or registry data.

## Held-out checks

A fresh-context Codex proposal used a categorical grammar and received the
mechanism description without numerical results. Its four nominations all
included fitness and changing division intervals. The same structure won on
validation in the nominated subset and in the full search. We supplied the
family and derived its reduction. Codex chose structural options within it.

We froze the 28 fits and the nominated choice before scoring fresh
simulations. The four nested thresholds weight correlated summaries of the
same cells. A second metric uses the five disjoint classes 0, 1, 2, 3, 4+.
Total variation (TV) is half the sum of absolute differences between
predicted and simulated fractions in those classes at each age. The timing
check records the first annual census when the **mean** fraction reaches
10%. This gives a measure of population expansion.

All errors and TV distances below are in percentage points. A value of 9
means a difference on the fraction scale of 0.09.

| Candidate | Fitted mutation and selection gains | Training RMSE | Validation RMSE | Test RMSE | Test mean TV |
|---|---|---:|---:|---:|---:|
| D1 · cap 4, selected | 1.00, 0.60 | 4.95 | 7.38 | 9.06 | 8.40 |
| D2 · cap 6 | 1.15, 0.50 | 6.52 | 8.41 | 9.15 | 10.41 |
| D3 · Poisson | 1.15, 0.50 | 6.95 | 9.71 | 9.72 | 10.82 |
| D4 · cap 8 | 1.15, 0.50 | 6.83 | 9.37 | 9.57 | 10.72 |
| Control · cap 4, adult interval throughout | 1.60, 0.60 | 7.88 | 11.83 | 12.33 | 11.58 |
| Control · cap 4, no selection | 1.60, 0 | 33.63 | 59.12 | 32.29 | 34.78 |

The one-variable Poisson alternative had 0.66 points more error on test
than the selected model and missed the specified validation tolerance. Several gains hit a grid edge. The small differences between
candidates could depend on the search grid and simulation noise. Doubling
the quadrature resolution moved the selected model's predicted fractions by
at most 0.0014 percentage points. Pooled RMSE for the selected model was
6.51, 6.88, 10.59 and 11.24 points at the four successive thresholds.

| Test setting | RMSE, all thresholds | Simulated ages at 10% for ≥1, ≥2, ≥3, ≥4 | Predicted ages at 10% |
|---|---:|---|---|
| Shift50 | 6.93 | 60, 67, 73, 80 | 58, 68, 73, 76 |
| Fixed | 3.64 | 9, 36, 59, 79 | 4, 36, 57, 74 |
| Shift70 | 4.32 | 80, 87, 93, 100 | 78, 88, 93, 96 |
| Tenfold lower mutation | 17.38 | 69, 82, 95, unreached by 100 | 72, 81, 85, 88 |
| Fivefold larger capacity | 5.14 | 60, 67, 71, 77 | 58, 68, 73, 76 |
| Sixty-week adult interval | 9.16 | 62, 69, 76, 84 | 61, 71, 75, 78 |

The shift in selection moved the first 10% crossing by 20 years in both
models. The ODE structurally predicts **no capacity effect**. Increasing
the pool size moved the simulated 4+ crossing three years earlier. The
simulated fraction differences between those two settings had an RMS
magnitude of 5.82 percentage points across ages and thresholds. Independent
seeds contribute to that contrast. For rare hits, even the 4+
threshold crossing itself was wrong. A smooth ODE can amplify an arbitrarily
small positive fraction, whereas some simulated pools lack a surviving
high-driver lineage. This is a plausible explanation of the error.

### How much error comes from sampling simulated histories?

A [post-hoc precision check](../scripts/deg_precision.py) resampled 50 whole
histories with replacement within each test setting, independently across
settings. The two fitted ODEs used the same resampled reference means.
We kept all ages and thresholds from each history together. These 95%
percentile intervals use 10,000 draws and seed 39950. They describe Monte
Carlo variability conditional on our settings, model choices and parameters.
They exclude training, model selection and biological uncertainty.

| Contrast | Estimate | Interval |
| --- | ---: | ---: |
| Shift70 minus Shift50, first 10% crossing for 1+ | +20 years | +20 to +20 |
| Fivefold capacity minus Shift50, first 10% crossing for 4+ | −3 years | −5 to −1 |
| Same capacity change, 4+ fraction averaged across all ages | +3.77 points | +2.27 to +5.23 |
| Two-variable RMSE | 9.06 points | 8.70 to 9.57 |
| One-variable RMSE | 9.72 points | 9.44 to 10.17 |
| One-variable minus two-variable RMSE | +0.66 points | +0.42 to +0.91 |

Every draw reached both timing thresholds for the relevant comparisons.
The first delay was 20 years in 9,975 draws and 19 years in 25. Annual
censuses make this interval coarse. These contrasts support retaining the
timing result while taking the missed population-size effect seriously.

## Extinction needs a separate probability calculation

The base simulation tracks counts by driver number and has recurrent
mutation. Mutant cells can persist even after a particular founding lineage
disappears. In a separate intervention we introduced a single cell carrying
one driver at birth among 299 normal cells and disabled new mutations.
Zero descendants then means permanent loss of the founder.
We ran 500 independent histories per schedule, stopping a history on loss.
A total of −1 in the founder CSV marks unobserved pool totals after stopping.

As a simple stochastic comparator we treated descendants independently,
using a geometric division clock and an average retention probability
computed from the scheduled capacity and the current fitness increment.
Let $d$ denote weekly division probability, $r$ retention and $q$ the
chance of extinction by a chosen horizon starting next week with one
cell. Starting with zero extinction probability at the horizon, set
$f=1-r+rq$ and iterate backward with $q_{\rm previous}=(1-d)f+df^2$.
This scalar recursion ignores the lineage's effect on the competitors
and replaces the original division clocks and stored fitness.

| Schedule | Lost by age 100 | Simulated probability, 95% Wilson interval | Branching approximation |
|---|---:|---|---:|
| Shift50 | 500/500 | 100% (99.24–100%) | 99.96% |
| Fixed | 456/500 | 91.2% (88.39–93.38%) | 95.18% |
| Neutral | 457/500 | 91.4% (88.62–93.55%) | 96.15% |

All 500 shifted founders had already disappeared by age 50. An advantage
that develops late cannot rescue a lost lineage. New mutations can still
seed later expansions in the original experiment. The branching estimate
overstated losses under fixed and neutral fitness, outside both simulation
intervals. The intervals quantify sampling uncertainty under the specified
model only. Neither set of extinction estimates measures human risk.

## Reproduction

From the checkout root with the project environment active, run the commands
in order. The first freezes selection. The second requires that lock and
publishes all 28 held-out scores plus the founder assay.

```sh
python -m scripts.deg_reduction
python -m scripts.deg_reduction --test
python -m scripts.deg_precision
python -m pytest -q tests/test_deg_reduction.py tests/test_deg_precision.py
```

The default directory is `output/deg-study/d`. Use the same optional
`--root` to rebuild elsewhere. The precision check requires byte-identical
frozen inputs and verifies the two original errors. Scenario, split and
replicate index determine each seed. Atomic per-replicate records support
resume. The manifests bind the simulation source and configuration, and
`locked.json` binds the fitting source and development CSV hashes. Repeating
the evaluation reproduced identical `test.json` and `extinction.json`
checksums. The [tests](../tests/test_deg_reduction.py) include a one-week
comparison against literal cellwise simulation, a direct comparison with
numerical integration of the full capped ODE, and lock and replay checks.
