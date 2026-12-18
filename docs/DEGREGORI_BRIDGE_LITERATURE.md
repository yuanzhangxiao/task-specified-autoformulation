# From competing stem cells to recorded cancer diagnoses

**Several links already exist in the literature.** A mutation rate times the
number of susceptible cells, waiting for a successful mutant lineage, growth to
clinical detection and depletion of high-risk people all have precedents.
The opportunity is to test which links still work when the cell trajectories
are fixed independently of diagnosis counts. This targeted review through
December 2026 does not establish priority for any particular combination.

## The closest explicit example in blood

[Watson et al., Nature 2026, Methods immediately after Eq. 4](https://www.nature.com/articles/s41586-026-11269-x)
define a simulated acute myeloid leukemia (AML) event by four drivers in
**one clone** that exceeds half the cell population before age 85. Their
simulation samples different selective effects for successive drivers.
Reaching dominance takes time, and a newly mutated daughter can disappear.
The age restriction prevents that endpoint from testing a decline after 85.
The threshold is a modeling choice. The empirical data are summarized below.

This matters for a reduction based on driver counts. One clone with a 60%
share and three unrelated clones with 20% each could give the same fraction
of cells carrying four drivers. Only the first configuration exceeds a 50%
single-clone threshold. Provided descendants inherit their drivers, the
first crossing of 50% by the **aggregate** four-or-more fraction can only
precede or coincide with a qualifying single-clone crossing, if the latter
occurs. This bound applies to each history with the same observation times.
The crossing of a population mean has no such interpretation. Testing a
clone-specific trigger needs lineage-resolved trajectories. Treating a
count-based proxy as a replication would overstate the evidence.

## What Rozhok and DeGregori modeled

* [Rozhok and DeGregori, 2015, Eq. 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4517250/)
  propose $D(t)\int_0^t\prod_{i=1}^n p_i(s)\,ds$ for acquisition of a specified
  set of drivers. Their $D(t)$ counts divisions in a clonal context and their
  $p_i$ are per-division probabilities. This motivates a dependence on
  opportunities for further mutation. Read literally with time in years, the
  integral needs a time normalization and the expression has no built-in
  probability bound. It supplies neither the order of successful events nor a
  clinical observation process.
* [Rozhok and DeGregori, 2019, Figs. 2–5 and Discussion](https://elifesciences.org/articles/39950)
  compare constant and age-dependent driver fitness in a competitively
  regulated cell population. They posit a close link between clonal expansion
  and incidence. The [weekly simulation](https://doi.org/10.7554/eLife.39950.015)
  follows divisions, mutations and survival. A cell crossing a driver threshold
  has no assigned date of diagnosis. The number of drivers, a driver's
  identity and the clinical meaning of a clone are separate questions.
* [De Dominici and DeGregori, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC12798689/)
  discuss multiple evolved barriers and reinforcing effects of aging that
  favor malignant progression. This framework allows changes in promotion
  and tissue context. It does not specify a unique late-age observation law.

## What is counted?

The [CI5plus rate](https://ci5.iarc.who.int/ci5plus/help/) is based on new
registrations and population exposure. [IARC rules for multiple primaries, CI5 Vol. XII, Ch. 5](https://publications.iarc.who.int/641)
permit more than one qualifying primary in one person. The pooled endpoint
therefore differs from the first malignancy in a cancer-free birth cohort.
For an age band $B$ with exposure density $Y(a)$ and rate per person-year
$r(a)$, the expected count is $\int_B Y(a)r(a)\,da$. The reported rate per
100,000 divides by $\int_B Y(a)\,da$ and multiplies by $10^5$. A falling
number of survivors alone cannot explain a fall in this rate. Changes in the
composition of survivors can.

The formulas below use age $a$ in years. $N_j$ counts cells with exactly
$j$ drivers, $N=\sum_j N_j$, $p_j=N_j/N$ and $Q_j=\sum_{k\ge j}p_k$.
These are model states. A blood variant allele fraction, a tissue density and
the prevalence of people with detectable clones require different measurements.
The [reduction study](DEGREGORI_REDUCTION.md) reports means of within-person
fractions. In general $E[Np_j]\ne E[N]E[p_j]$.

## Candidate mechanisms and equivalences

### 1. Mutational opportunities and expansion

With an age-independent event rate per advanced cell, expected event intensity
is proportional to $E[NQ_m]$. With a final hit on the immediately preceding
class, a per-cell hit rate $u$ gives an intensity proportional to
$E[uN_{m-1}]$. A constant per-cell transformation rate on **exactly** that
class and a constant final-hit rate are indistinguishable after scaling. A
fixed pool and a constant division rate make $p_{m-1}$ and $uNp_{m-1}$
proportional as well.

There is a direct check using the weekly rules. If $D_{m-1}$ parents of
class $m-1$ divide, the conditional expected number of new $m$-driver
daughters **before competition** is $2\mu D_{m-1}$. The conditional chance
of at least one such hit in that week is $1-(1-\mu)^{2D_{m-1}}$. Counting
retained daughters, counting lineages that survive for years, and counting
patients diagnosed yield successively different endpoints. Individual division
clocks and the dependence of retention on all competitors matter. Annual
driver fractions alone do not identify any of those counts.

In the [deterministic approximation](DEGREGORI_REDUCTION.md), summing the
class equations gives, for $1\le m\le K$,

$$
Q_m'=u p_{m-1}+v\,\operatorname{Cov}_p(k,\mathbf 1_{k\ge m}).
$$

The second term measures selection among existing classes. Differentiating
the advanced fraction therefore mixes new mutations with expansion and loss.
Even a declining $p_{m-1}=Q_{m-1}-Q_m$ can coexist with increasing $Q_m$.

There is a useful test for mixtures. If the event rate of an individual cell
with $j$ drivers is $w_j$, then

$$
\sum_{j=0}^K w_j p_j=w_0+\sum_{m=1}^K(w_m-w_{m-1})Q_m.
$$

In a fixed pool, if **all** tail fractions rise between two bands, no fixed
nondecreasing risk weights can predict a fall on those same bands. This
algebra also holds for averages with common weights. Giving peak risk to a
single intermediate class allows a decline but needs a biological reason why
more advanced cells cease to contribute to the chosen event. Emission of a
one-time threshold crossing provides one such reason. This test concerns
linear expected event counts before survivor conditioning or changes in
ascertainment.

### 2. First transformation and successful lineages

In [two-stage clonal expansion](https://pubmed.ncbi.nlm.nih.gov/9232020/)
initiation supplies premalignant clones. Promotion changes their growth
through cell birth and loss, and transformation generates malignant cells.
For a time-homogeneous example let initiated clones arrive as a Poisson process
of rate $\nu$ from age zero. Each initiated cell divides at rate $\alpha$,
disappears at $\beta$ and causes malignant transformation at $\mu$.
The probability $q(t)$ that one clone has produced no malignant cell by
duration $t$ satisfies the backward equation

$$
q'=\alpha q^2-(\alpha+\beta+\mu)q+\beta,\qquad q(0)=1.
$$

Conditioning on the first event gives this equation. Poisson arrival then
gives $S(a)=\exp[-\nu\int_0^a(1-q(t))dt]$ and first-transformation hazard
$h(a)=-S'(a)/S(a)=\nu[1-q(a)]$. This special case cannot turn down because
$q$ is nonincreasing. The result uses independent clones and constant input.
Age-dependent competition in one shared finite population violates those
assumptions.

[Bozic et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2972991/)
study waiting for successful driver lineages under stochastic growth.
[Pénisson, Lambert and Tomasetti, 2022, Eqs. 6–8](https://www.nature.com/articles/s41467-022-34760-1)
use clone establishment rates $\mu_v(s)$ and probabilities $F_v(a-s)$
of progressing within the remaining time. In our notation the probability of
the endpoint by age $a$ is
$1-\exp[-\sum_v\int_{-a_0}^a\mu_v(s)F_v(a-s)ds]$, starting at conception.
The endpoint is defined by mutation sequences. A first successful lineage
still requires a mapping to clinical presentation.

### 3. Growth to detection

[Luebeck et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3746830/)
modeled premalignant and malignant expansion in gastrointestinal cancers.
For their hazard calculation the second expansion can be absorbed into an
effective transformation rate $\mu_2[1-S_M(t)]$, where $1-S_M(t)$ is the
probability that a malignant clone has been detected within duration $t$.
Growth and extinction can therefore masquerade as a different effective
transition rate. Duration since seeding differs from the patient's age.

For independent event counts with input $j$ and stationary diagnosis-delay
density $g$, $r(a)=\int_0^a j(a-t)g(t)dt$. With an exponential delay of rate
$\rho$, this is exactly $L'=j-\rho L$, $L(0)=0$, $r=\rho L$. The
[earlier lesion model](DEGREGORI_HANDOFF.md) permits an age-dependent
conversion hazard, which is a different assumption. A fixed nonnegative
delay distribution cannot turn an everywhere nondecreasing input into a
declining output. Extend the input by zero before birth and compare the
integrands at successive ages. A delay can move an existing peak. Delaying
the time of a person's first event generally requires transforming the
event-time distribution and recomputing survival.

### 4. Survivor selection and frailty

If diagnoses are a separate Poisson observation process conditional on a
cell history $i$, let $h_i(a)$ be its intensity and $H_i(a)=\int_0^a h_i(s)ds$.
First-event survival is $E[e^{-H_i(a)}]$, and its hazard is

$$
h_{\rm pop}(a)=
\frac{E[h_i(a)e^{-H_i(a)}]}{E[e^{-H_i(a)}]}.
$$

For differentiable hazards, differentiating again gives
$h_{\rm pop}'=E_a[h_i']-\operatorname{Var}_a(h_i)$, where $E_a$ weights
histories by event-free survival. Heterogeneity can produce a downturn even
if individual hazards rise. With shared variation in other-cause death,
weight also by survival from those causes and subtract the survivor
covariance of the two hazards in the derivative. These identities require a
specified risk set. They cannot substitute for counting first hits inside
the simulated process when those same hits also change its state.

[Arbeev et al., 2005, Eq. 14](https://www.demographic-research.org/articles/volume/12/10)
already considered falling late-age incidence and gamma-distributed risk.
For intensity $Z h_0(a)$ with mean-one gamma $Z$ of variance $\theta$, the
hazard is $h_0/(1+\theta\int_0^a h_0)$. The absolute rate scale affects the
shape here. Multiplying an already computed first-event hazard by an
arbitrary constant generally changes the model. Frailty and direct loss of
susceptible tissue make different predictions within the same person.

## Evidence that can separate the mechanisms

| Independent observation | What it constrains |
| --- | --- |
| [Tomasetti et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31548407/) found lower proliferation with age in four human epithelia. [Bieuville et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10033854/) modeled a decline driven by loss of mitotically active cells. | Test age-specific division and active cell density directly. Neither source estimates the terminal mutation rate in human blood. |
| [Yasui and Liu, 2025](https://www.nature.com/articles/s41467-025-64613-6) used contralateral cancer incidence to motivate a limiting final event after a precursor state is established. | Separate conditional risk after a first diagnosis from population incidence. A limiting event need not be a fourth mutation. |
| [Mon Père, Terenzi and Werner, 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13531000/) explain slowing and loss of blood variants through competition among many clones. | Compare competing-clone abundance and relative growth at a given age. A decline in one variant alone gives little evidence of a universal change in tissue fitness. |
| [Watson et al., 2026, Fig. 4b](https://www.nature.com/articles/s41586-026-11269-x) inferred driver acquisition from serial blood before acute myeloid leukemia. Among 47 women diagnosed at ages 53–83, eight had a clone with four or more inferred drivers. | A common four-driver threshold needs direct justification. Assay coverage limits what is observed. The study included matched controls, but this case count alone cannot estimate a population hazard or test the 85+ downturn. |
| [Weeks et al., 2023](https://pubmed.ncbi.nlm.nih.gov/37483562/) linked genotype, mutation number, clone size and blood indices to subsequent myeloid neoplasms. | Use people with and without progression to test whether the last-hit model predicts subsequent disease beyond age, genotype and abundance. Multiple variants in one person need not reside in one clone. |
| In [Denmark](https://pubmed.ncbi.nlm.nih.gov/30797708/) microscopic verification declined at older ages. In [Sweden](https://pubmed.ncbi.nlm.nih.gov/34663614/) a projection to universal autopsy removed the observed downturn under the study's assumptions. | Compare modes of case finding and examine narrower age bands above 85. Neither study supplies a universal correction factor. |

For a linked check, [Watson et al., Data availability](https://www.nature.com/articles/s41586-026-11269-x)
identify public variant calls in Supplementary Tables 6–7 and rounded
clinical timings in Table 10. Their Methods refer to Table 8 for clonal
architecture. Use only information available before the prediction date.
Inferred ancestries using later samples risk revealing future events. A
matched case-control comparison can test relative ranking, while absolute
incidence additionally requires the sampling design or an external denominator.

## What could count as a contribution?

Hold the cellular model fixed and compare actual transition counts, established
lineages and advanced-cell abundance using the same exposures. Estimate a
scale on younger adults where the model permits it. Require the model to
predict the oldest groups, then test its ranking of risk in independent
genotyped cohorts. Report which conclusions disappear under altered
surveillance or a different first-primary rule. The pooled European series
has already informed this research, so its late-age comparison remains
retrospective. The strongest prospective evidence would be simultaneous
prediction of cellular changes and diagnoses in a specified tissue under a
consistent case definition.
