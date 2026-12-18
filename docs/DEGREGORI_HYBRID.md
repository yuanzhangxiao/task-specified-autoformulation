# Can cellular competition explain lesion emergence or conversion?

**Yes, in the European development data.** Among the cellular alternatives, I would take one specific conversion hypothesis to the collaborators. Keep Auke's linear supply of lesions. Let the share of mutant cells with multiple drivers determine how quickly an existing lesion progresses. This gives the correct peak group with four fitted parameters, keeps working under a common distribution of cellular timing, and predicts an independently testable fall in the number of unconverted lesions. Auke's original equations still predict the European 85+ rate more closely. No model captured the later peak in England.

[Scientific figure](../output/deg-study/hybrid/figure/conversion.pdf) · [Prompt](DEGREGORI_HYBRID_PROMPT.md) · [Biological evidence](DEGREGORI_HYBRID_EVIDENCE.md) · [England data](DEGREGORI_HYBRID_PANEL.md)

## What comes from the cellular model?

[Rozhok and DeGregori](https://pmc.ncbi.nlm.nih.gov/articles/PMC6488293/) model competition in a tissue whose selective environment changes with age. Our [five-state ODE](DEGREGORI_ODE.md) approximates their simulated driver fractions. Its five fitted cellular coefficients are frozen. Its previous six-condition challenge RMSE was 2.43 percentage points against simulated means. The new comparison neither improves that approximation nor measures human mutant fractions. The new equations read the cellular states without changing them.

Within a schedule of selection with midpoint $T$, $p_0$ is the fraction of cells without a driver. $p_1$ is the fraction with exactly one. $p_4$ pools cells with four or more. Define

$$
M=1-p_0,\quad Q_2=p_2+p_3+p_4,\quad R=\frac{Q_2}{M},\quad
G=\max(0,M'-u p_0).
$$

Use $R=0$ for an empty mutant population. The implementation floors its denominator at $10^{-15}$. Here $u$ is the model's effective driver acquisition rate. For example, if 20% of cells have drivers and 5% of all cells have at least two, then $M=0.20$, $Q_2=0.05$, $R=0.25$. Doubling the size of every mutant clone at unchanged composition would double $M$ and leave $R$ unchanged, provided the total pool is fixed and the remaining cells can be displaced.

My original replacement for $Aa$ was **$e=\beta M$**. This is a rate of new lesions per person-year proportional to a stock of cells. The fitted scale converts between those units. One large clone and many small clones can have the same $M$. Three other possibilities make different assumptions.

* **Mutation flow.** $u p_0$ and $u p_1$ count transitions into the first or second driver class per pool member per year.
* **Competitive expansion.** $G$ measures positive net displacement of normal cells by mutants. It excludes new first mutations. The sign of selection is shared across driver classes in this ODE, so the positive part can be computed directly from the competitive term in $-p_0'$. No derivative of observed incidence or smoothed data enters.
* **Composition.** $R$ measures how common multiple drivers are among mutant cells. A rate $h=b+cR$ assumes the tissue's composition informs the risk to a typical existing lesion. A cell-weighted fraction can differ substantially from a lesion-weighted fraction.

None of these quantities is a lesion count. Assigning any of them to entry or conversion is an additional biological hypothesis. No fourth-driver cutoff, separate late-age suppressor or first-event eligibility state enters the coupled equations.

## How the decline happens

The [collaborator's model](CANCER_INCIDENCE_COLLABORATOR_NOTE.md) and all the new lesion models use age $a$ in years and start at birth with $L=D=0$.

$$
L'=e-hL,\qquad D'=j=hL,\qquad I=100000j.
$$

$L$ is the expected number of unconverted lesions per person. $D$ counts cumulative conversions per person. Each conversion removes one lesion and is assumed to produce one immediate registration. There is no separate loss, regression, treatment, ascertainment or diagnosis delay. For fixed timing weights $w_T$ we average **after** solving, so the pooled conversion rate is $\bar j=\sum_T w_T h_T L_T$. The effective hazard per remaining lesion is $\bar j/\bar L$. It can differ from the schedule-weighted mean $\sum_T w_T h_T$.

The four-parameter conversion candidate has
$$
e_T=0.000175984\,a,\qquad h_T=0.00607676+0.437604\,R_T .
$$
Its timing distribution has center 50 and fitted width 11.572 years. The four parameters are the slope, baseline hazard, hazard increment and timing width. The cellular equations were previously calibrated to simulations. Auke's four parameters are all clinical link parameters.

| Modelled quantity at exact age | 80 | 90 |
|---|---:|---:|
| Cells with at least one driver | 84.2% | 96.3% |
| Cells with at least two drivers | 69.9% | 90.7% |
| New lesions per 100,000 person-years | 1,408 | 1,584 |
| Effective conversion hazard per remaining lesion-year | 0.174 | 0.298 |
| Remaining lesions per person | 0.121 | 0.066 |
| Diagnoses per 100,000 person-years | 2,097 | 1,957 |

More lesions enter and each remaining lesion converts faster. At both ages, conversions outpace entry. The pool contracts enough to lower the product of hazard and pool size. These instantaneous rates differ from the averages across registry age groups below. The pool is a prediction conditional on the observation assumptions. It has not been measured.

For a single schedule with $h>0$, differentiation gives $j'=he+(h'/h-h)j$. With $h'\ge0$, falling incidence requires conversion to exceed supply. This alone is insufficient if the hazard increases rapidly. The identity also holds for pooled quantities using the effective hazard where defined.

## What the European fits say

Use the [15 CI5plus registries](DEGREGORI_EXTERNAL.md) for 2008–2017, both sexes, all cancers except C44. The original European profile had been inspected before this study. All European comparisons are retrospective. The model never fits an 85+ count. The required shape itself uses prior knowledge of the European peak.

The first error column is mean absolute percentage error over 12 age groups from 25–84 after fitting through 84. The next is over ages 65–84 from a **separate fit through 64**. The final three columns are diagnoses per 100,000 person-years from the fit through 84. Each age group gets equal weight in percentage errors. Count deviance weights groups differently and drives the fits.

| Entry $e$ | Hazard $h$ | Timing | $k$ | Deviance | 25–84 | 65–84 | 75–79 | 80–84 | 85+ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Observed** | | | | | | | **2,049** | **2,088** | **1,895** |
| $Aa$ | Auke power | — | 4 | 453 | 0.89% | 3.57% | 2,074 | 2,057 | 1,908 |
| $\beta M$ | Auke power | Free | 6 | 253 | 0.82% | 18.52% | 2,057 | 2,080 | 2,066 |
| $\beta G$ | Auke power | Free | 6 | 242 | 0.85% | 9.65% | 2,053 | 2,084 | 1,996 |
| $Aa$ | $b+cR$ | Free | 5 | 471 | 1.03% | 14.97% | 2,062 | 2,087 | 1,973 |
| $Aa$ | $b+cR$ | Center 50 | 4 | 483 | 1.07% | 10.08% | 2,063 | 2,086 | 1,960 |
| $\beta p_1$ | $b+cQ_2$ | Center 50 | 4 | 761 | 1.55% | 16.72% | 2,078 | 2,076 | 1,724 |
| $\beta u p_1$ | $b+cQ_2$ | Center 50 | 4 | 853 | 1.69% | 17.83% | 2,077 | 2,080 | 1,741 |
| $\beta M$ | $b+cG$ | Free | 5 | 2,054 | 3.06% | 29.66% | 2,064 | 2,125 | 2,024 |
| $\beta M$ | $cM$ | Free | 4 | 7,993 | 5.26% | 34.62% | 2,074 | 2,245 | 2,373 |

Here Auke power means $b+c(a/100)^r$ with positive coefficients, a reparameterization of $\rho_0[1+(a/a_I)^r]$. The observed drop from 80–84 is 9.28%. The literal $M$ substitution gives 0.67%, $G$ gives 4.26%, the center-50 conversion candidate gives 6.05% and the second-hit joint candidate gives 16.30%. Auke's fitted peak is one bin early. The joint $p_1$ case misses the peak criterion by just under three registrations per 100,000. A binary peak criterion is sensitive to small differences.


### Which conclusions depend on the timing mixture?

The tissue schedules have $T=0,5,\ldots,90$. We tested a single schedule at 50, discrete Gaussian weights centered at 50 with free width, and weights with both parameters free. These choices approximate heterogeneity in the onset of positive selection. No registry provides these weights. The center and width of the unnormalized Gaussian kernel can differ from the mean and standard deviation after truncation.

* The best emergence equation by penalized count deviance uses $G$. The kernel center and width are 69.30 and 26.17 years. The literal $M$ equation needs 43.79 and 35.68. Over the fit window the respective weighted cellular inputs correlate 0.992 and 0.998 with age, sampled at eighths of a year. A broad mixture can almost reconstruct the linear age input. This weakens interpretation of the fit as direct evidence of a particular cellular source.
* Holding the center at 50 for the $M$ equation pushes width to its upper bound of 45. The model then peaks at 85+. A single schedule at 50 gives 68.61% fit error for $M$ and 32.04% for the conversion candidate. Even the conversion model needs heterogeneous timing. With $e=\beta M,h=cM$ the conversion coefficient reaches its upper bound.
* In a [matched-timing sensitivity analysis](../scripts/deg_hybrid_common.py) every cellular link uses center 50.428 and width 11.993 from the previous European first-event fit. These values are independent of the new search but depend on the same European incidence data. Refit only the other coefficients through 84. The $R$ conversion equation retains 1.01% fit error and predicts 2,106 to 1,996. The $M$ emergence equation gives 11.53% and 2,637 to 2,878, $G$ gives 22.39% and 1,881 to 1,078, and the second-hit joint case gives 11.39% and 1,866 to 1,226. This sensitivity analysis depends on one common choice. Actual timing remains unmeasured.

### How much does the oldest age interval matter?

The registry supplies only one 85+ rate. Uniform averaging over 85–94 is the original convention. The table varies the ages averaged without refitting. These scenarios are not confidence intervals.

| Model | 85–89 | 85–94 | 85–99 |
|---|---:|---:|---:|
| Auke | 1,949 | 1,908 | 1,889 |
| $M$ entry | 2,063 | 2,066 | 2,078 |
| $G$ entry | 2,042 | 1,996 | 1,928 |
| $R$ conversion, center 50 | 2,009 | 1,960 | 1,923 |
| Second-hit entry and $Q_2$ conversion | 1,898 | 1,741 | 1,566 |
| Prior first-event model | 2,043 | 1,962 | 1,867 |

The apparent success of the joint model under a short interval depends on the unknown composition of the 85+ bin. Single-year exposure would be valuable.

## Geographic checks

### England 2019, separate 85–89 and 90+ bands

The [NHS Digital release](https://digital.nhs.uk/data-and-information/publications/statistical/cancer-registration-statistics/england-2019) has a later peak. The rates reconstructed from sex-specific counts and rounded rates are 2,558 at 80–84, 2,679 at 85–89, then 2,432 at 90+. Compared with 80–84, the last two rates are **4.7% higher and 4.9% lower**. None of the ten frozen forecasts gets both directions right. The source covers one calendar year and additionally includes C97. England was geographically separate from the European development and prior evaluation registries. See [the source note](DEGREGORI_HYBRID_PANEL.md) for extraction and limitations.

The first two error columns below are mean absolute percentage errors across six English bands aged 65 and over. Direct transfer uses European coefficients. Level adjustment multiplies the entire curve by one constant to match registrations at 25–64 in England. The third error compares only the two oldest bands after rescaling to the observed 80–84 rate. For predictions we average uniformly over 90–99 for 90+. Using 90–94 leaves the directional finding unchanged. Carrying 80–84 forward gives 4.84% on those two bands. Every tested model has a larger error under this comparison. Carrying 60–64 forward across all six older bands gives 50.18%.

| Model | Direct 65+ | Adjusted 65+ | Anchored 85+ | Predicted 85–89 / 80–84 | Predicted 90+ / 80–84 |
|---|---:|---:|---:|---:|---:|
| Auke | 14.02% | 16.17% | 7.23% | 0.947 | 0.903 |
| $M$ entry | 11.87% | 14.09% | 5.40% | 0.992 | 1.003 |
| $G$ entry | 13.52% | 15.59% | 5.98% | 0.980 | 0.898 |
| $R$ conversion, free center | 13.34% | 15.82% | 5.93% | 0.966 | 0.911 |
| $R$ conversion, center 50 | 13.54% | 16.01% | 6.60% | 0.963 | 0.901 |
| Second-hit entry and $Q_2$ conversion | 17.34% | 19.99% | 21.04% | 0.913 | 0.673 |
| Prior first-event model | 13.80% | 17.21% | 9.75% | 0.965 | 0.840 |

The shared-$M$ negative control gets the initial rise but continues rising at 90+. An average error can hide a wrong turn. No model or parameter was selected or changed using England. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

### Retrospective check in 34 additional registries

The [prior panel](DEGREGORI_ODE_PANEL.md) spans eight countries. Its outcomes were known. In 32 of 34 areas the recorded 85+ rate is lower than the 80–84 rate. The median ratio is 0.929. This time each frozen European model supplies a single ratio $I_{85+}/I_{80–84}$, multiplied by each local 80–84 rate. The [previous exercise](DEGREGORI_ODE.md) refitted model parameters separately to each registry. It answered a different question.

| Fixed ratio from | Mean absolute percentage error at 85+ | Areas improving on carry-forward |
|---|---:|---:|
| Carry-forward | 10.40% | — |
| Auke | 6.71% | 23 |
| Prior first-event model | 6.71% | 23 |
| $M$ entry | 9.78% | 31 |
| $G$ entry | 7.42% | 28 |
| $R$ conversion, center 50 | 6.84% | 25 |
| Second-hit entry and $Q_2$ conversion | 10.71% | 12 |

For the center-50 conversion equation the paired error difference vs carry-forward, giving each country equal weight, is −2.94 percentage points. The descriptive percentile interval is −5.18 to −0.47 across 20,000 country resamples, seed 7346. These are eight nonrandom countries with previously examined outcomes. The test largely rewards predicting a moderate decline. It cannot attribute that decline to cellular composition. The two near-equal errors for Auke and the first-event model illustrate the problem.


## Mathematical equivalence and biological tests

1. **Same cellular input on both sides.** If $e=\beta M$ and $h=\gamma M$ in one schedule, the integrating factor gives
   $$
   L=\frac{\beta}{\gamma}\left(1-e^{-\gamma\int_0^a M(s)ds}\right),\qquad
   j=\beta M\left(1-e^{-\gamma\int_0^a M(s)ds}\right).
   $$
   This cannot fall on an interval with nondecreasing $M$. The same holds for a fixed mixture if every component satisfies that condition. Increasing pooled $M$ alone is insufficient. The previous first-event readout has form $C\gamma M\exp(-\gamma\int M)$ and can decline. It corresponds to a finite initial pool $L(0)=C$ with zero subsequent entry and $h=\gamma M$. It is a limiting case of the general balance with a different initial condition and supply.
2. **One-driver stock vs second-hit flow.** With constant $u$, $\beta u p_1$ and $\tilde\beta p_1$ are the same entry function after rescaling. In the cellular schedules $u$ becomes essentially constant before age 25. Childhood differences persist through the initial adult lesion pool. For two solutions with identical subsequent entry and hazard, their pool difference is $\Delta L(a_0)\exp(-\int_{a_0}^a h(s)ds)$. Treating these as two independent mechanisms strongly supported by similar adult fits would double-count evidence.
3. **Incidence does not identify entry and conversion.** For any target curve $j$ and any positive differentiable pool $L$ consistent with the birth condition and satisfying $L'+j\ge0$, choose $e=L'+j$ and $h=j/L$ wherever $L>0$. Many models generate the same diagnoses. The restricted family tests whether particular cellular signals suffice. It cannot by itself establish the true mechanism.
4. **A discriminating observation.** The $G$ entry, $R$ conversion with center 50 and second-hit joint fits imply 0.046, 0.121 and 0.299 lesions per person at age 80. Also, the one-driver entry model predicts that the pool rises from 0.225 at age 60 to 0.257 at 80. In the second-hit model it falls from 0.336 to 0.299. A common definition of a lesion is essential to compare these quantities. Measure incident lesions per person-year, progression per tracked lesion-year and the fraction of multi-driver cells **within the same lesions**. Include stable lesions and removals, and record examination frequency. If conversion tracks composition, lesions in tissues with different $R$ at the same age should progress differently after accounting for surveillance and site. Auke's original conversion function gives no such conditional dependence.

[Human and mouse studies](DEGREGORI_HYBRID_EVIDENCE.md) motivate these comparisons. For example, [Barrett's esophagus data](https://pmc.ncbi.nlm.nih.gov/articles/PMC9050715/) associate two-hit TP53 inactivation with progression. Sampling included the diagnostic visit. Neither this specific alteration nor counting multiple arbitrary drivers calibrates an all-cancer conversion law. The suggested equation is a hypothesis to test. We make no priority claim for it.

## Autoformalism and reproduction

I supplied the [research prompt](DEGREGORI_HYBRID_PROMPT.md) and the [typed proposal family](../scripts/deg_hybrid_family.py) in place of the 20B proposer. The existing Autoformalism restricted parser, Formula validation and CasADi rollout handle the model expressions and trajectories. No external language model or change to the frozen pipeline is involved. The [study optimizer](../scripts/deg_hybrid_fit.py) reuses cell trajectories, solves the linear lesion equation by integrating factor with Simpson quadrature at eight steps per year, and profiles the entry scale against the total cases in the permitted bands. Four bounded deterministic starts per proposal and horizon minimize Poisson deviance. The fits are local optima. Neither model search nor variation between tissues is reflected in the parameter count.

The inventory contains seven entry choices, eight conversion laws and three timing settings, omitting four redundant timing variants for the controls. Of 164 proposals, eight with $G$ entry and fixed $T=50$ give zero early diagnoses under positive observed counts. One more, advanced entry with baseline plus competitive conversion and free width, lacked a feasible converged fit through 64. Require a converged positive fit at both horizons. Rank within arms by deviance through 84 plus $2k$, counting the entry scale and each fitted timing parameter. Record a second ranking requiring peak fitted adult band 80–84, a lower projected 85+ band and a rising mutant fraction across the same bands.

| Arm | Evaluated | Meet shape | Best by score | Best meeting shape |
|---|---:|---:|---|---|
| Control | 2 | 0 | Auke | None |
| Entry | 34 | 8 | $G$ with power hazard | Same |
| Conversion | 18 | 7 | $R$ with free center | Same |
| Both | 101 | 47 | $p_1$ and $Q_2$ | $u p_1$ and $Q_2$ |

The [verification and transfer script](../scripts/deg_hybrid_check.py) checks the saved joint graph for each representative and solves it by RK4 at 16 and 32 steps per year. The largest discrepancy against the accelerated European fit was 0.088 per 100,000. Doubling RK4 resolution changed English band predictions by at most 0.014. The English forecast lock contains the five distinct ranked choices, four comparisons (literal $M$, simpler $R$, shared $M$, and $M$ with competitive conversion), and the prior first-event model. The panel adapter verified the source and coverage programmatically before the lock. No age-specific English outcomes were examined to choose hypotheses or parameters.

Use the checkout environment with the [prior cellular and diagnosis fits](DEGREGORI_ODE.md), the prior registry scores and the original European counts available locally. Use the download flag only to populate a missing English cache. All outputs stay under ignored study directories.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.deg_hybrid_fit --workers 3
python -m scripts.deg_hybrid_check freeze
python -m scripts.deg_hybrid_common
python -m scripts.deg_hybrid_panel --download
python -m scripts.deg_hybrid_check evaluate
python -m scripts.deg_hybrid_registries
MPLBACKEND=Agg python -m scripts.deg_hybrid_plot
python -m pytest -q tests/test_deg_hybrid*.py
~~~

[Local study records](../output/deg-study/hybrid/) include per-start checkpoints, explicit equations, coefficients and projections in europe, the forecasts and external evaluation in verification, fixed timing refits in common, the retrospective panel summary and the figure. Matching checkpoints resume without refitting. Conflicting receipts stop execution. The European fit, the ten-model forecast lock and the English scores reproduced with the same SHA-256 digests.

| Record | SHA-256 |
|---|---|
| European fit | e99f7297430459114e3cdda005d7fb7318586a1c392467430ffe303090780548 |
| Forecast lock | be34e32f0d0709e57389b4b7c1a7a0e64d9746aeb98c0ef978c7a9eb24075d76 |
| English scores | b3a757e1058283a7f9da5f7658543ff617432e9435696c715f0885e425e0e109 |
