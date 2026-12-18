# Can a small competition model explain the age pattern of cancer?

A cell carrying a driver mutation might outcompete its neighbors as the tissue ages. Even then, a decline in **recorded diagnoses** can occur if fewer tissue sites remain capable of progression, if progression slows, or if fewer cancers are detected. The four experiments below distinguish these claims. We find evidence that a small model can capture selected dynamics. We do not find a unique biological explanation for the downturn or a validated joint model of clones and cancer.

## What to ask Auke and James

> We tested a compact version of age-dependent competition and several ways it might connect to cancer diagnoses. Two independently proposed equations fit the adult registry curve closely but make very different claims about what happens in old tissue. One keeps the tissue full and lowers progression per mutant site. The other removes susceptible sites. In the latter fit, the number of mutant sites per original tissue unit falls from age 80 to 90 even as the proportion of remaining sites occupied by mutants increases.
>
> Which tissue and driver would you pick to distinguish those predictions? What should count as a susceptible site, and could we measure the number of such sites as well as the mutant fraction? For the simulation, is timing of clonal expansion the priority, or must a reduced model also capture rare multiple-driver clones and loss of individual lineages?

The [illustrated discussion note](../output/pdf/age-selection-and-cancer.pdf) is a local PDF. The proposed questions are for review. No correspondence has been sent.

## What we tested

| Experiment | Biological question | Evidence and result |
| --- | --- | --- |
| A · Competition | How well does a constant selective advantage forecast a tracked variant? | In older adults, the selected constant model improved held-out log error over carrying the first measurement forward. |
| B · Adaptive Oncogenesis | Does the prompt change the selected equations? Does a shared age effect help? | The two prompts converged on the same growth law within each proposer. A shared age effect worsened forecasts in the direct comparison. We did not measure tissue deterioration. |
| C · Advanced age | Does falling incidence force mutant abundance to fall? | Slower turnover and lower detection each fit 13 adult European age groups to 0.84% mean absolute percentage error. Both allow mutant fractions to keep increasing. Other formulations predict a loss of active mutant sites. |
| D · Model reduction | How much of the weekly simulation survives in a small ODE? | Two dynamic variables recover a deterministic five-class model exactly and reproduce a simulated 20-year delay in expansion, with both predicted crossings two years early. The errors are largest when mutations are rare. |

Three kinds of evidence enter separately. A and B test forecasts for known blood markers on unseen donors. C uses previously examined registry data for retrospective modeling. D uses simulated populations with known assumptions. The fitted variables, units, observation laws and endpoints differ. A point of agreement between studies cannot establish that a single set of parameters explains all three.

### Who supplied the equations?

The [structured prompts and menus](../scripts/deg_proposals.py) were investigator-designed. GPT-OSS-20B nominated six candidates per experiment in one cached batch. All 24 responses passed the categorical schema. A and B were paired at seeds 100–105. C and D used 106–111. Only C received rounded public European incidence rates. A second exercise used [four fresh Codex contexts](../scripts/deg_slates.py), each ranking four distinct choices in the same menu. This is a sensitivity check on proposal coverage. The repeated scores use the same people or simulations.

The structured models were fitted by deterministic searches that also evaluated every choice as a control. [Selection](../scripts/deg_select.py) uses only development or validation records. The GPT batch was specified before any test scoring. The Codex exercise and complete model inventories were evaluated while awaiting that batch. Later GPT selections used the same rules and developmental scores. No holdout observations, scores or feedback were passed to proposers. The two exercises are exploratory. The very small number of responses does not establish a difference between language models.

A [separate equation-writing check](#can-autoformalism-construct-the-equations) addressed an important limitation of the menus. All prompts, generated responses, fit receipts and simulation replicates remain in ignored local output. No benchmark or frozen fitting pipeline was changed.

## A and B · Measured markers and latent populations

[Data sources and filtering](DEGREGORI_EVIDENCE.md) document the longitudinal [Fabre et al. blood series](https://www.nature.com/articles/s41586-022-04785-z) and a separate [Jakobsen et al. marrow survey](https://pubmed.ncbi.nlm.nih.gov/38917807/). The latter distinguishes 810 mutant and 2,622 wild-type stem or progenitor cells at the assayed loci in nine selected clonal hematopoiesis cases, with 240 undetermined genotypes. An additional four controls had 1,279 wild-type cells and no mutant calls. This is a cross-sectional measurement in another cohort.

**Observable.** The longitudinal data measure variant allele fraction (VAF) in blood. For one autosomal marker we approximate carrier fraction by $p=2\,\mathrm{VAF}$, assuming diploidy, one altered copy and representative sampling. Its complement includes cells with other mutations. Clones can overlap. Neither the absolute size of the marrow pool nor its normal-cell count is observed.

**Dynamics.** Age $a$ is in years. From the first visit we follow an existing marker and assume a fixed pool with no further input of that marker. The two abundances sum to one. This leaves one independent state.

$$
p'=[b_g+c f(a)]p(1-p)^q, \qquad n=1-p, \qquad n'=-p'.
$$

We tested $q=1,2$, a shared intercept or three intercepts for DNMT3A, TET2 and other genes, and four specifications of the age effect. These were no effect, $(a-75)/20$, $\operatorname{logistic}((a-75)/10)$ and $((a-55)/20)^2$. Coefficients range from −1 to 1 per year. For $q=1$, the derivative of $\operatorname{logit}p$ equals the selection coefficient. For $q=2$, the same is true of $\operatorname{logit}p+p/(1-p)$. Both reduce to integration in different coordinates. Their predictions differ in measured VAF. The [blood analysis](../scripts/deg_blood.py) uses those exact solutions.

We required first visit at age 55 or older, first VAF at least 0.002 and below 0.5, then retained all later measurements including zeros. All variants from one donor stay together. Counts after this filter were 161, 44 and 56 donors in training, validation and test, respectively, with 285, 84 and 98 markers and 831, 261 and 292 follow-up observations. We fitted all 16 growth models by least squares on training donors. We took the mean squared difference in $\log(\mathrm{VAF}+0.001)$ within donor, averaged across donors, then took a square root. Validation minimized this error within each set, breaking ties by smaller progression power and then label. We froze choices before scoring that set on held-out donors.

| Forecast | Validation log error | Test log error | Test absolute VAF error, percentage points |
| --- | ---: | ---: | ---: |
| Carry forward | — | 0.8613 | 1.716 |
| Selected constant control | 0.7365 | 0.8121 | 1.609 |
| Selected age-varying control and GPT A and B | 0.7439 | 0.8285 | 1.630 |
| Codex A and B | 0.7524 | 0.8163 | 1.608 |

**Prompt comparison.** Both prompts permitted age dependence. B added a biological cue about a change in relative fitness with tissue deterioration. All twelve GPT A and B candidates included age already. Both selected $q=1$ with a shared quadratic age law, $b=0.00892$ and $c=0.01817$. Both Codex slates selected $q=1$ with constant intercepts of 0.02715, 0.04614 and 0.01626. The first proposals before validation gave B minus A differences of −0.0032 for GPT and +0.0273 for Codex. There is little basis for a general claim about prompt effects.

**Biological comparison.** Across the entire grid the selected constant control had $q=1$ and $b=0.02957$. The age-varying model increased test log error by 0.0165, with a conditional 95% percentile interval of +0.0019 to +0.0311 from 5,000 paired donor resamples. The constant model reduced error against carry-forward by 0.0492 (interval 0.0029 to 0.0950). The intervals condition on the fitted choices. Among follow-ups aged 80+ the constant and varying errors were 0.9983 and 1.0031, respectively, in 37 donors.

These are forecasts for markers identified in a published longitudinal panel. Selection of variants across visits, noisy first measurements, thresholding and regression to the mean all matter. A shared age effect could mask opposite effects in different mutations. A change occurring before age 55 could look constant throughout follow-up. Chronological age supplies no independent measurement of the microenvironment. This comparison has limited power to test Adaptive Oncogenesis itself.

### Can the growth law predict leukemia incidence?

For an illustrative comparison with [NCI SEER acute myeloid leukemia rates](https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_13_table.13&sectionSEL=13), we assumed 1% carriers at age 55, no new entrants and the gene mix of training markers. We also computed 0.5% and 5% starts. We scaled each rate curve to the sum of the four rates for ages 55–74. Under the same fitted quadratic selection, making incidence proportional to $p$ or $p^2$ gave 25.35 or 61.08 per 100,000 person-years at 85+, compared with 26.3 recorded. Both predicted increases from 80–84, when the recorded rate was 28.4. Mean absolute percentage errors over the last three groups were 28.43% and 55.20%.

The assumed progression law has no effect on predicted blood markers. The cohorts are unlinked and age 85+ is modeled as uniform exposure up to 95. This exercise illustrates the missing link between clone abundance and diagnoses. It cannot calibrate an individual's cancer risk.

## C · Which process has to decline?

The [full analysis](DEGREGORI_DOWNTURN.md) gives equations, transfer results, numerical checks, sensitivity to the 85+ interval and all fitted families. In 15 pooled [CI5plus](https://ci5.iarc.who.int/ci5plus/) registries the rate fell from 2,088.42 per 100,000 at 80–84 to 1,894.61 at 85+. One open group cannot locate a turning point. No tissue-specific trajectory is observed.

* In a fixed pool with mutation, nondecreasing selection and constant progression and detection, the mutant fraction cannot fall from the specified initial condition. All six GPT nominations described a downturn but selected equations in this class. None could produce it. This is a failure of semantic consistency despite valid syntax.
* The selected Codex nomination attenuated diagnostic yield with an eighth power of age in the exponent. The lowest European deviance across the whole detection family used a fourth power. The selection criterion was count deviance, even where mean absolute percentage error ranked candidates differently.
* The turnover and detection fits differed by at most 3.47 cases per 100,000 across all groups. Their errors on the previously seen US series were 7.96% and 7.97%. Under the assumed observation law, lowering progression per mutant or lowering ascertainment by the same factor gives exactly the same incidence. Turnover also changes competition, so the near equality with detection is numerical. [Swedish autopsy evidence](https://pubmed.ncbi.nlm.nih.gov/34663614/) gives an independent reason to take diagnostic intensity seriously. It cannot determine how much of this pooled decline has that explanation.
* Both leading fits put the sign change of selection before age 10. Restricting it to ages 35–55 pushed it to 35 and raised error above 3%. An inferred biological switch outside the observed groups needs independent evidence. Cohort composition, competing mortality, screening and differences among sites could also affect the aggregate curve.

## Can Autoformalism construct the equations?

After the main analysis we sent three fresh contexts the [biological prompts](../scripts/deg_construct.py), 13 European age groups and the existing public ODE grammar. A asked for separate normal and mutant variables, mutation, competition, progression, the adult rise and slowdown. B added the age-dependent fitness cue. C also requested the downturn without a cutoff. All could see the late observations. Each returned one equation set with no mechanism menu, alternative proposals or numerical feedback. We fitted the full development table with the existing restricted parser and grouped count fitter, using eight starts and comparing two integration resolutions. No unseen data enter this check.

For age $t$ in centuries write $F=ax+s(t)xy$, with $x(0)=1,y(0)=0$. Normal sites obey $x'=-F$ and mutant sites obey $y'=F-L$. In all three equations the competitive term changes the two populations in opposite directions. Holding mutation and loss at zero, $s>0$ favors mutants and $s<0$ favors normal cells. The common fitted output multiplier is omitted below.

| Prompt | $s(t)$ | Loss $L$ | Rate shape | European error | 80–84 → 85+ |
| --- | --- | --- | --- | ---: | ---: |
| A | $b$ | $cy$ | $cy$ | 4.56% | 2133 → 1850 |
| B | $b(t-c)/(t+c)$ | 0 | $y\exp(-dt)$ | 0.87% | 2063 → 1904 |
| C, after exact elimination | $bt/(1+dt)$ | $cy$ | $cy$ | 0.84% | 2068 → 1901 |

The fitted $(a,b,c,d)$ were $(0.001239,25.7084,15.4752,-)$ for A, $(0.023677,22.1258,0.14348,1.89477)$ for B and $(0.035902,33.1245,2.44026,0.45714)$ for C. Each row uses its own parameters. Rates are diagnoses per 100,000 person-years. Error is mean absolute percentage error over all 13 groups.

**Original status.** A and B passed admission. The parser rejected C because its cumulative progression variable $z'=cy$, $z(0)=0$, cannot affect any rate. Since $x+y+z=1$, $z$ is recoverable as $1-x-y$. We kept the rejection and separately fitted the exact two-state equivalent. [Reintegration](../scripts/deg_equivalence.py) with the original counter and an independent adaptive solver agreed with all grouped rates within $2\times10^{-7}$ per 100,000. This was a post-hoc mathematical check. The original automatic success count is two of three.

**Different predictions.** A and C allow an irreversible loss of tissue sites. A treats malignant events as a fraction of all exits. C interprets exits as progression. B keeps the pool full and postulates decreasing progression per mutant. In B the fitted advantage changes sign near age 14.3, outside the observed range. C starts at neutrality and is positive throughout adulthood. C can explain a downturn without selection turning against mutants.

| Fitted model | Mutant sites per original pool, 80 → 90 | Mutant share among active sites, 80 → 90 | Sites removed by 90 |
| --- | ---: | ---: | ---: |
| A | 9.3% → 8.1% | 13.2% → 14.2% | 43.2% |
| B | 87.7% → 97.2% | 87.7% → 97.2% | 0% |
| C | 57.5% → 52.5% | 81.9% → 92.7% | 43.4% |

B and C differ by at most 5.16 diagnoses per 100,000 in any fitted age group. In C, **a growing mutant share among survivors coexists with fewer active mutant sites per original tissue unit**. A large loss of susceptible sites is a strong and unverified biological assumption. A consistent tissue denominator, measures of active site density and genotype, and independently assessed progression and ascertainment could distinguish these mechanisms. None of the percentages are observations. One proposal per prompt cannot establish how often a model is generated, or that a particular instruction caused the differences.

### Why the denominator matters

For A and C let $H=x+y$ be the surviving pool and $p=y/H$ its mutant fraction. Differentiation gives

$$
H'=-cpH,\qquad
p'=(1-p)[a+p(sH-c)],\qquad
\frac{I'}{I}=\frac{p'}p-cp
$$

for positive $p$ and constant rates of progression and recording per active mutant site. Where $0<p'/p<cp$, mutants gain share while diagnoses fall. In B, $H=1$ and $I'/I=p'/p-d$. Incidence alone sees the product of mutant share, active pool size and effective progression or detection. Relative clone measurements constrain one factor. **Absolute density of active sites** constrains a second. The smallest useful follow-up would measure both within one tissue and a comparable surveillance regime, then ask whether diagnoses per active mutant site also decline.

## D · What does the small ODE preserve?

The [derivation, implementation decisions and full results](DEGREGORI_REDUCTION.md) use the weekly rules from [Rozhok and DeGregori (2019)](https://elifesciences.org/articles/39950) and [their MATLAB supplement](https://doi.org/10.7554/eLife.39950.015). We implemented the rules independently in Python. We did not run MATLAB or replicate the exact random sequences. We used 650 population histories and a further 1,500 single-founder histories with recurrent mutation disabled.

The stochastic process can be aggregated by driver count and division clock under the stated rules. Its deterministic approximation tracks competition between driver classes. Both proposal menus and the 28-structure search selected the changing division interval with fitness and a cap at four drivers. The two-variable reduction is a mathematical derivation from that family. The search cannot prove minimality across arbitrary models.

The first annual census with at least 10% of cells carrying one or more drivers on average moved from age 60 to 80 in the simulation and from 58 to 78 in the ODE. Across six held-out settings the root mean squared error in the four nested fractions was 9.06 percentage points, versus 9.72 for a one-variable Poisson approximation and 32.29 for a matched structure without selection. The reduced equations have no dependence on absolute pool size. When mutations were ten times rarer, they predicted a 10% fraction with at least four drivers at age 88. The simulated mean stayed below that threshold through 100.

In the shifted single-founder experiment, all 500 lineages were lost by age 50. New mutations in the main simulation can still seed later expansion. A deterministic mean fraction cannot supply the probability of extinction of one founder. The simulation has no cancer diagnosis outcome. Its success on timing supports a particular mathematical simplification, with no direct inference about human tissue or diagnosis rates.


## Replaying the study

Use the project environment from the checkout root. These commands use existing cached responses and the original public registry snapshots. Local outputs are under `output/deg-study/`. Preparing requests alone does not submit a new batch.

~~~sh
python -m scripts.deg_evidence
python -m scripts.deg_proposals prepare
python -m scripts.deg_proposals audit
python -m scripts.deg_slates stage
python -m scripts.deg_slates verify
python -m scripts.deg_blood fit
python -m scripts.deg_downturn --fit-only
python -m scripts.deg_reduction
for provider in aces codex
do
    python -m scripts.deg_blood lock --provider "$provider"
    python -m scripts.deg_select --provider "$provider"
done
python -m scripts.deg_blood test --provider aces
python -m scripts.deg_blood test --provider codex
python -m scripts.deg_downturn
python -m scripts.deg_reduction --test
python -m scripts.deg_precision
python -m scripts.deg_construct prepare
python -m scripts.deg_construct fit
python -m scripts.deg_equivalence
python -m pytest -q tests/test_deg_*.py
~~~

For a fresh checkout see the [data instructions](DEGREGORI_EVIDENCE.md) for public blood and marrow sources and [registry instructions](DEGREGORI_DOWNTURN.md) for the two local comparisons. The AML snapshot is the SEER table linked above, stored as `output/deg-study/aml.html` and checked against its original SHA-256. The batch request fingerprint was `95917947b64fd684996d9fdff4b47bfe41dc3e792d322ef33a8253ee0f5d4d34` with model revision `6cee5e81ee83917806bbde320786a8fb61efebee`. The saved responses in the local batch, slates and construction directories are required for exact proposal replay. Those responses and individual measurements are excluded from version control. Regenerating independent language model responses would constitute a new study. The C grid and D reduction run independently of the proposers.
