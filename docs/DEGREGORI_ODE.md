# An Autoformalism ODE for competing cells and new cancer diagnoses

**Finding.** Deterministic equations can preserve the main timing responses of the [Rozhok–DeGregori simulation](https://elifesciences.org/articles/39950) and produce the European downturn with continued expansion of mutant cells. The explanation does not require a fourth-driver cutoff. It needs a reason that the number of **new** diagnoses per mutant cell falls. One hypothesis is that fewer tissue units remain eligible to generate a first diagnosis. Neither the unit nor its loss of eligibility has yet been measured. On 34 additional registries, carrying the last rate forward beat every fitted rule in mean percentage error.

## Why I would remove the four-driver cutoff as a requirement

The earlier [D2 model](DEGREGORI_FINITE.md) is a weekly stochastic count process. In its [intermediate-stage readout](DEGREGORI_BRIDGES.md), a daughter with its fourth driver could have just produced an event. Its descendants cannot have that *first fourth mutation* again. That bookkeeping argument supplies no reason why the descendants cannot still contribute to a later diagnosis. The earlier calculation never checked whether a qualifying primary had been registered. It assumed that the number of drivers could stand in for that status.

**Empirical constraints.** In [Watson et al., Fig. 4b](https://www.nature.com/articles/s41586-026-11269-x), 8 of 47 future AML cases had an inferred clone with at least four drivers before diagnosis. In a [new examination of the supplementary tables](DEGREGORI_ODE_EVIDENCE.md), five had four named sequence changes in one draw assigned to the same inferred clone at a threshold of three variant reads each. Four already met this criterion at least 48 months before recorded AML. Retrospective clonal inference used later information. These observations do not prove that one specific clone caused AML, quantify prospective risk, or address all cancers after 85.

The authors' simulated AML endpoint also requires a single clone to exceed half the population before age 85. The mean fraction of cells with four drivers is a different observable. [Cargo et al.](https://pubmed.ncbi.nlm.nih.gov/38135373/) provide prospective evidence that more mutations per patient can predict progression in clonal cytopenia. They do not measure a per-cell cutoff. The [IARC multiple-primary rules](https://publications.iarc.who.int/641) give a sound reason to avoid counting a previously registered primary again. A person can contribute another qualifying primary.

**Sensitivity without any new fit.** Hold D2's earlier timing weights and scale fixed. Give cells with four or more drivers relative weight $r$, with weight one for intermediate cells. The last two predicted rates divided by the common scale become

$$
0.503586+0.289029r,\qquad 0.435290+0.468350r.
$$

The second is smaller for $0\le r<0.381$ approximately. At $r=0.1$ the relative fall is about 9.46%. This concerns only two groups in the previous fit. It is not a measurement of $r$. The ODE below has its **own** trajectories and fitted mixing weights.

## What Autoformalism proposed and tested

I acted as the proposer in place of 20B. The [prompt](DEGREGORI_ODE_PROMPT.md), [typed family](../scripts/deg_ode_family.py) and [revision](../scripts/deg_ode_search.py) describe the investigator choices. A deterministic expansion produces explicit graphs and equations. Each goes through the existing Autoformalism [Formula schema, restricted validator and numerical engine](../src/autoformalism/research/trajectory_function_fitting.py). A study-specific bounded optimizer fits these compiled graphs to the requested outcomes. No external LLM call or change to the frozen pipeline was needed. The previous three-state cancer wrapper would have precluded these equations.

The first 18 candidates combined three upper class boundaries (4, 6 and 8) with ordinary competition or five ways of approximating how often competing classes occur in the same finite population. A supply-dependent penalty reduced validation error from 9.66 to 3.68 percentage points. Some higher classes expanded too late on training inputs. I then proposed variants with nonlinear driver distance, dependence on selection strength or diversity. The expanded set contains 36 candidates in total. We reused validation for selection, so it is a development comparison.

### Cellular ODE

Let $p_0$ denote normal cells as a fraction of their pool, $p_1,p_2,p_3$ the fractions with exactly one, two and three drivers, and $p_4$ all cells with at least four. This final bin approximates their competitive fitness by that at four. It does **not** suppress their contribution to incidence. Start with $p_0=1$ and the remaining fractions zero. For $i=0,\ldots,4$,

$$
p_i'= u\left(p_{i-1}-\mathbf 1_{i<4}p_i\right)
+p_i\sum_{j\ne i}(i-j)p_j
\left[\min(v,0)+\max(v,0)G_{|i-j|}\right],\qquad p_{-1}=0 .
$$

Positive selection favors the more advanced class. The exchange between any pair cancels when the equations are summed. Mutation telescopes and the derivative at an empty class is nonnegative. This gives five states, four independent fractions. It is an approximate deterministic model of means. Actual finite populations can have different histories even when their mean driver fractions agree.

The [renewal calculation](DEGREGORI_FINITE.md) supplies the weekly mutation input $u_0$, lagged fitness increment $s$, variance $B$ and effective population size $N$ from known schedules. No random draws enter these coefficients. With age in years, the fitted rates are $u=1.27491\times52u_0$ and $v=0.91582\times52\log(1+s)$. The selected approximation uses

$$
z=(Nu_0/B)^{0.57773},\quad
G_1=1,\qquad
G_d=\left(\frac{z}{z+0.56866}\right)^{(d-1)^{1.70967}}\quad(d>1).
$$

The implementation floors $Nu_0/B$ at $10^{-9}$ to define the zero-mutation limit numerically. The form of $G_d$ is an investigator hypothesis. In a small pool with few mutations, two classes far apart in driver count may coexist much less frequently than the product of their average fractions suggests. The penalty weakens as mutation supply increases. It can represent a capacity effect that the earlier ODE could not produce. We have not established the formula as the true within-pool correlation.

### What survived the cellular tests

The [simulation adapter](../scripts/deg_ode_reference.py) adds 5 training, 3 validation and 6 challenge conditions to the earlier data. The first two panels have 80 histories per condition in addition to the earlier 5 training and 2 validation settings with 50 each. Fit each structure from three bounded log-parameter starts, up to 85 evaluations per start. Minimize squared errors in the mean fractions $Q_j=\sum_{i\ge j}p_i$, with equal weight on each setting, annual census from birth through 100 and threshold $j=1,2,3,4$. Rank by cap plus parameter count within 0.15 percentage points of the best validation RMSE. The selected training and validation RMSEs were 2.54 and 3.54 points.

The [new challenge](../scripts/deg_ode_checks.py) compared 120 full weekly histories per condition with the frozen ODE, the earlier two-variable deterministic approximation and 512 D2 histories per condition. We generated the reference archives separately and read their outcomes for scoring only after freezing the cell model. Pooled RMSE was **2.43 points** for the new ODE, 11.85 for the previous ODE and 1.63 for stochastic D2. Estimated RMS sampling error of the reference means was 0.86 points. Doubling the ODE input and integration resolution changed the predictions by at most 0.004 points.

| Challenge condition | Full ages first reaching 10% for 1+, 2+, 3+, 4+ | ODE ages | ODE RMSE in points |
|---|---|---|---:|
| Selection midpoint 35 | 45, 52, 57, 64 | 44, 53, 59, 66 | 2.16 |
| Selection midpoint 55 | 65, 72, 78, 84 | 64, 73, 79, 86 | 1.99 |
| Mutation 0.00012, capacity 10,000 | 67, 78, 92, unreached | 67, 80, 96, unreached | 2.86 |
| Same mutation, capacity 45,000 | 67, 74, 86, 96 | 67, 76, 88, 99 | 2.44 |
| Capacity 18,000, 58 weeks, mutation 0.0004 | 66, 72, 81, 91 | 65, 74, 83, 93 | 2.50 |
| Constant advantage 0.00175, capacity 15,000 | 7, 24, 37, 52 | 5, 23, 39, 54 | 2.54 |

**Remaining discrepancies.** In the low-mutation pool at 92, the ODE gave 82.16% with two or more drivers compared with 65.44% in the simulation. It also gave 0.4% with four or more by 100 compared with about 4%. In the earlier rare-mutation setting the two-driver discrepancy reached 20.2 points at 95. Both versions correctly left the 4+ mean below 10%. The earlier constant-advantage 4+ crossing was nine years late. These errors matter for studies of advanced clones.

* **A and B.** Changing selection is an input. In the prior midpoint-50 data, the ODE and weekly model both peaked first at age five, at 5.13% and 3.56%, then fell to 1.16% and 0.80% at ages 31 and 32 before late expansion.
* **C.** The spread of the four 10% crossings in that comparison was 22 years versus 20. Under constant advantage it was 82 versus 70.
* **D.** Increasing capacity rescues a 4+ threshold crossing in the new rare-mutation comparison. A [separate one-state backward ODE](DEGREGORI_ODE_FOUNDER.md) predicts the probability of losing one founder without recurrent hits, within 2.91 points across nine earlier checks. The cell fraction equations alone do not predict lineage extinction or variation among individuals.
* **E.** Moving the schedule by 20 years shifted the first 1+ crossing by 20 years. The experiment does not derive tissue aging from species lifespan.

## How can the rate fall while every mutant class still contributes?

For each tissue schedule $T$, define $M_T=1-p_{0,T}=Q_{1,T}$. In the main hypothesis let $S_T$ be the proportion of initially eligible tissue units that have yet to generate a qualifying primary. The [joint ODE](../scripts/deg_ode_bridges.py) adds just one state per schedule, with no driver-count gate.

$$
S_T'=-\alpha M_T S_T,\quad S_T(0)=1,\qquad
I(a)=C\sum_T w_T\,\alpha M_T(a)S_T(a).
$$

The equivalent implementation integrates $H_T'=M_T$ from zero and differences $1-\exp(-\alpha H_T)$ at the age-band edges. This avoids approximating a derivative from noisy annual values. For one schedule, $(M_TS_T)'=S_T(M_T'-\alpha M_T^2)$. When growth of the mutant fraction slows below $\alpha M_T^2$, new events decline even if that fraction continues to rise. With multiple schedules, average the products using fixed weights. Multiplying the two averages generally gives a different prediction.

This is a **first event per original tissue unit**, with $C$ scaling the number of eligible units per 100,000 people. The rate among units that remain event-free is $\alpha M_T$, which need not fall. Treating a whole person as the unit and dividing by event-free person-years would therefore answer a different question. This hypothesis assumes a biologically meaningful unit and a stable initial number per person. It ignores selective mortality, cohort effects and changes in surveillance. No tissue mapping establishes that its fitted depletion is real.

With $T=0,5,\ldots,90$ years we tested a single midpoint 50, discrete Gaussian weights centered at 50 with free width, and a free center and width. For the last, $w_T$ is proportional to $\exp[-(T-m)^2/(2s^2)]$. The primary estimates were $m=50.43$, $s=11.99$ years, $\alpha=0.03052$ per year and $C=137506$. The center and width parameterize a truncated distribution of contributions. They are not measured ages of tissue deterioration. The fitted scale amounts to 1.38 effective units per person. An interpretation literally counting small anatomical sites would need justification.

From 80–84 to 85+ in this model, the weighted mutant fraction increased from 86.95% to 95.17%, and the 4+ fraction from 34.37% to 56.31%. The mutant-weighted eligibility $\sum w_T M_TS_T/\sum w_T M_T$ fell from 58.04% to 49.13%. These are **predicted fractions in hypothetical tissue pools**. The observed registry quantities were diagnoses per person-year.

### European development comparison

We used [15 national CI5plus series](DEGREGORI_EXTERNAL.md), combined 2008–2017, both sexes, all sites excluding C44. We fitted Poisson deviances to cases with person-year exposure at 25–84. We profiled the positive scale to match total fitted cases, using four deterministic starts for free shapes. Each row reports mean absolute percentage error (MAPE) across all 13 adult groups including 85+. The European 85+ rate was already known. All these scores are retrospective. We separately calibrated through 64 and reported ages 65–84. The 19-schedule mixture shares five fitted cellular coefficients, fixed before incidence fitting. The extra parameters below count the diagnosis scale, timing parameters and any fitted response coefficient.

| Rule | Extra parameters | Error 65–84 after fitting 25–64 | Adult MAPE after fitting 25–84 | 80–84 → 85+ per 100,000 |
|---|---:|---:|---:|---:|
| Any mutant cell | 3 | 13.26% | 6.69% | 2244 → 2369 |
| One to three drivers only | 3 | 7.03% | 3.89% | 2064 → 1675 |
| Positive weight on 4+, center 50 | 3 | 9.81% | 3.12% | 2104 → 1918 |
| Geometric weights, center 50 | 3 | 9.81% | 4.29% | 2127 → 2059 |
| First event per unit, center 50 | 3 | 9.76% | 3.92% | 2120 → 1981 |
| First event per unit, free center, primary | 4 | 13.20% | 3.88% | 2118 → 1962 |
| First event using 2+ burden | 4 | 36.10% | 5.85% | 2178 → 2025 |
| Normal and mutant contact alone | 3 | 68.63% | 41.76% | 1618 → 828 |
| Fourth mutation flow | 3 | 56.72% | 7.17% | 2141 → 1871 |
| Fourth mutation with five-year mean delay | 3 | 72.58% | 10.58% | 2168 → 1922 |
| Observed | | | | 2088 → 1895 |

All ten links were fitted under all three timing choices. The single-midpoint first-event rule had 37.60% adult error. The fit depends strongly on allowing timing heterogeneity. Locally converged solutions need not be global. For the primary link, using uniform ages 85–89, 85–94 or 85–99 for the open group gives 2043, 1962 and 1867 respectively. Doubling numerical resolution moved its group predictions by at most 0.019 per 100,000. The primary equation badly overpredicts childhood rates, averaging 156 and 189 in the first two groups against 19.5 and 10.6.

**What is identified?** At fixed center 50, the fitted weight for 4+ relative to one to three drivers is 0.352. Freeing the center changes it to 0.118. The relative weight is sensitive to the assumed timing. Neither value establishes biological protection. For the ODE with center 50 and its fitted width held fixed, $I/C=Q_1-(1-r)Q_4$ declines over the last two groups for $r<0.616$ approximately. The different D2 bound above reflects different trajectories. It is a mistake to apply one model's threshold to another. Geometric weights are also equivalent in the mean to a distribution of driver cutoffs, subject to terminal pooling as in the [previous derivation](DEGREGORI_CUTOFFS.md).

**Separating acquisition and diagnosis.** Another candidate admits an undiagnosed stock $L$ with $L'=u p_3-L/5$, $L(0)=0$, and rate proportional to $L/5$. Here a new fourth hit creates an opportunity, and a diagnosis can occur years later. A descendant of a cell already in that stock need not be counted a second time. This is an exponentially distributed delay with a nominal five-year mean chosen as a sensitivity test. A fourth driver in one lineage and the ODE mutation flow are different quantities. No fitted clone ancestry was available. [Luebeck et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3746830/) explicitly distinguish growth and detection, and [Arbeev et al.](https://www.demographic-research.org/articles/volume/12/10) discuss late-age incidence and heterogeneity. The [literature review](DEGREGORI_BRIDGE_LITERATURE.md) gives further precedents. We make no priority claim for the first-event identity, delay equation or early depletion of susceptible units.

### New 85+ outcomes

The [additional panel](DEGREGORI_ODE_PANEL.md) contains 34 further geographic registries across eight countries. These catchments were excluded from the earlier 12-area comparison. The countries themselves were represented previously. This is an age extrapolation across cross-sectional groups, not a prospective cohort. The [forecast procedure](../scripts/deg_ode_transfer.py) separately fitted local ages 25–84 for each rule. It locked all predictions before accessing 85+ case counts. The primary was the free-center first-event rule because it permits a continuing contribution from every driver class and explicitly tracks eligibility. This nomination preceded scoring. All other comparisons are secondary.

| Forecast | Mean absolute percentage error at 85+ | Countries weighted equally |
|---|---:|---:|
| Carry forward the observed 80–84 rate | **10.40%** | **9.28%** |
| First event per unit, center 50 | 12.40% | 12.37% |
| Earlier stochastic D2, intermediate classes | 12.61% | 11.58% |
| Fourth mutation flow | 13.14% | 13.16% |
| Positive 4+ weight, center 50 | 13.61% | 12.89% |
| First event per unit, free center | 14.23% | 15.24% |
| ODE, intermediate classes only | 14.98% | 12.33% |
| Prior linear supply and power conversion | 15.87% | 17.73% |
| All mutant cells | 22.56% | 22.96% |

The primary rule improved on carrying the last rate forward in 11 of 34 registries. It got the direction correct in 18. A decrease occurred in 32. The paired difference in country-weighted error was +5.96 points versus carry-forward, with a percentile interval of +0.37 to +12.18 from 20,000 resamples of the eight countries. The small, nonrandom panel limits inference. Using the original European parameters unchanged gave 28.38% average error across all adult ages in the new areas. This comparison does not justify promoting a new winner from the scored panel. The contrast with the earlier 12-area results argues against claiming the previous signal is robust.

## What would change the recommendation?

The most useful next test would identify an independently followed tissue unit and count each qualifying primary once. Measure clone-specific driver combinations, growth, undiagnosed lesions and remaining eligible units in the same tissue across ages 80–84, 85–89 and 90+, with comparable surveillance and single-year exposure. The first-event rule predicts a declining pool of eligible units and continued risk among those remaining. A fixed intermediate-stage rule predicts a shrinking intermediate population. A delay model predicts diagnoses continuing after acquisition of the last relevant driver. The current data do not distinguish those mechanisms. The contribution worth pursuing is their comparison under the same independently calibrated competition equations.

## Reproduction

Use the project environment, the [existing D data](DEGREGORI_REDUCTION.md), [D2 archives](DEGREGORI_FINITE.md), [earlier bridge controls](DEGREGORI_BRIDGES.md) and public [CI5plus archive](DEGREGORI_EXTERNAL.md). Run the following commands from the checkout root. The evidence download flag is needed only to populate a missing cache.

~~~sh
python -m scripts.deg_ode_evidence --download
python -m scripts.deg_ode_reference --workers 3
python -m scripts.deg_ode_search --workers 3
python -m scripts.deg_ode_bridges
python -m scripts.deg_ode_transfer lock
python -m scripts.deg_ode_transfer evaluate
python -m scripts.deg_ode_checks
python -m scripts.deg_ode_founder
python -m pytest -q tests/test_deg_ode*.py
~~~

[Local study records](../output/deg-study/ode/) include the expanded request and proposal graphs under **revised**, fitted start checkpoints, joint equations and rates under **diagnosis**, registry forecasts under **forecast** and fresh simulation comparisons under **evaluation**. The expanded run reproduces the first 18 proposals along with the revision. A repeat from checkpoints preserved the hashes of the cellular lock, simulation scores, European fits, geographical predictions and scores, founder results and curated AML summary. Raw datasets, simulated histories and model outputs are excluded from Git.
