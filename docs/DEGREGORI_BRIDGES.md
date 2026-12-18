# From somatic evolution to diagnoses · D2, E and F

We recommend a finite stochastic count model of competition with a simple **intermediate-stage hypothesis** for diagnosis. For precise predictions about rare, advanced lineages, use the full driver-by-division-clock histogram with the same diagnosis rule. Both versions can reproduce the adult European downturn when the timing of selection varies across contributing populations. The smaller model still has a material late error in one simulated setting. A single European curve transfers poorly to several other countries.

The cellular approximation and the link to cancer have very different evidence. We can test the former against the programmed process, including under new interventions. People contributing to registry counts never had their corresponding simulated cell states measured. Several biological interpretations remain observationally indistinguishable.

## What changed biologically

1. Keep competition, demographic randomness and a changing advantage of the same driver in different tissue environments. We replaced explicit cell clocks in the reduced model with quantities derived from the distribution of division times. We did not fit these quantities to cancer incidence.
2. Allow the midpoint of the age-related change in selection to differ among contributing tissues or people. A sum of age-specific rates needs weights representing contributions per person-year. They are not estimated prevalence fractions of people. We assume constant mixing weights across ages. No measured tissue-age distribution entered the fit.
3. Count opportunities associated with cells that have entered a progression pathway and have yet to leave its intermediate stages. This makes **fewer eligible precursors** compatible with **more advanced cells**. It requires an assumption about which cells can produce a *new* recorded case. No late switch in mutation rate, explicit age cutoff, additional age-dependent suppression or falling detection is required in this candidate.

This is an investigator-led analysis. The inputs are the [2019 published simulation rules](https://elifesciences.org/articles/39950), public aggregate data, development hypotheses and the earlier [D](DEGREGORI_REDUCTION.md) and [C](DEGREGORI_DOWNTURN.md) results. The project pipeline and original models were left intact.

## D2 · How much of the stochastic model survives?

The [derivation and all D2 checks](DEGREGORI_FINITE.md) give the transition probabilities, selection procedure and uncertainty. In brief, keep one nonnegative integer $N_k$ per occupied driver class. Calculate the effective division, mutation and noise parameters from the original cycle distribution. Update births and deaths by bounded random draws with mean fitness relative to competitors, then sample the cells advancing one driver. An average time lag approximates the fact that the reference refreshes fitness on division. There is no four-driver cap. Model size grows with the driver classes present.

We selected among four variants using the earlier training and validation simulations. Before examining four new reference settings, we froze the choice and conditions. For each setting we compared 512 reduced-model histories against 100 new full-model histories. The root mean squared error in the mean fractions carrying at least one, two, three or four drivers, equally weighted from age 0 to 100, was **1.92 percentage points**, compared with 8.49 for the earlier two-variable ODE. All 16 first annual crossings of a mean fraction of 10% were within two years.

| Biological characteristic | What we can say |
|---|---|
| A · Context-dependent fitness | The model accepts the reference age-dependent fitness function. The function is an input. The response to it is a prediction. |
| B · Early expansion and suppression | In the prior midpoint-50 comparison the reference and D2 first peaked at age 5, at 3.56% and 3.95% carrying drivers. Both returned to about 0.8% before late expansion. |
| C · Coordination across driver counts | With constant advantage, first 10% crossings for the four classes spanned 70 years in the reference and 72 in D2. With the midpoint at 50 both spanned 20 years. |
| D · Finite populations and extinction | A fivefold increase in capacity advanced the 4+ crossing by three years in both. With tenfold rarer mutation, neither reached that threshold by age 100. In a separate assay without recurrent hits, 100% and 99.85% of single founders were lost by 100 under the midpoint-50 schedule. Neutral losses were 91.4% and 93.95%. |
| E · Life history | Moving the schedule midpoint from 40 to 60 shifted the first 1+ crossing from 50 to 70 in both new simulations. This tests sensitivity to imposed timing. It does not derive the timing from species lifespan or test cross-species incidence. |

**Remaining discrepancy.** Combining a larger pool, longer division interval and lower mutation gave 42.12% versus 28.48% with 4+ drivers at 100. The −13.64-point discrepancy exceeded estimated simulation noise even after accounting for all 1,616 comparisons. The full histogram retains division history and stored fitness and preserves the original transition law for these count outputs under the documented assumptions. Neither implementation tracks the identity of every founding clone.

## E · Test a direct link before adding mechanisms

Let $Q_j(a,T)$ be the expected fraction carrying **at least** $j$ drivers at age $a$, for a population whose selection schedule has midpoint $T$. The expectation is over simulated populations, each normalized by its own total. Write $p_j=Q_j-Q_{j+1}$. We used the [previously defined](DEGREGORI_REDUCTION.md) selection profile, mutation probability 0.001 per daughter, adult interval 40 weeks, and capacity 10,000. We ran 96 full histories and 512 D2 histories at each of 19 midpoints $0,5,\ldots,90$, for 1,824 and 9,728 new histories respectively. We never adjusted cell-process parameters within these histories to fit diagnoses.

First hold $T=50$ fixed and fit only one positive multiplier to the European adult counts at ages 25–84. The *only* change between candidates here is the quantity multiplied. The simple fourth-hit idea fails this test. The full weekly finite sample had zero fourth-hit opportunities in at least one fitted group, so the literal Poisson fit was infeasible. Zero sampled opportunities do not prove that the true probability is zero.

| D2 link with a single scale | Adult MAPE including 85+ | Predicted 80–84 → 85+ |
|---|---:|---:|
| All mutants $Q_1$ | 64.16% | 3539 → 3542 |
| Estimated fourth-hit flow | 126.78% | 9173 → 6827 |
| Fraction with one to three drivers | 56.85% | 2954 → 1437 |
| European rates per 100,000 person-years | | 2088 → 1895 |

A downturn by itself is a weak requirement. The timing, magnitude and preceding decades matter.

### A bound on what reweighting can fix

For the single midpoint 50 we also allowed **any five nonnegative age-independent weights** on cells with 0, 1, 2, 3 and 4+ drivers. Over the 13 European groups we minimized the largest absolute proportional error, even permitting a background contribution from wild type. The minimum worst-group error was **56.53% for D2 and 56.93% for the full simulation**. Across the 19 single midpoints the best was 9.31% and 9.36%, respectively, at midpoint 25. These are numerical bounds on fixed simulated arrays in this five-class family. They do not exclude a nonlinear link, changing rates, finer driver classes or different simulation parameters.

The [linear program](../scripts/deg_limits.py) uses group means divided by observed rates as a matrix $B$, minimizing $\epsilon$ subject to $1-\epsilon\le Bw\le1+\epsilon$ and $w\ge0$. It checks primal and dual feasibility and their objective gap. The bound is a maximum error. MAPE elsewhere is a mean error.

## F · A small extension that works in Europe

For the main candidate, define weights

$$
w_T = \frac{\exp[-(T-m)^2/(2s^2)]}{\sum_v\exp[-(v-m)^2/(2s^2)]}
\quad\text{and}\quad
I(a) = C\sum_T w_T\, [Q_1(a,T)-Q_4(a,T)].
$$

The three fitted values for D2 were **$C=4213.66$ cases per 100,000 person-years, $m=53.35$ years and $s=14.13$ years**. These index a truncated discrete distribution. Its actual mean and standard deviation were 53.24 and 13.96 years. Switching to the full process gave $C=4405.37$, $m=53.72$, $s=14.16$ and an adult error of 3.22%. The timing parameters describe an effective distribution. Fitting them to incidence is an extra assumption about tissue or population composition, even with frozen conditional dynamics.

At 80–84 versus 85+, the D2 mixture gives the following **unmeasured predictions**.

| Mean fraction | 80–84 | 85+ |
|---|---:|---:|
| Any driver | 79.26% | 90.36% |
| At least four | 28.90% | 46.83% |
| One to three | 50.36% | 43.53% |

The increase in 4+ cells exceeds the increase in all mutant cells. This is why the intermediate group shrinks. These large fractions refer to a hypothetical modeled compartment. Interpreting them as frequencies among people or measured blood cells would be incorrect.

With $K$ the driver count and age-independent weights $h_j$ assigned to the five classes,
$E[h_K]=h_0+\sum_{j=1}^4(h_j-h_{j-1})Q_j$.
All four pooled tails increased in the final comparison. No nondecreasing sequence of class weights can give the observed decline for this mixture. We must explain why the opportunity to contribute an **additional diagnosis** decreases for at least one transition, or change the assumptions. A lower contribution to new diagnoses does not mean that a more mutated cell is biologically safer.

### What does the signal measure?

* **Burden.** Cells with one to three drivers contribute equally. Higher classes may have already passed the event of interest. This is a rate model. There is no explicit removal upon diagnosis, state marking a prior diagnosis, clinical delay or exclusion of descendants of a prior case.
* **New mutations.** Alternatively, suppose every new acquisition of driver two, three or four has the same small chance of yielding a new diagnosis. For the reference simulation, the [instrumented process](../scripts/deg_events.py) records daughters from each exact parent class, before niche retention. The expected annual mutation flow sums the number of opportunities times $\mu$ for those classes. It is the predictable event intensity accumulated over draws. We also counted the actual draws. The observation procedure leaves the simulated histories unchanged.
* **Why the two almost agree.** In a steady adult compartment, at the same per-cell division rate in the contributing classes, the expected flow is proportional to their combined abundance. Using the reference burden weights, the ratio of expected hits per population-year to the intermediate fraction ranged only from 19.96 to 20.87 across adult groups. Expected hits went from 10.08 to 8.67 in the last two groups, compared with realized means 10.11 to 8.70. For D2 we use a renewal estimate of pre-thinning daughter opportunities. The programmed D2 mutation probability is a separate effective quantity. A derivative of $Q_4$ includes differential growth and changing denominators and cannot be equated to fourth-hit flow.

The [cutoff study](DEGREGORI_CUTOFFS.md) replayed the same histories, verified every recorded count and recovered up to 18 observed drivers. A smooth contribution proportional to $0.604^{j-1}$ for $j\ge1$ gave 3.48% adult error and predicted 1836 at 85+. This is **exactly equivalent in the mean** to a mixture of independent upper boundaries with a geometric distribution. A unique biological threshold at four is unsupported. The two-parameter alternative fixing $m=50$ and using one to four drivers achieved 4.66% error. Which stages contribute trades off against the assumed timing.

### Calibration and alternative explanations

The [European development series](DEGREGORI_EXTERNAL.md) pools 15 national registries, both sexes, 2008–2017, all sites excluding C44 under the CI5plus definition. We summed cases and person-years. We averaged modeled annual intensities uniformly within each five-year group, using ages 85–94 as the main approximation to the open group. Rates throughout are per 100,000 person-years. We fitted ages 25–84, then summarized all 13 adult groups by the mean absolute percentage error (MAPE), weighting groups equally. The 85+ European result was known from prior work, so all European comparisons are retrospective.

We [compared 90 specifications per simulator](../scripts/deg_bridges.py). They included cumulative burdens, opportunities for mutant and less advanced cells to meet (the within-population product of complementary fractions), expected hits 1–4 separately and in combinations, intermediate classes and the first annual census with a pooled class above 50% in each history. We considered a single timing, an estimated spread centered at 50, a free center and spread, selected 5- and 10-year delays, and two bell curves without cell states. We used the same annual ages, group boundaries and exposures. When fitting the mixture we used four deterministic starts, center 0–90 and width 2–45. The rate multiplier matches total calibration cases for each trial shape. Least squares on signed square roots of Poisson deviances chooses the best converged start. This is a fitting criterion, with potentially large residual error relative to sampling uncertainty. Local optima are possible.

Two additional controls use attenuation by $\exp[-c((a+0.5)/100)^4]$ or one progression per originally susceptible tissue unit. For conditional mean burden $q_a$, the latter gives $\exp(-\alpha\sum_{u<a}q_u)[1-\exp(-\alpha q_a)]$ before mixing. It counts events per original unit. Conditioning instead on being event-free would remove that survival factor for one homogeneous unit. Registries can count multiple primaries.

| Age-mixed model | Deviance 25–84 | Adult MAPE | 80–84 → 85+ |
|---|---:|---:|---:|
| D2, 1–3 drivers | 2370 | 2.91% | 2122 → 1834 |
| Full weekly model, 1–3 drivers | 2873 | 3.22% | 2129 → 1831 |
| Full weekly model, expected hits two to four | 3121 | 3.11% | 2136 → 1848 |
| Full weekly model, expected fourth hit | 22973 | 11.00% | 2272 → 2346 |
| D2, estimated fourth hit | 23368 | 10.68% | 2213 → 2086 |
| D2, any driver | 11299 | 8.39% | 2272 → 2430 |
| D2, 1–3 drivers with 5-year delay | 1800 | 3.25% | 2091 → 1759 |
| D2, any driver with attenuation | 2281 | 3.42% | 2102 → 1833 |
| D2, any driver with one event per unit | 2636 | 3.50% | 2110 → 1882 |
| Observed | | | 2088 → 1895 |

We chose the 1–3 driver rule as an interpretable working hypothesis during European development and fixed it before the external comparisons. It has 2.89% error over fitted groups. A delay improves fitted deviance but also shifts the fitted timing center to 47.64. A fourth hit alone even changes the sign of its late prediction between simulators. The [earlier C models](DEGREGORI_DOWNTURN.md) can fit the incidence data more closely without preserving the reference cellular dynamics.

* **Grouping sensitivity.** Approximating 85+ by 85–89, 85–94 or 85–99 gives 1982, 1834 or 1658 for D2. This is substantial uncertainty. Actual single-year exposures would improve the comparison.
* **Calibration sensitivity.** Fitting only 25–64 gives 2323 → 2137 and 4.61% adult MAPE. Fitting through 85+ gives 2142 → 1868 and 2.82%. The direction is more stable than the level.
* **Ages below 25.** The adult model fails in childhood. Its first two five-year rates are about 119 and 143 compared with 19.5 and 10.6. Preserving early cellular expansion does not imply a correct childhood diagnosis model.

## Two independent checks on diagnosis rates

### Transfer the European parameters unchanged

We [fixed 191 curves](../scripts/deg_transfer.py) including cutoff and earlier C controls before scoring the [geographic series](DEGREGORI_EXTERNAL.md). The matched comparison uses all 13 adult groups and gives equal weight to each of three new countries in [CI5plus](https://ci5.iarc.who.int/ci5plus/download/).

| Geography | Observed 80–84 → 85+ | Error with the European 1–3 driver curve |
|---|---:|---:|
| Australia, pooled registries | 2613 → 2628 | 15.56% |
| New Zealand | 2545 → 2662 | 9.95% |
| Republic of Korea | 1798 → 1598 | 23.23% |

The overall MAPE was 16.24%, compared with 16.25% for one event per unit, 18.07% for fourth hits and 15.64% for an earlier detection model calibrated through the European 85+ group. Estimating just a local scale from ages 25–64 gave 15.28% over ages 65+. Only Korea exhibited the European direction. We have no basis for a universal downturn at 80.

[Public Health Scotland, Scottish Cancer Registry](https://www.opendata.nhs.scot/dataset/annual-cancer-incidence/resource/0b163930-94e7-4ecd-9c8a-ba252dc1011c) gives 2787, 2871 and 2563 at 80–84, 85–89 and 90+ during 2020–2024. The European model gives 2122, 1982 and 1497 using 90–99, or 1686 using 90–94. It turns too early and underestimates all three groups. This different period includes the pandemic and a slightly different cancer definition including C97. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

### Refit locally through age 84 and predict 85+

We designed [this further check](../scripts/deg_forecast.py) after the geographic comparison. We used the same CI5plus years, sexes and sites in **12 other countries**, excluding the prior European countries, the UK, US, Puerto Rico, Canada, Israel and the three countries above. Among all-population registries with 260 complete sex-year-age cells and positive exposures, we selected one per country by maximum person-years at 25–64. We estimated each model separately on local 25–84 data. The selection and calibration code excluded the 85+ case counts. We saved all forecasts before loading those outcomes for scoring. This assesses a rule that can adapt to local data. The registries do not represent entire countries.

| Rule | Mean absolute percentage error at 85+ |
|---|---:|
| D2, 1–3 drivers | **10.72%** |
| Same with a five-year delay | 11.47% |
| Carry forward observed 80–84 rate | 12.16% |
| Earlier linear precursor supply and power-law conversion | 15.65% |
| Logistic bell | 16.06% |
| Any driver with attenuation | 16.12% |
| Any driver with one event per unit | 16.68% |
| Estimated fourth hits | 18.89% |
| Any driver | 26.82% |
| 1–3 drivers with timing center fixed at 50 | 27.03% |

The earlier precursor control uses the [collaboration model](CANCER_INCIDENCE_COLLABORATOR_NOTE.md) with its linear supply, baseline plus power conversion, and an integrating-factor solution with monthly Simpson quadrature. All fitted controls use the same local calibration groups. The intermediate rule beat the carry-forward forecast in seven of twelve comparisons. It predicted ten decreases and got the direction right nine times, matching an always-decrease rule because nine registries fell.

| Registry | Observed 80–84 | Predicted 85+ | Observed 85+ |
|---|---:|---:|---:|
| Argentina, Mendoza | 1414 | 1386 | 1700 |
| China, Beijing City | 1447 | 1566 | 1192 |
| Colombia, Cali | 1886 | 1991 | 1962 |
| France, Loire-Atlantique | 2001 | 1564 | 1944 |
| Germany, Schleswig-Holstein | 2375 | 2080 | 2480 |
| Italy, Palermo | 1887 | 1855 | 1706 |
| Japan, Miyagi Prefecture | 2404 | 2362 | 2389 |
| Poland, Kielce | 1393 | 1077 | 1106 |
| Spain, Murcia | 1925 | 1649 | 1764 |
| Switzerland, Vaud | 2114 | 1898 | 1958 |
| Thailand, Chiang Mai | 964 | 865 | 790 |
| Türkiye, Izmir | 1420 | 1299 | 1180 |

[Paired resampling](../scripts/deg_limits.py) of the twelve registries 20,000 times gave the following differences in mean absolute percentage error, in points, with 95% percentile intervals. Negative favors the 1–3 driver rule.

| Comparator | Difference | Interval |
|---|---:|---:|
| Carry forward 80–84 | −1.43 | −7.64 to +4.39 |
| Earlier precursor model | −4.93 | −11.84 to +1.54 |
| Estimated fourth hits | −8.17 | −15.65 to −0.60 |

This small, nonrandom sample provides exploratory evidence against the fourth-hit proxy. It does not establish superiority over carry-forward or the earlier precursor model. Intervals ignore model selection, multiplicity, timing uncertainty and common biases across registries.

## What the literature changes and what to ask next

The [literature review and derivations](DEGREGORI_BRIDGE_LITERATURE.md) cover progression, clone establishment, clinical delays, selection among survivors and ascertainment. [Luebeck and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC3746830/) explicitly model growth to detection. [Watson and colleagues](https://www.nature.com/articles/s41586-026-11269-x) simulate an AML endpoint requiring a four-driver clone exceeding half the population before 85. Our fourth-hit comparator is a **different** quantity. Even a first crossing of 50% by all four-driver cells pooled can precede the first such crossing by one lineage. These comparisons cannot reject their AML model. We make no priority claim for a mathematical form.

The research opportunity is to keep the same calibrated competition process while testing why the cells capable of contributing another registered primary become less abundant. A testable distinction is whether the decline persists in the presence of a growing pool of advanced cells. Three questions for the collaboration follow.

1. Which tissue and precursor stages can plausibly stop contributing to **new primaries** after progression? A driver count alone may be a poor staging variable. Track identified lineages and exclude events already registered.
2. In a single tissue, do intermediate clones thin out from 80–84 to 85–89 to 90+ while advanced clones keep expanding? Measure co-occurring drivers, absolute sizes, turnover and mutation flow in the same age groups. Variation in division rates separates a burden rule from an event rule. Serial samples and a comparison group without subsequent disease help separate progression from assay sensitivity.
3. Does the late diagnosis pattern persist with stable surveillance and known person-years by single year of age? Link prediagnostic samples to incident primaries and analyze ascertainment and mortality separately. A decline confined to less intensively examined patients would weaken the proposed biological explanation.

## Reproduction

Start with the existing European count table from the [handoff](DEGREGORI_HANDOFF.md) and follow the [D](DEGREGORI_REDUCTION.md), [D2](DEGREGORI_FINITE.md) and [C](DEGREGORI_DOWNTURN.md) instructions for the reference simulations, frozen approximation and prior controls. The [data notes](DEGREGORI_EXTERNAL.md) identify the public downloads and hashes. In the project environment run the following from the checkout root. Omit the two download flags after caching the data.

```sh
python -m scripts.deg_events --workers 3
python -m scripts.deg_library
python -m scripts.deg_bridges
python -m scripts.deg_cutoffs
python -m scripts.deg_external --download
python -m scripts.deg_scotland --download
python -m scripts.deg_transfer lock
python -m scripts.deg_transfer evaluate
python -m scripts.deg_forecast lock
python -m scripts.deg_forecast evaluate
python -m scripts.deg_limits
python -m pytest -q tests/test_deg_*.py
```

[Local results](../output/deg-study/bridge/) include a weekly panel, D2 panels by timing, fits by model, locked forecasts and scores. The geographical comparison uses `forecasts.json` and `geographic.json`. The local comparison uses `forecast/locked.json` and `forecast/scores.json`. The numerical bounds and paired differences are in `limits.json`. Repeating the study reuses checkpoints. An offline replay from existing checkpoints preserved all seven main result hashes including the two fitted libraries. The scripts and small reports are versioned. Data and simulated histories stay local.
