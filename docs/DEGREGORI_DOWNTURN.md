# Can competition explain the late decline in adult cancer incidence?

One competitive state was enough to fit the adult incidence curve **if we added a mechanism for decline**. Slower turnover and reduced detection gave nearly identical age-group rates. The fit alone cannot establish which process changed. The best fits also put the change from negative to positive selection before the first observed adult group. They offer little evidence for a switch during adult life.

## What was measured

We reused the [European development table](GROUPED_INCIDENCE_PILOT.md) for 15 pooled CI5plus registries, both sexes, 2008–2017, all cancers except C44. Cases per 100,000 person-years at ages 75–79, 80–84 and 85+ were 2048.62, 2088.42 and 1894.61. These data compare different people, tissues and cohorts. They locate the highest grouped rate at 80–84 but give neither a precise turning age nor a trajectory within 85+.

The deterministic search used 13 adult groups from 25–29 through 85+. Every European group had already been inspected. We assessed transfer on the aligned 13 groups from [NCI SEER Table 2.7](https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&sectionSEL=2#table2), all sites, both sexes, all races, 21 US areas, 2013–2017. This is a retrospective comparison with different case definitions, calendar periods and populations. No US rates went into fitting, scaling or selection.

## Biological assumptions and equations

[Rozhok and DeGregori](https://elifesciences.org/articles/39950) compared constant and age-dependent selective advantages in a stochastic population of competing cells. Here we impose a two-type ODE inspired by that comparison. It omits cell division histories, distinct driver classes, random extinction and variation across people. We have no measurement of precursor abundance in the registry table. All cell fractions below are latent.

Use age in centuries $t=a/100$. For a fixed pool, let $p$ be the mutant fraction and $n=1-p$ the normal fraction. The same flux enters one type and leaves the other.

$$
p(0)=0, \qquad p'=r(t)\{un+s(t)np\}, \qquad n'=-p', \qquad I=C r(t)D(t)p.
$$

The effective input $u$ and differential replacement coefficient $s$ have units per century. Relative turnover $r$ and relative detection $D$ are dimensionless. The fitted scale $C$ absorbs the pool size and baseline event rate per 100,000 person-years. This instantaneous observation law omits delays, precursor depletion by diagnosis and selective survival. It adds a separate assumption to the competition model. Birth initializes the adult trajectory. We make no childhood fit or inference.

Let $S=\sigma\tanh[k(t-\theta)]$ and $A=\exp(-ct^q)$. We enumerated the following families, with no fitted age cutoff for a late decline.

| Family | Selection $s$ | Turnover $r$ | Detection $D$ | Hypothesis |
| --- | --- | --- | --- | --- |
| Fixed | $\sigma$ | 1 | 1 | Constant positive selection |
| Monotone | $S$ | 1 | 1 | Changing advantage alone |
| Turnover | $S$ | $A$ | 1 | Fewer replacement opportunities and fewer progression events per mutant |
| Detection | $S$ | 1 | $A$ | Only the observation process attenuates |
| Reversal | $S-dt^q$ | 1 | 1 | A late competitive disadvantage can shrink the mutant fraction |

With constant or increasing $s$, the solution remains in $[0,1]$ and cannot turn downward from its initial rise. At any interior point with $p'=0$, the derivative of $u+s p$ is $s'p\geq0$, and constant selection gives an autonomous equation with no crossing of equilibria. Thus both controls must miss the downturn under their observation law. For turnover at positive $p$, incidence falls when $-r'/r>p'/p$. The analogous test for detection substitutes $D$ for $r$.

The odds $z=p/(1-p)$ obey the **linear** ODE $z'=ru+r(u+s)z$. This is an exact change of variables for the proposed deterministic dynamics. It does not establish equivalence to Auke's linear lesion equation, which uses a different source, removal rule and observation law. Detection and diminished progression have identical mathematical effects when either enters only as the same multiplier on incidence. Turnover here also modifies cellular dynamics, so its close match to detection is numerical.

## Results

For the primary comparison we assumed uniform exposure within each age group, taking 85+ as ages 85 up to 95. The tables show the lowest European count deviance per family. MAPE averages absolute percentage errors equally across groups. The final change is the rate at 85+ minus that at 80–84. The observed changes were −193.81 in Europe and −191.70 in the US.

| Family | $q$ | European deviance | European MAPE | US MAPE | Fitted 80–84 | Fitted 85+ | Final change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | — | 23627.37 | 9.27% | 11.07% | 2133.19 | 2253.10 | +119.91 |
| Monotone | — | 4087.81 | 2.85% | 7.66% | 2056.03 | 2083.56 | +27.53 |
| Turnover | 4 | 255.03 | 0.84% | 7.96% | 2074.47 | 1897.43 | −177.03 |
| Detection | 4 | 250.47 | 0.84% | 7.97% | 2071.01 | 1899.30 | −171.70 |
| Reversal | 8 | 670.61 | 1.22% | 7.92% | 2126.48 | 1889.07 | −237.41 |

The lowest US MAPE belongs to a curve that misses the direction of the last change. European deviance remains large even for small relative errors in these very large counts. We do not assign a statistical winner or interpret small differences as evidence for a mechanism. Families vary in complexity and the optimized objective weights large counts more heavily.

### How sensitive are the conclusions?

* **Crossover.** Primary turnover and detection fits put the selection crossover at ages 9.5 and 8.2. Both are extrapolations. A separate post-hoc European check restricted $100\theta$ to 35–55 for all ten variable-selection variants. Every best fit per power reached the lower bound of 35. The fitted turnover and detection MAPEs deteriorated to 3.24% and 3.28%, though both retained the last decline. For reversal, $\theta$ sets the crossover of the unmodified $S$ only.
* **Open group.** Refitting with upper endpoints 90, 95 and 100 chose powers 8, 4 and 4 for turnover and 8, 4 and 2 for detection. At endpoint 90 both peaked in the 75–79 group. Keeping primary parameters fixed while changing those endpoints gave 85+ turnover rates of 1979, 1897 and 1804. The apparent precision of an interpolated peak is misleading.
* **Parameters.** The primary turnover, reversal and monotone fits reached the lower bound on $k$. In turnover and detection, ratios of largest to smallest singular values of the range-scaled residual Jacobian after profiling $C$ were about 5485 and 1852. These are local sensitivity diagnostics that depend on coordinates and bounds. The fitted magnitudes and hidden fractions should not be taken as uniquely estimated biological quantities.

### Predictions that could distinguish the mechanisms

The primary turnover and detection curves differ by at most 3.47 cases per 100,000 person-years over the 13 European groups. Their predictions below describe hypothetical tissue with a single, consistently defined precursor type.

| Family | Mutant fraction at 80 → 90 | Relative turnover at 80 → 90 | Relative detection at 80 → 90 |
| --- | --- | --- | --- |
| Turnover | 0.879 → 0.964 | 0.737 → 0.613 | 1 → 1 |
| Detection | 0.909 → 0.981 | 1 → 1 | 0.758 → 0.641 |
| Reversal | 0.859 → 0.803 | 1 → 1 | 1 → 1 |

To test these predictions, first select one tissue, a mutation class and the denominator of susceptible cells. Estimate clone trajectories and cell division independently of the incidence curve, then compare clinical ascertainment against consistent surveillance. Under the turnover assumptions $I/(rp)$ is constant. Under detection, independent ascertainment of disease should remove the decline if all other assumptions hold. Reversal predicts declining abundance despite unchanged turnover. Cross-sectional pooled all-cancer rates cannot directly calibrate these tissue-level quantities. Neither the fitted age dependence nor a declining cell fraction by itself establishes a causal role for tissue maintenance.

## Reproduction and verification

Run in the project checkout with the existing local snapshots.

```bash
.venv/bin/python -m scripts.deg_downturn --fit-only
.venv/bin/python -m scripts.deg_downturn
.venv/bin/pytest -q tests/test_deg_downturn.py
```

The [script](../scripts/deg_downturn.py) supports explicit paths via `--counts`, `--seer` and `--out`. It saves one atomic checkpoint per start in [the local output directory](../output/deg-study/c/), binding the run to input and script hashes, package versions and search settings. Repeating a command resumes the same search. Use a fresh directory if those inputs change. The [frozen inventory](../output/deg-study/c/frozen.json) retains all 33 fitted curves, parameters, bounds reached, sensitivity diagnostics and group predictions. The [late-shift check](../output/deg-study/c/adult-shift.json) is European only. The [transfer summary](../output/deg-study/c/summary.json) adds SEER scores after freezing the European choices.

For each of 11 variants and three endpoints, use eight deterministic starts with up to 300 least-squares evaluations each. Fit signed square roots of Poisson deviances, profiling $C$ to match total cases. Search $\log_{10}u\in[-5,0]$, $\sigma\in[0.1,45]$, $k\in[1,30]$, $\theta\in[0.05,0.55]$, $c\in[0,5]$, $d\in[0,120]$ with $q\in\{2,4,8\}$ when applicable. The powers were specified by the investigators. Count deviance selects both the start and power within each family. Local convergence does not guarantee a global minimum.

The solver uses integrating factors and Simpson quadrature on a quarterly grid. Replaying all 33 retained fits at 16 steps per year changed grouped rates by less than $3\times 10^{-8}$ in relative terms. [Tests](../tests/test_deg_downturn.py) compare each family with direct numerical integration of the nonlinear competition equation, verify group averaging and profile scaling, and exercise invalid inputs and frozen resume.
