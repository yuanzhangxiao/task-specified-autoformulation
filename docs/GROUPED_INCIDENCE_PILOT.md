# Predicting age-specific incidence from grouped counts

14 December 2026 · [Local illustrated report](../output/cancer-incidence-20261214/REPORT.html)

## Scope

This research adapter handles counts and person-years in five-year age groups. The pilot used a collaborator's tables and model description. It did not run a language model. The observation rule, bounded equation grammar, retrospective splits and transfer question were supplied by the analyst. The existing restricted ODE engine compiled and integrated all candidate equations. The program selected equations and coefficient changes. The public instruction interpreter does not yet infer this observation rule.

The grouped rows are cross-sectional rates. They do not track an individual, the time of cancer onset or even a single birth cohort. The model uses age as the independent variable. Treat its internal pool as a hypothesis. This is a scientific modeling feasibility check only.

## Inputs and reproduction

Ferlay J, Colombet M and Bray F, [Cancer Incidence in Five Continents, CI5plus, IARC CancerBase No. 9](https://ci5.iarc.who.int/ci5plus/), Lyon, International Agency for Research on Cancer. The collaborator supplied an extract of summary 2024 v1.1 accessed on 14 December 2026. Two members of the supplied ZIP are required.

* `outputs/modeling_incidence_life_span/data/ci5_pooled_all_cancers.tsv` provides pooled cases and person-years, excluding C44, from 15 European registries over 2008–2017.
* `outputs/wpg/wpg_apc_table.tsv` provides annual cells by registry, sex, site and age. Canada excludes Nova Scotia, Northwest Territories, Nunavut, Quebec and Yukon. Israel uses the entire registry once. The nested subgroup is excluded. Use the all-cancer denominator once. The combined colorectal rows double-count person-time and were excluded. Only the sensitivity analysis also reads breast and prostate counts.

Run with the CasADi extra installed. No files are extracted or executed from the archive.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.compare_age_incidence \
  "$HOME/Downloads/outputs_process_wiki_3.zip" output/incidence-reproduction
.venv/bin/python -m pytest -q tests/test_grouped_incidence.py
```

Repeat the command to resume. Use a fresh directory if the tables, script, engine or recorded library versions change. Each fit and each fitted edit is checkpointed with a digest. The program saves the selection after the first round, saves the additional period predictions before scoring older groups, and writes all numerical diagnostics to `results.json`. No benchmark data or other project split is used.

## Observation and comparison

Let age be a, supply be s, conversion be ρ and the hidden pool be L.

```text
dL/da = s(a) − ρ(a)L,      L(0) = 0
I(a) = ρ(a)L,              dJ/da = I(a),       J(0) = 0
expected cases in [l,u) = person-years × (J(u) − J(l)) / ((u − l) × 100000)
```

J is an integration device. Uniform exposure density within each bin is an assumption. Eight candidate families are defined in `grouped_incidence.candidates`. For each shape the scale estimate is total cases divided by total unit-scale predicted counts. The remaining parameters use bounded least squares on signed square roots of Poisson deviance, eight deterministic Halton starts and 300 evaluations per start. There is no claim of global optimality or Poisson-calibrated confidence intervals.

Fit ages 25–64, rank by deviance on 65–74, refit through 74 and evaluate 75–84. Then refit through 84 for separate diagnostics. The observed open interval 85+ has no assumed upper limit for primary evaluation. The 85–89, 85–94 and 85–99 uniform averages are sensitivity scenarios. The dashboard had previously analyzed the European ages. This is a retrospective split.

The selected model is the existing dashboard family s = A(a/50), ρ = B + C(a/100)^p. It attained 3.52% mean absolute percentage error on the two older groups. The free inflow exponent was slightly better at 3.01% on those groups after losing the earlier comparison. The fitted curve misses the direction of the change between the older groups.

## Transfer and hypothesis generation

The following post-hoc question arose after looking at the shared curve's stratified errors. Can one shape parameter change consistently across populations? The challenge applies when the linear supply and power conversion family is selected.

1. In each sex, fit one of m, log B, log C or p on the earlier registry's three decades starting in 1978, 1988 and 1998, age 25–69, with a separate scale per decade. Allow s = A(a/50)^m. Use a 41-point search and bounded scalar refinement around the best grid point. Compare with a descriptive control multiplying predicted bin rates by (midpoint/50)^δ.
2. Choose one edit by total historical deviance, transfer it to the other registry in 2008–2017, estimate one level on ages 25–54 and evaluate three older age groups. Repeat in both directions. Subtract breast and prostate counts in a separate sensitivity analysis, retaining the original European shape as reference.
3. Where both histories select the same all-cancer edit, average their estimates. Transfer the fixed shapes to Denmark and Norway in 1998–2007 using the same level calibration and evaluation. These populations also contribute later years to the European reference. This is historical transfer, not a prospective forecast.

Each mean below gives equal weight to twelve age-by-sex-by-population cells. The descriptive control received a single shape adjustment. The ODE procedure chose from four.

| Comparison | Shared shape | Descriptive adjustment | Revised ODE |
|---|---:|---:|---:|
| Canadian subset and Israel | 35.43% | 11.83% | 9.08% |
| Same, excluding breast and prostate | 19.30% | 7.00% | 6.78% |
| Denmark and Norway | 30.40% | 6.74% | 6.47% |

The small differences between corrections do not identify a mechanism. Age and sex differences in population incidence are already documented by [Rodet et al.](https://onlinelibrary.wiley.com/doi/10.1002/ijc.70244). The lung findings of [Zhuang et al.](https://pubmed.ncbi.nlm.nih.gov/39633048/) motivate a tissue-specific question. Their experimental subjects and the registries do not form a common study population.

For a falsifiable prediction, define L(a) = A a (a/50)^m / (m+1) − J(a). The scale cancels in L(65)/L(40). The two fitted revisions imply 2.54 and 1.13 for men and women respectively. A shared pool with an age adjustment only in diagnosis ascertainment implies 1.64 in both groups. These are conditional model outputs. A biologically meaningful comparison needs a specific site, an independently defined precursor measure and new observations. Incidence alone cannot determine both s and ρ. Any admissible s with L = ∫(s − I) positive after birth gives the same observed I by setting ρ = I/L.
