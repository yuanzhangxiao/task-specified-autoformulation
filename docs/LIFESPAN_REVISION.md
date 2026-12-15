# Can an age model explain both declines?

This development experiment follows the [full age comparison](INCIDENCE_ALL_AGES.md). The pooled European age profile has already been inspected. This study changes the explanatory objective and does not revise earlier forecast scores.

## Information and cost

One batch of 24 fresh independent GPT-OSS-20B proposals. Paired seeds 100–111 use the public description with and without the earlier biological cues. Both get the same 18 European age groups, a request to explain the observed declines and intervening rise, and the original ODE interface. No prior equations, coefficients, collaborators' documents, individual records or external rates go to the model. Retain malformed or failed calls as failures. The open group counts once. Average rates over 85–94 under uniform exposure and check 85–89 and 85–99 as sensitivities. All ages in the European table are development data.

Normalize only the prior unambiguous notation cases. Fit each accepted proposal using the previous eight-start grouped Poisson likelihood. Advance the lowest deviance parent per prompt arm. Separately test the earlier all-age leader as an existing-model control. It has a free background and a product with one squared factor. Keep those components and refit their coefficients. Compare the original collaborators' form only as a frozen reference.

## Revision

Apply the same procedure to every advanced parent. First try the identical structure with a fit that protects the curve across groups. If the parent fails to reproduce the shape or has a relative error above 10%, try a small library of output edits. Let R be its existing nonnegative contribution before scaling. Keep its differential equations and initial-value rules. For a parent with an explicit prior background B, retain that separate coefficient.

    I(t) = S R(t) exp(−k t^p) + B + A exp(−h t)

Time t is age in centuries. Compare no attenuation and powers 1, 2, 4 and 8. Cross these choices with no transient, a decaying contribution, and a decaying contribution plus a constant. Do not duplicate an existing constant. No age cut points, individual band adjustments or external coefficients. S is positive. New active gains and decay rates are positive. The extra terms describe shapes. Their biological meaning is open. The grammar, bounds and thresholds are human choices motivated by the pooled data. The runtime chooses the edits.

Compare a count fit to a fit with explicit error limits, adapting the idea of [Orion's protected refit](PHASE_C_PROTECTED_READOUT.md). Check the instantaneous rate and state signs on the grid and verify forecasts at higher resolution. Local numerical failure cannot prove impossibility.

* Each predicted adjacent difference must have the observed sign. For declines require at least half the observed gap. Use age groups in their original order.
* Cap the absolute percentage error of each group at the larger of 5% and 110% of its original error. The worst original group must not worsen. Cap aggregate deviance at 110% of the parent's and compare the mean percentage error at 25–84 against the larger of 2% and 110% of its original value.
* Prefer a successful same-equation repair if it already passes and has no group above 10% error. Otherwise rank admissible alternatives by Poisson deviance, preferring fewer added coefficients within 5% of the best. Report abstention and the closest misses if no repair passes. Treat 10% as a separate adequacy target across groups. A relative improvement need not be adequate.
* Report every parent, the unconstrained and guarded fits, and their status. The protection limits and adequacy target are exploratory, without clinical significance.

## Evaluation boundary

Freeze the European shortlist and unscaled predictions before comparing populations. The earlier Canadian subset and Israeli observations cover 55–69 only. Compare all six rates with no refitting. A secondary diagnostic scales on 55–59 then scores 60–69. Assess the full curve separately on the US SEER 2013–2017 incidence table where available. Integrate under one year and ages one through four separately for its different grouping. No scores from these populations may be used to select, edit or tune a model. Previously inspected populations are retrospective transfer checks. Age profiles mix birth cohorts, sexes and sites. Neither a good fit nor transfer proves the hypothesized mechanism.

## Local comparison and assumptions

[Illustrated review](../output/incidence-lifespan-20261214/review/REPORT.html) · [Machine-readable bundle](../output/incidence-lifespan-20261214/review/review.zip)

The ACES batch was submitted as job 2547582. Its paired public request digest is `5aa8974918b74d341205b5a59427590e8e962c0f6a9b3bf3c131a4b198969508`. Its results are separate from the local study below.

While the job was queued, we added a deterministic construction experiment before evaluating the outside populations. It uses a human-specified one-state grammar motivated by previous development. This is a supplementary comparison, separate from the prior proposal arms. The input is the pooled table. No fitted state trajectories, maps from prose, hand-selected coefficients or collaborators' equations enter this construction.

Start x at zero and consider a constant source, source plus linear loss, or source plus linear amplification. Apply powers 1, 2, 4 and 8 to x. Use the result u directly or transform it to u/(1 + u) or 1 − exp(−u). For the constant source and direct power fix the source at one because its scale is absorbed into the output multiplier. All 36 fits passed numerical screening. Select one parent by minimum Poisson deviance per class. Apply the same output search to these three parents and, separately, the previous all-age model. The primary run tried 15 choices per one-state parent and 10 for the earlier model with a background already present. Include the same-form fit in those counts.

Fit with the original eight-start procedure for parents. Revisions start from fitted parent coefficients and up to three initializations of new rates, each with a 300-evaluation least-squares budget and a 300-iteration constrained SLSQP attempt. Age-group means come from the integrated instantaneous equation. The search uses automatic differentiation and two finer time grids for checks. States and instantaneous rates are checked at grid points. Positive kinetic rates remain in [0.001, 50] per century and positive rate multipliers have bounds [1e−10, 1e12]. Protection includes a numerical interior margin of 1e−6 in relative units for group errors, directions and the adult mean. A final check rejects solutions above the aggregate deviance cap. The optimization is local and can abstain when acceptable solutions exist. For instance, a numerical stabilization of the derivative near zero changed whether the poor linear-loss alternative returned a protected fit. It did not change the two leading revisions.

## Results with uniform exposure over 85–94

Each entry gives mean absolute percentage error over the indicated age groups. All European groups are development observations. Use external scores for assessment only.

| Model | European fit, 18 groups | US transfer, 19 groups | US ages 25–84 | Canadian subset and Israel, 55–69 |
| --- | ---: | ---: | ---: | ---: |
| One-state growth parent | 16.16% | 23.41% | 6.95% | 8.27% |
| One-state growth revision | 3.76% | 10.67% | 8.20% | 8.12% |
| Earlier three-state parent | 9.66% | 12.95% | 9.78% | 9.30% |
| Earlier three-state revision | 5.19% | 9.51% | 8.66% | 8.11% |
| Collaborators' model fitted across the same age groups | 11.83% | 19.52% | 6.45% | 8.78% |

For the new one-state model, time t is measured in centuries. Rates are per 100,000 person-years. The initial one-state parent used a positive multiple of 1 − exp(−x). The original state equation remains. Its coefficients are refitted.

```text
x′ = 0.00776735 + 10.85104 x, x(0) = 0
I = 7.0969 + 30.8366 exp(−50 t) + 3986.4582 (1 − exp(−x)) exp(−0.79309 t)
```

The earlier three-state parent used y(1 − z)² plus a background. The new revision retains that term with an age-dependent multiplier and adds an early decaying contribution.

```text
x′ = 0.201848 + 10.79277 x
y′ = 0.423618 x(1 − y)
z′ = −24.50965 z
(x,y,z)(0) = (0,0,1)
I = 11.2989 + 21.2674 exp(−50 t) + 4150.2293 y(1 − z)² exp(−0.84206 t)
```

Without protection the edited one-state model achieves 3.63% European error, but peaks a group early. Protection forces the increase from 75–79 to 80–84 to approximately 0.002 per 100,000, just above the numerical margin, versus the measured 39.80. Both revisions peak continuously near age 79.6. The one-state model predicts 19.33 → 11.47 for the first decline and 2068.51 → 1959.96 for the last. The observations are 19.47 → 10.59 and 2088.42 → 1894.61. Its largest relative error is 18.36% at 10–14. Neither revision satisfies the 10% target at every age.

The early decay rate hits its allowed maximum in both models. Europe pools the first five years. The US split offers an independent test. The one-state model predicts 31.52 and 16.28 for infancy and ages 1–4, against 24.2 and 21.6. Its early decline is too sharp. The highly similar adult curves and distinct early errors do not establish the biological identity of the hidden process. The two revisions remain alternative descriptive hypotheses. With the 85–89 assumption both choose attenuation power 8 instead of 1, so we cannot identify late curvature from this open group.

## Reproduction

The published [NCI SEER CSR Table 2.7](https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&sectionSEL=2#table2) includes a distinct all-sites age-specific incidence panel for both sexes and all races, 21 US areas, 2013–2017. Save its HTML as `$r/us/table-2.7.html`. The scorer validates its hash and headers. Group definitions, cancer inclusions and periods can differ from CI5plus. The secondary international comparison uses archived Canadian subset and Israeli rates from the [grouped incidence study](GROUPED_INCIDENCE_PILOT.md), without access to denominators. Each population contributes three rates and is scored both directly and with a secondary multiplier based on 55–59 only.

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
r=output/incidence-lifespan-20261214
old=output/incidence-public-20261214
.venv/bin/python -m scripts.prepare_lifespan_proposals "$old/counts.tsv" "$r/batch"
for tail in 2 1 3
do
  .venv/bin/python -m scripts.run_lifespan_revision "$old/counts.tsv" "$old/batch" "$r/frozen/control-$tail" --control --tail "$tail" || exit 1
  .venv/bin/python -m scripts.lifespan_stock_search "$old/counts.tsv" "$r/frozen/stock-$tail" --tail "$tail" || exit 1
done
.venv/bin/python -m scripts.report_lifespan "$r"
```

The job is already submitted. The one-time continuation command `bash scripts/hpc/finish_lifespan_aces.sh 2547582` waits for that submission, verifies cached receipts, runs each fresh arm, then writes `$r/with-20b/REPORT.html`. It stops after 36 hours waiting and never submits another GPU job. Run only one collector at a time. If the cluster job has finished and collection was interrupted, the same command resumes from matching checkpoints.
