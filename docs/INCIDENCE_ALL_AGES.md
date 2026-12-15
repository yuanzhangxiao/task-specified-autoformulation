# Which ages distinguish the incidence models?

14 December 2026 · [Illustrated report](../output/incidence-all-ages-20261214/REPORT.html) · [Model ledger](../output/incidence-all-ages-20261214/models.csv) · [Age groups](../output/incidence-all-ages-20261214/groups.csv)

This is a retrospective calibration study on the pooled incidence counts. It leaves the [original proposals](PUBLIC_AGE_PROPOSALS.md), [model revision](PUBLIC_AGE_REVISION.md) and [earlier forecast comparison](GROUPED_INCIDENCE_PILOT.md) unchanged. All errors here are in sample. The model inventory was developed using adult rates. We asked how well those same hypotheses describe different age ranges. We did not ask for new hypotheses after sharing the full table.

## Comparison

The rows give mean absolute percentage error across groups, weighted equally. Each column uses an independent fit. As before, the fitting objective is Poisson deviance on the counts. At the same percentage error a group with more cases contributes more to that objective. Compare deviance only within one age window.

| Model | 25–84 | 25+ | 0–84 | All 18 groups |
| --- | ---: | ---: | ---: | ---: |
| P108, original | 5.77% | 6.40% | 22.31% | 22.14% |
| E102, logistic growth times decay | 15.83% | 16.36% | 22.08% | 20.37% |
| P108, previous revision | 0.89% | 1.90% | 12.14% | 12.50% |
| Constant plus product | 0.98% | 1.96% | 9.30% | 9.76% |
| Constant plus product with a squared factor | 0.97% | 1.96% | 9.19% | 9.66% |
| Collaborators' linear supply and power conversion | 0.89% | 0.84% | 12.55% | 11.83% |

* **25–84.** The previous revision wins on deviance, 209.37 versus 453.32 for the collaborators' form. The mean percentage errors are nearly equal. The revised product is equivalent to the original P108 expression after allowing a nonzero initial precursor level and a new scale. The collaborators' separate pool loses precursors as incidence occurs. See the [change of variables](PUBLIC_AGE_REVISION.md#model-and-exact-equivalence).
* **25 and older.** The observed rate falls from 2,088.42 at ages 80–84 to 1,894.61 at 85+, in cases per 100,000 person-years. Fitting these groups along with the earlier adult groups gives 2,035.77 and 2,037.02 for the previous revision, versus 2,052.42 and 1,901.83 for the collaborators' model. Allowing the supply exponent to vary gives a small deviance improvement from 460.10 to 458.91. The exponent is about 1.014.
* **Including childhood.** The best original 20B proposal changes from P108 to E102. A previously unselected automatic revision beats both. In the all-age fit its rate is 15.028 + 2042.116 y(1 − z)². Its deviance of 6,029.33 is within 1% of the simpler constant plus product at 6,087.35. The latter uses no square. A positive constant accommodates early cases but neither equation explains the decline from 19.47 at 0–4 to 10.59 at 5–9. The best curve predicts 15.06 and 15.65. None of the 43 fitted all-age curves decreases across these two groups.

The new all-age leader, `rate-z-2_1`, passed the original protection checks. On the original 65–74 selection groups it had slightly lower percentage error than `original_B` (2.20% versus 2.31%), higher count deviance (1,061.19 versus 1,012.54) and two edits versus one. The original procedure preferred simpler models within 5% of minimum selection deviance. Ages 75–84 did not decide between them. Adding childhood changes the result even with 85+ omitted.

For a nondecreasing curve confronting a drop from h to l, achieving relative errors at most e requires h(1 − e) ≤ l(1 + e). Thus at least one error must reach (h − l)/(h + l). The lower bounds are 29.54% for the childhood pair and 4.87% for the oldest pair. Positive P108 dynamics make both y and 1 − z nondecreasing, so these bounds apply to the revision and the two constant variants at any allowed coefficients.

## Reproduction

Use the existing study directory containing `counts.tsv` and the archived `batch`. Run from the project root in the project environment.

```bash
for first in 0 5
do
  for tail in 0 1 2 3
  do
    PYTHONPATH=src:. python -m scripts.refit_incidence_profiles \
      output/incidence-public-20261214 output/incidence-all-ages-20261214/final \
      --first "$first" --tail "$tail" || exit 1
  done
done
```

The first group index is 0 for birth or 5 for age 25. All equations start at birth. The table has 17 closed five-year groups and one open group, 85+. The tail argument omits that group at 0. Values 1, 2 and 3 approximate its exposure as uniform over ages 85–89, 85–94 and 85–99 respectively. The count and exposure enter once each. The table above uses 2 when including 85+. The advantage of the collaborators' model over revised P108 for adults including 85+ persists across all three assumptions. No exact within-group person-time weights were available.

Each window records 18 readable responses from 24 calls, 27 previously defined joint edits and eight reference forms. Six calls had no usable model. Of 53 entries in the central all-age comparison, two failed static checks and eight had no converged fit retaining the required term. They are excluded from numerical rankings. The optimizer uses eight deterministic starts per form and up to 300 evaluations per start, profiles nonnegative rate gains and checks integration accuracy. Checkpoints bind the inputs, code and numerical package versions. Repeating a command reuses matching results. Different inputs or code require a separate output directory. Nonlinear global optimality is unproven.

The counts pool registries, sexes and sites across 2008–2017. The rows describe different people at different ages. A fit across all relevant ages is useful for explanation, as in [Meza et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2570975/). It cannot identify latent biology by itself. Compare frozen alternatives on another population or period and, where possible, on an independent measurement distinguishing the hidden states. See also [Villaverde et al. on calibration and validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8769694/).
