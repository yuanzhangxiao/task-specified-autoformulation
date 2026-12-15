# Automatic revision of a grouped rate

## Scope and decision fixed before running the revisions

The starting point is the public-prompt winner P108 from [the original study](PUBLIC_AGE_PROPOSALS.md). Rebuild the graph from the archived 20B reply. Do not import prior parameter values, reference equations, predictions or biological labels. The investigator has already seen the previous extrapolation errors. This is a retrospective development experiment on the same population and age blocks.

Use the [Orion strategy](../work/agent-comms/2026-12-14-orion-automatic-readout.md) of optimizing the existing observation equation first, enumerating positive alternatives from the graph and protecting earlier behavior. The T2-specific eligibility rule requires a specified positive delay and an observed driver. This prompt supplies neither. The adaptation supports an output that is a product of two distinct state factors, each a state or its complement, without feedback from that output. It treats delay as optional. The two factors in P108 are the precursor fraction and the loss of protection.

1. Refit the parent from ages 25–64 using the original eight starts, positive coefficient bounds and 300 evaluations per start. Conditional on the latent trajectories, choosing the common multiplier to match total case counts is the exact Poisson optimum. If any two consecutive age groups have residuals of the same sign exceeding two square roots of expected counts, request one revision round. This is a discrepancy heuristic. Population counts can be overdispersed.
2. **Fixed state equations and coefficients.** Use Orion's term generator for two factors. Try the factors separately, their product and mixtures of up to three terms, with an optional nonnegative intercept. Require both factors to contribute. Compare with passing either factor through a single additional first-order filter, initialized at the starting factor value, on 25 log-spaced time constants from two bins through the fitting horizon. Integrate products before averaging. At each grid point fit the nonnegative gains by convex Poisson likelihood, verify the optimality gap, and mark numerical failures unresolved. Nominate one candidate by fitting deviance with a preference for simpler terms within 5% of the best. Freeze its terms and lag for refitting.
3. **Joint refit.** Test the original product as well as one local curvature edit at a time. Square a single state factor or a whole complement in a multiplicative term of a differential or output equation. Keep the coefficients and every dependency. For each form try no addition, an independent nonnegative constant, or one of the two original output factors as an extra positive contribution. Retain the product. Profile the scale and any extra gain jointly by conditional Poisson fitting. Each graph gets the original eight starts and the same bounds and evaluation cap. These additional edits are a new grammar. No disease or age-specific switch is available.
4. **Decision.** A candidate must keep fitting deviance within 5% of the parent, lower selection deviance on ages 65–74 by at least 5%, and avoid increasing the absolute percentage error in either selection group. Among candidates within 5% of the best qualifying deviance prefer fewer edits, then lower selection deviance, then label. Keep the parent if none qualifies. These thresholds are heuristics. Also report the best qualifying alternative per search arm. Refit nominated forms on ages 25–74. A failed replay falls back to the parent. Lock predictions before scoring ages 75–84. Report both percentage error and deviance. Do not reselect using those ages.
5. **Diagnostics only.** Repeat the selected structure and its parent at earlier age cutoffs. Separate the effect of its component edits. All these comparisons reuse data involved in choosing the structure. They do not estimate out-of-sample generalization.

The reference family, original split, pooled population and known limitations are described in the earlier study. This pilot tests extrapolation of rates across age groups. It cannot identify the biological mechanism from one population profile.

## Observed result

[Illustrated comparison](../output/incidence-revision-20261214/REPORT.html) · [All 24 earlier proposals](../output/incidence-revision-20261214/catalog/REPORT.html) · [Review archive](../output/incidence-revision-20261214/incidence-revision-review.zip)

The protocol above was recorded in `0a918ab`. The runtime reused the saved GPT-OSS-20B P108 answer, re-derived its graph, and detected four adjacent pairs of errors with the same sign. It generated the edits without receiving a new biological interpretation. Human choices included the starting hypothesis, the allowed grammar, the fitting and selection budgets and the protection thresholds. No additional language model supplied an edit.

The original positive factors are A = y and B = 1 − z. Orion’s `readout_discovery.menu` supplied five possible term sets after requiring both factors. The lag in the T2 grammar is only a placeholder for the first factor here. Each factor can separately be replaced by a first-order filtered copy with the same starting value. In the fixed search, 51 choices of filter times five term sets gave 255 trials. Of those, 228 preserved both paths, 23 lost an active dependency and four conditional optima were unresolved. The training nomination added a constant and a 65-year filter on A. Its error increased on both selection groups. No fixed-path proposal advanced.

The joint refit crossed seven choices of shape with four choices of addition. Of the 27 revisions, 13 passed the protection rule. Four did not resolve numerically and four did not retain a positive product in a converged fit. The remaining six missed the fitting or selection criteria. The selected revision preserved all three state equations and added B directly. Allowing a square of z in its own equation gave a slightly lower selection deviance, 1012.41 versus 1012.54, within the simplicity allowance. Adding a constant instead of B gave a slightly lower selection percentage error, 2.24% versus 2.31%, but worse selection deviance, 1091.45. Count deviance was the prespecified ranking metric.

| Ages fitted | Next two groups | Parent mean absolute percentage error | Revision | Role |
| --- | --- | ---: | ---: | --- |
| 25–54 | 55–64 | 2.64% | 8.89% | Post-selection sensitivity |
| 25–59 | 60–69 | 7.23% | 5.73% | Post-selection sensitivity |
| 25–64 | 65–74 | 26.67% | 2.31% | Selection |
| 25–74 | 75–84 | 10.25% | 0.43% | Withheld ages |

The final forecasts are 2043.57 and 2075.73 cases per 100,000 person-years. The observations are 2048.62 and 2088.42. The earlier supplied family had 3.52% error in a separate retrospective analysis. The overlapping age intervals are not independent replications. With only two previously examined groups, a result on another registry remains the important test.

A post-selection control fitted exactly the selected two terms on the original state trajectories. Selection error fell modestly from 26.67% to 25.74%. This control excluded the free constant present in the fixed search. On the revised state trajectories, fitting the product alone gave 14.81% versus 2.31% with both terms. Joint refitting therefore contributed much of the improvement. This diagnostic had no role in selection. An independent clean run reproduced the development decision, locked forecasts and numerical scores byte for byte.

## Model and exact equivalence

Time t is age in centuries. Parent and child both start at (0, 0, 1). In the revised fit through 74 the equations are

```text
dx/dt = a + b x         a = 0.334691     b = 11.117880
dy/dt = c x (1 - y)     c = 0.291089
dz/dt = -d z            d = 7.112565
I = (C + S y) (1 - z)   C = 38.12836     S = 2045.28962
```

The extra contribution is C(1 − z). Define q = C/(C + S) and Y = q + (1 − q)y. Then Y(0) = q ≈ 0.01830087, Y′ = cx(1 − Y) and I = (C + S)Y(1 − z). Incidence is identical at every age. A different starting value of a rescaled latent precursor state is an exact alternative to the apparent extra pathway. This is an algebraic consequence found after selection. It is not an estimated proportion of people with a lesion. An independently defined precursor state with a measurable zero would make the distinction meaningful. The data constrain only the product ac. The decay rate d also moved from its lower bound 0.001 through age 64 to 7.113 through 74.

A separate DOP853 solver replayed the parent, revision and equivalent initial-value model within 0.000001 case per 100,000 person-years. A second calculation fitted the closed-form solution by Gaussian quadrature with 16 starts in reduced coordinates (ac, b, d, q). Its best development deviance agreed within 0.00001. Neither verification establishes a global optimum.

## Conditional gain fit

For basis j let Dᵢⱼ be person-years in group i times the within-group mean of term j divided by 100,000. Let P normalize each column of D to sum to one, N be total cases, and f the observed case proportions. Fit w on the probability simplex by minimizing −Σᵢ fᵢ log((Pw)ᵢ). The implied gains are Nwⱼ/Σᵢ Dᵢⱼ. This is convex at fixed latent trajectories. A first-order upper bound on the gap per case is maxⱼ [Pᵀ(f/(Pw))]ⱼ − 1. The numerical check requires at most 1e−7. Only active factors contributing more than 1e−8 of predicted cases count for path preservation in the fixed search. The certificate does not cover the nonlinear dynamics, time constants or choice of equations.

## Reproduction

Use the existing verified reply batch and case table from the public-prompt run. No GPU or new proposal is needed. The first command builds the decision and saves forecasts. The second verifies those records and scores the two older groups. An altered development packet, implementation or dependency version requires a fresh output directory.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
src=output/incidence-public-20261214
dest=output/incidence-revision-20261214/run1
.venv/bin/python -m scripts.revise_grouped_rate "$src" "$dest"
.venv/bin/python -m scripts.revise_grouped_rate "$src" "$dest" --evaluate
.venv/bin/python -m pytest -q tests/test_grouped_rate_revision.py tests/test_readout_discovery.py tests/test_public_age_ode.py tests/test_grouped_incidence.py
```
