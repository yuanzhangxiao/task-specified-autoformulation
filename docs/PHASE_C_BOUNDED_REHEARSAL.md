# Choosing one equation or retaining competing hypotheses

This rehearsal takes two public development tasks through one budgeted round of equation revision, training-only selection, and autonomous validation. It returns a representative for forecasting and a short list of distinct fitted hypotheses. If every candidate fails a hard check, the selection rule can return an empty list. Feature failures remain visible even when a forecast can be computed.

## Frozen decisions

| Step | Shared operation | Inputs specific to this rehearsal |
| --- | --- | --- |
| Register the task | Seal the public task, training data identity, split, fit budget, edit operators, thresholds, and stopping rule. | T2 uses a five-state reduced parent and revises the insulin equation. CSTR starts with the feed, jacket, and reaction terms in its public specification and revises reaction heat. Researchers supplied the two parent structures, target equations, and eligible functional forms. |
| Allocate fits | Use fitting-event discrepancies and preliminary scores to give up to two alternatives a full fit. Include the control. | T2 profiles four edits to the meal and glucose drives on eight discovery schedules. CSTR screens eleven alternatives to a concentration-linear heat law on twelve fitting events. |
| Compare candidates | Evaluate paired, whole training events excluded from each coefficient fit. Refit each advanced family on all sixteen training events of its benchmark. | For T2, four folds each omit four schedules. The eight omitted forecasts on schedules outside discovery determine selection. The other eight provide diagnostics. CSTR uses four selection events excluded from its twelve-event screening and fitting set. |
| Decide what to report | A candidate dominates a competitor if it preserves every previously passed feature, worsens no event NMSE by more than 0.01, and gains a feature or improves NMSE by more than 0.01 on at least two events. If features tie, its mean loss must also improve. | Rank survivors by feature passes, then lower mean event NMSE, lower complexity, and identifier. Retain up to three distinct fitted hypotheses. Report the reason for each pair, including conflicting event preferences, similar scores, and insufficient replication. |
| Forecast and stop | Seal both portfolios and both sets of fitted coefficients. Forecast every retained model and each valid control from permitted initial observations and supplied forcings. Seal all forecasts across both benchmarks before scoring their outcomes. Stop after this pass. | T2 receives measured initial glucose and insulin plus public forcings and auxiliaries. CSTR receives initial reactor temperature and supplied feed temperature, jacket temperature, and concentration. Each event forecast uses one fixed model throughout. |

The 0.01 NMSE margin and two-event rule are predeclared engineering choices. They provide a reproducible reporting decision. They do not quantify the probability that a scientific hypothesis is true. Directionally different effects can remain plausible on four events even when the best mean score belongs to just one equation.

The fit ceilings differ in implementation across tasks. T2 allows up to 1,200 residual evaluations per full fit, including the linear continuation. Each interaction starts with zero strength. CSTR uses the same two starts and two stages of up to eight optimizer evaluations per stage for every heat law. Numerical scores use fitting-event normalization and weight validation events equally within each benchmark. These costs and scores support comparisons between hypotheses on the same task.

## Results

| Task and fitted hypothesis | Selection events | Mean selection NMSE | Validation events | Mean validation NMSE |
| --- | ---: | ---: | ---: | ---: |
| T2, additive meal and delayed glucose stimulation | 8 | 0.04974 | 4 | 0.03541 |
| CSTR, heat proportional to concentration | 4 | 0.25631 | 4 | 0.40426 |
| CSTR, heat proportional to concentration with temperature dependence | 4 | 0.29726 | 4 | 0.58816 |
| CSTR, heat proportional to concentration to the power 1.5 with temperature dependence | 4 | 0.31813 | 4 | 0.66557 |

**T2 produced one distinct fitted model.** The two alternatives let glucose modulate meal stimulation, or meal modulate glucose stimulation. Both ended at zero modulation with exactly the additive control's eighteen coefficients. One extension reached its 1,200-evaluation limit. These fits supply no experimental distinction between the two interaction hypotheses at nonzero strength. Insulin had the largest mean omitted-training target NMSE (0.121, followed by disposal at 0.088 and glucose at 0.040). The researcher had assigned insulin before that comparison.

Across the sixteen omitted training forecasts, late insulin recovery failed on all eleven meal schedules. Recovery requires the terminal insulin level and its change during the final hour both to be within 5 pmol/L of the measurements. Recovery was the only missed joint-criterion component on four schedules. Dominant glucose–insulin timing passed on seven meals. Fasting passed on all five schedules without meals. On validation, relative peak timing passed on two of three meals and recovery on zero of three. The joint timing, height, and recovery result was zero of three. On the split meal the measurements peaked at minutes 123 and 172, and the model predicted one peak at minute 172. A small overall NMSE can coexist with these errors.

**CSTR retained three distinct equations.** Each uses the temperature balance
`dT/dt = a(Tf − T) + b(Tj − T) + q(C,T)`. The three heat laws are `cC`, `cC exp(β s(T))`, and `cC^1.5 exp(β s(T))`, where `s(T)` is inverse-temperature displacement normalized on the fitting range. The concentration-only law was the training representative. It beat both alternatives by more than the margin on train_003, train_007 and train_011. Both temperature-dependent alternatives beat it on train_015. This is an observed tradeoff between schedules. All three kept positive temperature and three active terms on four validation events. These checks establish physical and structural admissibility. Temperature forecast errors remain in the table. The public task supplies no absolute temperature accuracy threshold.

## Readiness

The mechanical trial completed for both tasks. It used a common budget allocator, whole-event selection, a fixed stopping decision, causal forecast interfaces, and resumable artifacts with verified digests. Equations and fitted coefficients are available for each reported hypothesis. Both benchmarks' official validation schedules have appeared in earlier development. This run provides rehearsal evidence, and the blind test stayed closed.

For a claim about recovering meal response, the next training-only decision has a specific target. Detect recurring failed recovery on omitted training schedules, use that evidence to select the receiving equation and a recovery-related edit, and protect the existing fasting and peak scores during fitting. Keep a fit-only nonzero-start control to distinguish a change in equation family from optimization at the zero-interaction start. Apply the same discrepancy-to-edit rule to another public task without hand-assigning the equation. A new blind evaluation would measure the frozen procedure once these choices and the criteria for the intended claim are fixed.

[Curves and paired event scores](../output/bounded-rehearsal-v1/REPORT.html) · [Previous exploratory-fit study](PHASE_C_EXPLORATORY_FITS.md)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_bounded_rehearsal run
.venv/bin/python -m scripts.report_bounded_rehearsal
```
