# A compact description of a missing rate dependence

## Exploratory follow-up, 21 December 2026

The [first comparison](PHASE_C_INTERACTION_EVIDENCE.md) finished before
this follow-up. Its 12 simulated equations were constructed from four
inner functions, two linear in the arguments. They motivated this study
and cannot independently establish a benefit. Freeze the following split
before asking for new suggestions.

* Use the same 17 cases as the pilot. Compare on all 11 eligible scalar
  training cases. Keep the four simulated controls and two coupled cases
  separate.
* Revisit the 12 simulated equations as a positive and negative control for
  how the advice works. Half of them depend on one linear combination.
* Independently draw 12 other hidden shapes from the expression grammar.
  Use seed 20261221, selecting the first 12 distinct safe two-argument
  interactions beyond the single terms in the wide library and the 12
  earlier shapes. Use no training or forecast losses to choose them.
  Draw each argument transform and the outer transform from identity,
  square, sine, tanh, sigmoid and a Gaussian, with addition, subtraction
  or multiplication inside. Keep the eight operation limit. Use 10 training
  schedules from seed 35023 and 24 independent schedules from seed 35024.
  Simulate the extra term at scale 3 and gain 0.7 with 32 substeps per
  interval, fit with eight. Only the evaluator has access to the expression.

All arms get the original task, parent equations, separate error summaries
and catalog. In both new prompts ask 20B to consider how the arguments
combine and whether changing their signs matters. Give only one arm the
results of a mathematical diagnostic. Keep the instructions, seed and
budget otherwise identical. Make one paired draw per task, including
unusable answers. Use the existing pilot seed and temperature for the 17
cases, and the first paired seed and temperature of the previous transfer
experiment for both simulated panels. This costs 82 new calls in three
batches. Use the previous solver budgets throughout.

### Diagnostic

Choose the pair with the largest omitted-event improvement over separate
curves in the previous polynomial approximation. No names, equations of
the simulator or domain rules enter the calculation. For this pair
estimate how much projected error could be explained by each of the
following restrictions.

1. The effect is additive or follows a general bivariate polynomial.
2. It is a polynomial of a single linear combination. Look over equally
   spaced angles on a half-circle. Report the fitted direction and an
   estimated normalized curve. No library of outer functions enters
   this calculation.
3. The effect is even or odd in either argument, or under joint reversal.

The comparison omits a training event at a time from the local regression.
This ranks hypothesized structures conditional on the parent fit. It does
not validate a model on independent data. The full nonlinear search still
has to choose variables and check the final forecasts. On insufficient
information decline to infer a pattern.

### Evaluation

The main question for the new random shapes is the change in mean fresh
NMSE between wide search with and without the diagnostic in the prompt.
Show paired changes and means after omitting each law, with the unextended
wide library as a reference. Keep the earlier and randomly drawn equations
separate. Include an automatic comparator applying the three fixed
functions to the nearest small-integer direction, when admissible. Its
vocabulary favors the earlier equations by construction. Score exact
recovery numerically as in the first comparison. Seal all fitting choices
on training data before evaluating any new schedule in the given panel.
These are development experiments. Each law gets one paired draw, so
seed sensitivity remains open. No change to the production pipeline,
registered predictions or benchmark prompts is part of this experiment.
