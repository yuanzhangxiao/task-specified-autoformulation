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

### Checking whether an improvement required a case-specific suggestion

After the random panel completed, one law accounted for the net gain.
Before inspecting the crossed panel, add a retrospective diagnostic on
both groups to distinguish a useful set of formulas from a useful match
between formulas and tasks. Refit every proposal set on every receiving
equation, including the original assignments. Keep the three alternatives
separate. Include the fixed projection as a comparator. Reuse each
recipient's own training trajectories, scale and solver. Verify the
diagonal against the original comparison. Compare the diagonal mean with
the average of the other 11 assignments, never choosing a donor. Check
which other sets reproduce the largest improvement to numerical precision.
This uses additional CPU fits, with no new generation or training decisions
based on forecast error. A difference between assignments can reflect any
part of the original prompt or the seed.

### Did the proposal reflect the sign pattern?

The random panel included two interactions with the same symmetries and
opposite outcomes. As a retrospective diagnostic, check every simulated
equation in both compact panels. Test the centered hidden rate at 192
independent bounded argument pairs, reversing the first, second and both
signs. Record even or odd behavior when the relative Euclidean error is
at most `1e-10`. Count a sign as communicated correctly if the local
training score favors that behavior strictly over the opposite and over
zero. For each law having at least one correctly indicated symmetry, ask
whether **one** genuinely interacting suggestion, at a single legal
assignment and scale, has every correctly indicated symmetry. Compare
the instructions alone, instructions with clues and the fixed comparator.
This checks an observable implication of a proposal. It does not identify
an exact equation, establish what the LLM inferred, or enter model selection.

## Results on 12 new equations

**One large improvement dominates the mean.** All 24 requests returned
three usable shapes. For the same 24 independent schedules per equation,
the paired comparison gave five lower NMSEs with clues, four numerical
ties and three higher NMSEs. The counts are the same with a 5% margin.
None of the proposals contained a single term numerically matching the
hidden term. Three wide terms can still represent some interactions
exactly. For example, \((X^2-Y^2)^2\) expands into \(X^4-2X^2Y^2+Y^4\).

| Method | Mean NMSE | Equations using a new term | Term sets searched |
|---|---:|---:|---:|
| Wide library | 0.0116094 | — | 235,800 |
| Wide + 20B, instructions only | 0.0112541 | 5/12 | 584,208 |
| Wide + 20B, instructions and clues | 0.0069924 | 6/12 | 603,982 |
| Wide + fixed projection | 0.0079979 | 4/12 | 497,470 |

With clues, the mean was 37.9% lower. Without the largest decrease, the
mean was 0.0029865 with clues versus 0.0028826 without. The paired median
change was zero. Each equation received one paired draw. Reusing the same
schedules across equations controls one source of variation. It does not
create independent evidence about arbitrary new problems. All methods
share the term cap, solver and training schedules. The number of distinct
term sets searched varies.

### What the clues did

* For \(H=\tanh(\sin X-\sin Y)\), a curve of \(0.8391X-Y\) explained
  94.6% of the residual in the local check. With the clues, 20B suggested
  \(\tanh(X-Y)\). The runtime selected it and two other terms. New-schedule
  NMSE was 0.001797 versus 0.005743 without clues. The fixed projection
  produced the same selected model.
* For \(H=\sigma(e^{-X^2}+e^{-Y^2})\), the scores favored preserving the
  effect when either input changes sign. The corresponding fractions were
  0.992 and 0.988. The solver kept 20B's \(\tanh(X^2+Y^2)\) and two
  Gaussians. NMSE fell from 0.000182 to 0.000017. None of the 22 sets
  from the other equations, with or without clues, did as well here.
* Changing the outer sigmoid to sine preserves those symmetries. With
  the clues, all three suggestions missed at least one of them. The
  solver retained the same terms as the wide search alone. Error was
  0.013565 versus 0.009892 without clues.
* The largest gain came from \(H=\sin(\tanh X-Y^2)\). The proposer
  returned \(\sin(XY)\), which the solver used with the same input
  assigned to both arguments. This supplied \(\sin(Y^2)\). The NMSE fell
  from 0.103340 to 0.051058. Three of the other 11 guided sets and one of
  the other 11 unguided sets produced the same NMSE. Another guided set
  did better. This example shows why a gain from adding a proposal is
  insufficient to show that the diagnostic communicated the missing law.

The mean error of the guided sets on their own tasks was 0.006992,
compared with 0.009020 averaged over all other assignments. For the sets
without clues those means were 0.011254 and 0.009444. In three of the
five improvements the guided set beat every one of the 22 sets from other
equations. These are retrospective comparisons. None of the alternative
assignments changed which model was selected for the original task.

The scores correctly favored all 17 actual sign symmetries over the opposite
choice. They also favored a sign for all 19 reversals where neither
restriction held. Among the 11 equations with at least one symmetry, a
single interacting suggestion could express every correctly indicated
symmetry on seven with clues, six with instructions only and two with
the fixed projection. A higher score between two restricted fits alone is
unsafe as a reason to impose a hard constraint.
