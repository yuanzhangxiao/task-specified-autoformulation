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

## Results on the original 12 equations

This panel motivated the follow-up and favors the fixed projection. It
is useful for checking whether 20B can act on clear evidence. There was
one new paired draw per equation. The three-draw results in the first
comparison answer a different question about a detailed grid.

| Method | Mean NMSE | Equations using a new term | Term sets searched |
|---|---:|---:|---:|
| Wide library | 0.0246486 | — | 235,800 |
| Wide + 20B, instructions only | 0.0195878 | 7/12 | 527,372 |
| Wide + 20B, instructions and clues | 0.0211579 | 8/12 | 619,121 |
| Wide + fixed projection | 0.0017173 | 9/12 | 660,228 |

With the clues, 20B had nine lower errors, one numerical tie and two
higher errors. Yet its mean error rose 8.0%. On \(e^{-(X+Y)^2}\), the
diagnostic gave the direction \(X+0.8391Y\). Of the three suggestions
with clues, one was \(\sin(X+Y)\). This expression changes sign when
both inputs are reversed. The observed effect suggested the same value
after reversal. The solver kept only existing terms, scoring 0.08753
versus 0.02765 without clues. Removing this case reverses the mean
difference. The 20B sets for the correct equation had no consistent
advantage over suggestions reassigned from the other eleven equations.

The projection rule recovered all six hidden functions of a sum or
difference up to a multiplicative gain on independent probes. Those
six functions were constructed precisely from the alternatives in that
rule. Neither 20B prompt supplied a matching single term at the two
allowed scales. Eight guided sets and six unguided sets captured all
correctly indicated sign symmetries on their corresponding equations.

## Additional decision check

After observing these contrasts, compare choosing between the two fits
already available from one guided 20B call and a deterministic projection.
Use the lower **training** NMSE, retaining 20B on numerical ties within
\(10^{-10}\). Make the choices from the saved training records before
joining them with schedule scores. Use identical logic on the two
simulation panels. Do not combine formulas or tune the selection rule.
This exploratory check spends more CPU search and uses no extra inference.
It cannot by itself validate a production policy.

| Equations | Guided 20B alone | Fixed alone | Pick by training NMSE | Better / tied / worse vs unchosen fit |
|---|---:|---:|---:|---:|
| 12 new compositions | 0.0069924 | 0.0079979 | **0.0067701** | 5 / 6 / 1 |
| 12 original equations | 0.0211579 | 0.0017173 | **0.0012289** | 11 / 0 / 1 |

The two fits disagreed by more than the numerical margin on 18 of
24 equation-level scores on new schedules, and the training rule picked the
better one on 16. On the new compositions, it chose 20B on five strict
wins and six ties on training error. On the original equations it chose
the projection eight times and 20B four times. Both mistakes selected
a 20B fit that looked better on training. In this study a tie means
numerically equal NMSE. Only the original five ties in the earlier
benchmark study were separately checked for identical parameters.

The two wrong choices cost 0.0000176 and 0.0000380 NMSE. Under an
illustrative absolute tolerance of 0.0001, the selected fit beat the
alternative 15 times, tied nine times and lost zero times. That tolerance
also masks large relative changes near zero. With a 5% margin relative
to the unchosen fit, the counts were 15, seven and two.

The comparison shows why retaining both sources is attractive. It uses
a larger overall search budget than either single source and was devised
after looking at these panels. A new set of unseen equations should be
used to compare policies prospectively under equal search budgets.

## Replay on the 17 pilot cases

The 11 scalar variants represent six distinct training data arrays.
All benchmark errors in the tables below are training errors. Neither
benchmark validation nor test trajectories entered the study.

| Prompt or rule | Mean training NMSE over 11 variants |
|---|---:|
| Wide library | 0.0157271 |
| Wide + 20B instructions | 0.0157210 |
| Wide + 20B instructions and clues | 0.0162000 |
| Wide + fixed projection | 0.0156467 |

The original handling of a missing answer kept the parent. Four of
34 replies reached the 3,584-token limit without usable output. The
unguided prompt lost a scalar reply and one coupled reply. The guided
prompt lost two scalar replies. The largest difference was on the
perturbed unnamed T1-hard case. Without a guided reply the parent had
error 0.008572. The wide library alone achieved 0.003917.

| Comparison of the two 20B prompts | Cases | No clues | With clues | Lower / tied / higher with clues |
|---|---:|---:|---:|---:|
| Original rule | 11 | 0.0157210 | 0.0162000 | 0 / 8 / 3 |
| Both usable | 8 | 0.0118367 | 0.0119134 | 0 / 6 / 2 |
| Use wide model if no usable suggestion | 11 | 0.0157210 | 0.0157768 | 0 / 9 / 2 |

The last two rows are sensitivity checks added after seeing the missing
replies. The fallback reduces the mean difference by 88.4%. Of the two
remaining increases one was 0.000067 and one was 0.000546. The latter
was a greedy choice of a sine of a product on the unnamed perturbed
T1-easy variant. Adding options to a greedy search can change its
first choice and block a better combination.

The two coupled cases used the original protection checks. On T2-easy
all three combined arms reproduced the wide model's selected edits and
the intervention comparison, with training NMSE 0.0115034 and a response
of 15.84 pmol/L versus 15.99 observed. The other coupled case remained
unresolved because the starting model already lacked the required
comparison.

On the four separate controls with independent schedules, the guided
prompt recovered the withheld attenuation form `X/(1+Y**2)`. Its
new-schedule NMSE was 7.22e-13 versus 4.14e-5 for the other two arms.
The earlier catalog prompt also found it. For the oscillatory control
the corresponding errors were 0.014276 with clues, 0.024115 with
instructions alone and 0.013585 with the fixed projection. All three
fitted the linear and product controls to below 2e-11.

## Implication for construction

Keep the deterministic fit available. Let 20B propose changes to
mathematical form within the safe grammar. Send a short catalog, training
errors and one or two estimated dependencies as hypotheses. For a clear
low-dimensional dependence, also construct simple compositions directly.
Compare the resulting models on training evidence. An invalid reply
should not remove an existing model. Each of these steps uses roles,
training data and fitted responses, with no rules indexed by the name
of a benchmark or a signal. This is a recommendation for another controlled
evaluation. The current policy is unchanged.

The panels show why direction, sign symmetry and mathematical form should
be distinguished. A useful direction can suggest several valid
nonlinearities. Two restrictions can both be wrong. A correct hint does
not guarantee a matching suggestion. The results are conditional on the
grammar, three extra forms per prompt and the downstream fitter. The
simulations fix the background equation and decay and use noiseless
measurements. These results do not establish transfer to arbitrary ODEs.

## Receipts

The three follow-up jobs all completed on ACES. The 82 new requests used
286,942 reported tokens, for 205 new requests and 717,361 tokens including
the first study. Seventeen earlier requests were reused from the cache
and excluded from these totals. The follow-up yielded 78 usable replies
and 232 usable formula slots out of 246 requested. Signal and benchmark
names are absent from the mathematical decision rules.

| Group | Job | Assessment digest prefix | Reassignment digest prefix |
|---|---|---|---|
| Random | 2592908 | `2d430d146dc27862` | `5f6870724db04322` |
| Original 12 | 2592909 | `98e32a277ef90eb1` | `89384310db724a3c` |
| Pilot replay | 2592910 | `2e47d4e0b60efaa9` | — |

## Reproduction

The underlying training snapshots and the main study are described in
[the first comparison](PHASE_C_INTERACTION_EVIDENCE.md). Using its shell
variables and the cached replies, the following commands verify the
compact prompts, original training fits, simulations, and reassignments.
On an empty directory, first run the prompt stage, then use the ACES
launcher described there on each corresponding `$U/compact/$g`. Verify
and fetch the responses before fitting. No additional generation is
required to reproduce an existing run.

~~~bash
for g in random crossed replay; do
    python -m "$P.compact" --root "$U/compact" "$g" \
        --family "$FAMILY" --screen "$S" --public "$PUBLIC"
    python -m "$P.compact_eval" --root "$U/compact" "$g" \
        --family "$FAMILY" --screen "$S" --public "$PUBLIC" --workers 3
done
for g in random crossed; do
    python -m "$P.compact_exchange" --root "$U/compact" "$g" --workers 3
done
python -m "$P.report" --root "$U" --include-transfer --scales --compact
~~~

The HTML includes the exact prompts for each compact pair by showing
the version with clues. Removing only `dependency_clues` recovers the
other prompt. Each section includes the proposed shapes, the fitted
additions, and the simulator law after evaluation. The complete exchange
matrices are in `compact-assignments.csv`. The training choices and both forecast
errors appear in `compact-selection.csv`.
