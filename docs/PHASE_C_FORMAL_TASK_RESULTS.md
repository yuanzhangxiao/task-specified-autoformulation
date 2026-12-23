# Training rehearsal with the formal task definitions

**22 December 2026 in Honolulu.** The primary result uses declaration
order throughout. The experiment measures reproduction of training
trajectories. Validation and test data stayed closed.

**One frozen set of formal readings and one search rule produced a
model for every variant.** All 408 training events replayed without
fallback. Mean NMSE fell 10.7% after revision. The main limitations
were repeated extrema and large responses to a rarely varied input.
The named T2 easy model missed the insulin response that the preceding
rehearsal reproduced.

## What was fixed before fitting

[The interpretation decisions](PHASE_C_FORMAL_TASKS.md) and
[the input catalog](../configs/phase_c_formal_tasks_v1.json) were recorded
in `3e9f9583`. Eighteen documents gave 16 formal readings across 28
presentations. Each reading records roles, units, signs, input policy,
initialization and scientific requirements. We supplied these readings
as part of the experiment. They have not been independently certified
by domain scientists. There were no live language-model calls or cached
model proposals in this condition. The
[mathematical library](../scripts/shape_arguments/policies.py)
includes operations explored during previous development.

The compiler used the document digest to locate the supplied reading.
It checked the channel lists against the public inventory and training rows.
It passed typed requirements and the training rows to the numerical search.
The search received no earlier model, simulator, choice of benchmark, example
coefficient, hand-selected intervention or preferred model for a particular
variant. A required input with no specified recipient can reach any target.

All 28 used the [same automatic procedure](../scripts/protected_rehearsal/connected.py).
It constructed and selected a model on all available training events, then
applied the [combined revision rule](PHASE_C_JOINT_RESPONSE_PLAN.md).
Revision permits up to eight refits, six expansions, two targeted refits
and four changes to the graph. Each attempt allows up to 36 optimizer
evaluations. There is no [optional extra feature pass](PHASE_C_FEATURE_REVISION_RESULTS.md).
The checks protect measured features already captured. They cannot
guarantee an improvement on every event or recovery of a mechanism.

The task language is bounded. Eighteen variants used the general system
constructor. Two each used the mathematical interfaces for a balance with
bound roles, a balance with roles to assign, persistent feedback, connected
storage and isolated storage. These interfaces make different assumptions.
Examples include an additive baseline for regulated loss and conservation
of transferred volume. The task register separates search assumptions from
what the public document requires. A different scientific task can reuse
these predicates. New kinds of requirements or mathematical families may
require changes to the software.

## Why the numerical order was fixed

A preliminary run used public channel names throughout. In a separate
experiment we replaced the channel names with neutral symbols, changed
the document identifiers and hid folder names. We preserved roles,
declaration order, numerical histories and the alphabetical order of the
public symbols relative to one another.

The initial predictions differed in three variants. The largest change in
plasma insulin was 18.23 pmol/L. One search step sorted measured channels
together with generated memory states. For example, `Gp` sorts before
`autoM0` while its alias sorts after it. The same seeded perturbations
could reach different coefficients. A seed alone did not ensure stability.

Across the *final* forecasts, the uncorrected direct run and its renaming
control reproduced 24 of 28 variants and 473 of 600 output trajectories
exactly. Two differing variants had maximum differences below 3 × 10⁻¹⁴ training
standard deviations. Two had differences above 0.15 standard deviations.
Mean training NMSE was 0.00889724 and 0.00890579, respectively. All 28
means were within the comparison margin, yet two rare-response decisions
changed. This is why the replication check compares entire curves.

After inspecting the initial fits, we wrote the [position rule](PHASE_C_FORMAL_COORDINATES.md) in
`6d3d6868` before the replacement run. It assigns anonymous internal names
by declaration order and keeps the inverse map outside numerical search.
All 28 variants were rebuilt. We committed to report that entire run,
irrespective of performance. We did not choose between spelling-dependent
fits by score.

The replacement passed two substitutions per presentation before any
fitting. For the independent control we then changed all channel names,
document identifiers and folder names, reversed alphabetical and
dictionary order and repeated the entire fit from scratch. Initial fitted
model sets, final numerical decisions, mean scores and prediction records
matched exactly on all 28 variants. Every event matched at every time
on every output, 408/408. Provenance differs between the archives.
The test preserves the channel declaration order, scientific roles,
software versions and numerical environment.

## Which experiments are repeated

* The 28 presentations comprise 408 events and 600 target histories.
  Grouping repeated measurements by channel role gives 16 numerical
  panels, with 216 events when counted once. Twelve panels appear twice.
* Combining the measurements with the formal instructions gives 26
  distinct numerical problems after replacing the channel names. We ran
  both copies of each duplicate separately.
* Comparing the original public presentations of the 12 repeated panels
  after aligning outputs, eight reproduced every curve exactly. CSTR easy
  differed within the practical margin. Both T2 easy panels and CSTR hard
  differed materially. Anonymous T2 requires a delayed path and leaves
  the regulator's domain unspecified. Named T2 requires a path and states
  that the regulator is a concentration, which we took to be nonnegative.
  Named CSTR gives the input roles while the anonymous reading leaves
  their assignment open. These are changes in scientific information.
  The separate renaming control holds that information fixed.

## What revision changed

Each training event was simulated from its initial observations, fixed
quantities and permitted external and auxiliary histories. NMSE divides
each target’s mean squared error after the start by its training variance,
then averages over targets and events. Each presentation gets one vote.
The comparison margin is the larger of 0.0001 and 5% of the smaller error.
It describes effect size and carries no statistical guarantee.

| Measurement | Initial fitted model | Selected model |
|---|---:|---:|
| Mean NMSE over 28 presentations | 0.00998098 | 0.00891053 |
| Median NMSE | 0.00451377 | 0.00343956 |
| Mean NMSE giving equal weight to each of 16 numerical panels | 0.00874054 | 0.00780390 |
| Worst event NMSE | 0.211526 | 0.195629 |
| Complete trajectory features matched | 1,670/2,103 | 1,679/2,103 |
| Individual feature checks passed | 2,902/3,787 | 2,932/3,787 |
| Paired responses matched | 2,143/2,308 | 2,165/2,308 |
| Single-event input, designated target matched | 4/8 | 5/8 |
| Single-event input, every target matched | 4/8 | 4/8 |

**Mean NMSE fell by 10.7%.** Error fell materially on 12 variants and
stayed inside the margin on 16. Without the margin, 22 improved, five
stayed equal and one rose by 0.00000705. Six of 16 numerical panels
improved materially when each panel was counted once. Of the 408 events,
137 improved materially, 267 were within the margin and four worsened.
Aggregate gains can conceal individual losses.

| Task | Variants | Initial NMSE | Final NMSE | Features matched | Responses matched |
|---|---:|---:|---:|---:|---:|
| T1 easy | 4 | 0.00383188 | 0.00319949 | 176/188 | 348/352 |
| T1 hard | 4 | 0.00475460 | 0.00267431 | 178/188 | 350/352 |
| T2 easy | 4 | 0.01064578 | 0.01049254 | 433/586 | 609/672 |
| T2 hard | 4 | 0.00541662 | 0.00484314 | 336/420 | 440/448 |
| CSTR easy | 2 | 0.00000056 | 0.00000056 | 128/130 | 60/60 |
| CSTR hard | 2 | 0.00045603 | 0.00045006 | 113/130 | 60/60 |
| Alien device easy | 2 | 0.07203383 | 0.06404039 | 96/188 | 126/182 |
| Alien device hard | 2 | 0.01783070 | 0.01772257 | 136/188 | 172/182 |
| Coupled basins | 2 | 0.00005292 | 0.00005292 | 36/37 | — |
| Disconnected basins | 2 | 0.00006199 | 0.00006199 | 47/48 | — |

A dash means there was no matching pair. Both presentations of the easy
alien device used the same data and predictions. They account for 53.3%
of the total reduction in the equally weighted variant mean and still
have the highest error.

Mean NMSE reached 0.00989741 after refitting coefficients, 0.00890080
after equation expansion, 0.00892800 after simplification, and 0.00891053
after intervention repairs. Simplification deliberately trades a small
amount of accuracy for a more compact model. Fourteen models gained no
terms, seven gained one, five gained two and two gained three. The total of
23 includes 21 equation terms and two filtered paths. Each filtered path
added one state and two connections. Complete models had one to eleven
dynamic states. Term counts alone cannot measure interpretability.

The revision stage used 475 fitting attempts and 7,979 solver evaluations,
in addition to initial construction and checks. There were 220 coefficient
refits, 168 expansions, 31 targeted refits and 56 graph edits.

## Which discrepancies remain

Revision newly captured nine complete features without losing any. The
selected models matched 519/528 final levels, 410/496 peak heights, 420/496
peak times, 145/210 trough depths and 131/210 trough times. Repeated peaks
and troughs were harder. Only 42/129 double peaks and 12/34 double troughs
passed the joint timing and magnitude checks. A less demanding reversal
check passed for 76/129 double peaks. Those counts answer different questions.

All 24 nonnegative and two strictly positive target declarations held
at all recorded times. Fourteen target declarations left the domain open.
This count is per output and variant. It provides no guarantee for times
between samples or for new schedules.

For two events with a common start, clock, fixed quantities and other
commands, compare the change in each output over the response interval.
A match requires a signal above the floor, error at the largest measured
change within 20% of that change and response RMSE within 50% of the
measured response RMS. These are [the same
tolerances](../src/autoformalism/research/input_contrast_revision.py)
throughout. Of 2,308 comparisons, 1,618 also changed auxiliary signals.
All 22 gains came from that group. No prior match was lost. With unchanged
auxiliary signals, the score stayed at 672/690.

The final repair stage prioritizes a failed designated response to a
single-event input, then the largest RMSE in training standard deviations.
Twelve variants had no eligible failure. For the other 16, the algorithm
audited three checkpoints for each of 87 fits. Each checkpoint is a saved
step of the optimizer within a fit.

| Outcome among the 16 variants | Count |
|---|---:|
| At least one edit met all checks and was selected | 3 |
| A fit reached the RMSE tolerance but every edit missed the largest change | 10 |
| Every edit missed both response tolerances | 3 |

Only 12 of 261 checkpoints met both response checks on the main grid.
Two of those lost a previously captured peak time. The other ten passed
all checks and came from three variants. Relaxing protection of previous
features would have rescued none of the 13 unsuccessful variants from
these saved alternatives. A different optimization path could still help.

* Two successful edits added filtered input paths on the same numerical
  panel under two descriptions of perturbed T1 easy. At time 131 the
  observed difference was 42.46. The initial model gave 33.52 and the
  selected model 34.60.
* A coefficient refit on anonymous perturbed T2 easy changed the response
  at minute 44 from 10.73 to 12.77 for an observed 15.19. Mean NMSE rose
  by 0.00000705. This one case explains the extra designated target pass.
* On named canonical T2 easy, the procedure itself selected `train_015`
  versus `train_003` and minute 44. Observed insulin rose by 15.992
  pmol/L between runs. Initial and final changes were −0.069 and −0.093.
  The 18 checkpoints reached at most +9.088 against a minimum +12.794.
  Their smallest RMSE was 2.453 against a maximum 1.880. Keeping the
  auxiliary histories fixed and changing only the administered input
  yielded about +0.084 under either background. This particular graph
  includes a direct input term in the insulin equation but has little
  net response at that instant. Canonical T2 hard produced +16.002
  against the same observed +15.992.

The [earlier rehearsal](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md) achieved
+15.912 on the named easy case. Its overall error was 0.00891630. Across
the 28 variants, the new mean improved materially on one, worsened on one
and tied on 26. Fifteen sets of curves were identical. Both the formal
inputs and numerical ordering changed, so this comparison cannot attribute
the difference to either one. No earlier fit was substituted.

## How much the scientific checks establish

All 28 selected graphs passed the projected path and exclusion checks.
Fourteen presentations changed at least one graph obligation from the
earlier interpretation. All 28 earlier graphs would also pass the new
path checks. The audit uses possible dependencies and can overstate
which dependencies are numerically active. These are necessary conditions. For example, requiring use
of a command somewhere in the model leaves its target, sign and size open.

In two synthetic schedule swaps per command, 46/46 required commands
produced an effect on at least one target above the measured integration
grid discrepancy in at least one context. Both excluded commands left the
outputs unchanged in both contexts. One synthetic schedule required a
numerical fallback and was excluded from that comparison. The schedule
swaps do not come with measured outcomes. No fallback was needed for an
issued training event.

Under exact observation and interpolation assumptions, nine variants
contained 12 pairs of identical relevant histories with unequal recorded
outputs. The largest certified lower bound on the resulting absolute
error was only 2.36 × 10⁻¹⁰ training standard deviations. Reporting that
distinction prevents tiny discrepancies in supplied numbers from being
read as large physiological contradictions. None of the 28 formal tasks
specifies an observation-error distribution. The scientific conclusions
remain unresolved on all 28. We still report every forecast.

## How to audit the result

Use [the replay instructions](PHASE_C_FORMAL_REPLAY.md). The local
run directory is `output/formal-position-20261222`. Open
`review/REPORT.html` for all curves, equations, measured comparisons,
working assumptions and the exact input documents. The accompanying
`review/REVIEW.zip` includes the fitted models, a row for each intervention
checkpoint in `repair-checks.csv`, and the inputs to replay each forecast.

The numerical model archive has SHA-256
`9ea3d88f3dc13f9095def480e7b443b35f401c6785575a85fe89a8a2baebf451`.
Repeating the launch from its own checkpoints gave the identical archive.
The public-name adapter reproduced all 600 output histories in a separate
directory. There were 194,040 recorded target values including time zero.
We checked the export against the original training rows independently of
the plotting code. Running the documented input preparation twice produced
the same task register and numerical input files. All 56 source files,
comprising the prompt and training data for each presentation, matched the
public release byte for byte.

The separate [voltage example](PHASE_C_FORMAL_REPLAY.md#a-new-example)
uses a new public document and a supplied requirement for memory. No
choice in the software depends on its subject or names. Two independent
fits matched on all four events. The final fit passed nine of nine measured
features and six of six paired response checks. This is an interface test
under a supported requirement. It is outside the 28 presentations and
does not establish transfer to an unfamiliar mechanism.

The independent repetitions use the same observations, so neither
estimates performance on new events. Keep these models and all known
misses as the training record. Specify the evaluation rules before
opening held-out data.
