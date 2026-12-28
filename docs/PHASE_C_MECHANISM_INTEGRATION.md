# From a public task to an equation and a physical hypothesis

28 December 2026 · Development version · [Run the CLI or reproduce the study](PHASE_C_DISCOVERY_INTERFACE.md)

The main experiment command now has a `discover` mode. It constructs, fits, checks, revises and forecasts from a public training packet, a separately supplied interpretation and optional cached graph proposals. It does not require a fitted model. Older experiment modes and frozen evaluations are unchanged.

## Read the result at three levels

1. **What can we forecast?** Return the chosen dynamical equations and predict every supplied schedule. Report which fit actually served each forecast. Mark a numerical failure and its persistence fallback explicitly.
2. **What did the equations establish?** Give an outcome and supporting evidence for each binding property. Report executable support separately from support for the whole interpretation. If a different fit satisfies the executable part, keep it as an alternative with its own training error. A sentence that the formalization cannot fully express stays visible.
3. **What could the state mean?** Identify the coordinates that actually implement the role, test their consequences, and where possible compare them with an additional measurement. Even a perfect match to the measured output may leave several physical explanations. Neither a role name nor a small calibration error closes an open scientific claim.

## The algorithm

The constructor operates on typed channels, signed processes, the observations and local properties such as a shared loss, exclusive production, an opposing accumulator or a path through a common actor. The [language](../scripts/flow_verifier/language.py) binds the same actor across the legs of a claim. A reading cites the public text, labels each statement required, forbidden or optional, and records what is left in words. The implementation checks its format and references. An independent interpreter must supply its meaning. A wrong or overly narrow translation remains possible.

```text
Input   public training packet, cited reading, optional graph sketches
Output  forecast model or explicit failure, alternatives and separate findings

rank candidate dependencies using the training increments
construct coupled graphs and graphs assembled from the typed requirements
parse and check any sketches, then consider admissible graphs and their edits
fit bounded candidates on all training events, retaining failed-start receipts
verify the fitted equations and rank eligible fits within the accuracy band
for each binding finding in the chosen fit
    preserve supported findings
    distinguish missing evidence, numerical uncertainty and editable failures
    where supported, retry an unresolved numerical check at fixed coefficients
if an editable finding remains and the representation permits revision
    build alternative structures and local edits from graph roles and constraints
    screen, fit and recheck the alternatives within one more budget
    protect supported requirements and prevent new conflicts
    select again from the original pool and protected descendants
lock the decision and identify every participant witnessing each claim
forecast from future input schedules and supplied starts
optionally predict how competing interpretations would differ
optionally compare locked participants against independently linked measurements
```

**Search.** [Construction](../scripts/model_discovery/construct.py) gives up to ten positional and ten jointly constructed structures two starts each. In the hybrid arm up to four distinct Qwen sketches replace positions and may also seed joint edits. Of 36 archived replies, 24 were invited, ten rejected and two duplicates. Every answer is parsed again. A rewritten graph never inherits a scientific explanation by name. No extra language-model calls were made.

**Selection.** Let \(L_*\) be the minimum eligible training loss. Form the band
\[
B=\{m:L_m\le L_*+\max(10^{-4},0.05L_*)\}.
\]
If the reading covers every obligation and fully supported fits exist in the band, prefer the simplest such fit. Otherwise use the numerical reference, which orders the band by simplicity, loss and a deterministic tie-break. An out-of-band supported alternative can be shown separately. This tolerance is a design choice. It is neither a confidence interval nor the allowed error of a measurement.

**Revision.** The verifier decides when construction can help. An omitted route or bypass can motivate an edit. Missing measurements, an unproved absence, or an unformalized physical meaning alone cannot. On a triggered system the default reuses the [fixed ordering of the requirement-aware edit menu](PHASE_C_VERIFICATION_FEEDBACK_METHOD.md). There are two rounds of up to five structures with two starts each. The fixed order uses structure and training data. Only the optional `--order feedback` policy also prioritizes edits using intermediate grades. Both modes recheck fitted candidates. This study used the fixed order. It did not optimize the order on validation.

**Protection.** Preserve each established binding finding and allow no new conflict, including when an old candidate would replace the incumbent. Recompute the accuracy band over the old pool and protected edits. The [switch guard](../scripts/model_discovery/protect.py) always has a protected candidate in this band. If the minimum stays unchanged the incumbent is still in the band. If the minimum decreases, a protected new fit attained it. This is a guarantee about recorded findings and the numerical band. It does not ensure that every individual event improves. The report retains changed event directions separately.

## What the development panel shows

The comparison covers nine familiar driven systems in their clean, dense, named, hard versions. Each uses all 16 training events. Decisions were sealed before obtaining four validation schedules per system. The evaluator scored the 36 paired validation events after forecasts were locked. Each target's post-start squared error is normalized by its training variance. Means give equal weight to targets, events and systems in turn. No test split entered this study.

| Construction | Second budget | Charged starts across systems | Mean validation NMSE | Executable checks passed | Whole reading supported |
|---|---|---:|---:|---:|---:|
| Algorithm | None | 360 | 0.071808 | 5/9 | 1/9 |
| Algorithm | Refit winner | 440 | 0.069804 | 5/9 | 1/9 |
| Algorithm | Revise structure | 440 | **0.007246** | **9/9** | **2/9** |
| Hybrid | None | 360 | 0.075663 | 5/9 | 1/9 |
| Hybrid | Refit winner | 440 | 0.073660 | 5/9 | 1/9 |
| Hybrid | Revise structure | 440 | **0.008992** | **9/9** | **2/9** |

A start counts against the budget even if the search nominates exactly the same equations and initialization twice. The first 360 slots used 360 distinct optimizer requests in the algorithm arm and 352 in the hybrid arm, with 27,457 and 25,280 objective calls respectively. Repeated slots did not earn additional proposals.

All 216 forecasts used the selected fit without a fallback. They reuse the same 36 events. The primary hybrid comparison improved all 16 events on the four revised systems and left the other 20 identical. Two systems account for 97.9% of the absolute improvement over refitting. Every start has the same upper limit of 108 objective calls. The extra hybrid refits used 3,826 calls and the corresponding revisions used 5,718. Matched starts and ceilings do not equate actual work.

| System | What remained open at first | Change in the final model | Hybrid validation NMSE |
|---|---|---|---:|
| Iodide reaction | A single active intermediate must contribute to removal | One shared consumption process | 0.010566 → 6.50 × 10⁻¹⁷ |
| Josephson junction | The accumulated response must oppose its own driver | An accumulator with opposing feedback | 0.001753 → 1.83 × 10⁻⁶ |
| Nutrient dynamics | One process must deplete both stocks | Subtract the same active rate twice | 0.179479 → 0.027711 |
| Chemotaxis | An opposing response must explain the return | An integrated return term and a transformed output | 0.464304 → 0.028348 |

Before selection the hybrid pools had 293 distinct eligible fitted records across the nine tasks. The verifier classified 127 as supported on the executable requirements, 132 as unresolved and 34 as conflicting. The corresponding counts for algorithm-only construction were 120, 147 and 47 out of 314. These are fitted records after deduplication within each pool. They can share an equation structure.

All four selected parents were unresolved. None had an established conflict. The [earlier forced-parent control](PHASE_C_VERIFICATION_FEEDBACK_RESULTS.md) tests explicit conflicts separately. The chemotaxis model reproduced the direction of return in 12 of 12 contrasts, up from 10. Finer integration confirmed attribution to the same participant. Those contrasts share a control and do not imply agreement in magnitude. The only complete readings supported were binocular rivalry and chemotaxis. Seven retain explicit physical obligations.

**What drove the gain?** Both starting pools contained at least one executable pass on seven systems, five in the accuracy band. The revisions supplied competitive passes for the remaining four. Within the final pools the same candidates would have won on simplicity and training loss alone. The refit comparison shows the value of searching further. It cannot establish the benefit of the final veto or of adaptive ordering. Two follow-ups separate where to spend the revision budget from which equations to fit.

The two constructors produced the same final fits on seven systems. The hybrid's edited sketch improved the laser. Replacing two starts in the binocular rivalry search displaced the winning algorithmic proposal and raised validation NMSE from 0.002179 to 0.018531. This is a comparison of two complete search pools. It gives no general preference for Qwen.

**What changed from the earlier result of 0.006691?** The [archive experiment](PHASE_C_VERIFICATION_FEEDBACK_RESULTS.md) started from 662 previously eligible fits, including retained refits. Here the hybrid built the initial models from scratch and retained 293. Two decisions explain almost all of the difference in validation NMSE. Binocular rivalry rose from 0.002334 to 0.018531 and glycolysis from 0.001823 to 0.006337. Neither earlier winning structure appeared among the new hybrid invitations, even allowing hidden-state renaming and reordering of terms. Both new winners already passed the executable requirements, so neither triggered revision. Scientific verification alone cannot detect every missed opportunity to improve prediction. The matched refit comparison in this study uses the same initial candidates in both arms.

### Where to spend a fixed second budget

The [allocation control](PHASE_C_REVISION_ALLOCATION.md) reran the same second search on every incumbent in isolation. Each operational policy spent 80 additional starts on four systems. This was a separate retrospective calculation after locking the original decisions. All overlaps reproduced exactly.

| Rule | Hybrid mean | Hybrid passes | Algorithm mean | Algorithm passes |
|---|---:|---:|---:|---:|
| Unmet checks | 0.008992 | 9 | 0.007246 | 9 |
| Largest training errors | 0.009201 | 8 | 0.006958 | 8 |
| Uniform random choice, expectation | 0.045823 | 6.78 | 0.042868 | 6.78 |
| Lowest possible validation mean in hindsight | 0.008704 | 8 | 0.006958 | 8 |

In each condition exactly one of the \(\binom94=126\) allocations passed the executable checks everywhere. That allocation ranked second on mean validation error. The best allocation for accuracy alone moved a search from the junction to yeast glycolysis. Revising all nine cost 180 extra starts and achieved 0.008524 in the hybrid condition and 0.006693 in the algorithm condition. These ranks describe one panel. The two conditions share tasks and are not independent replications.

The two operational rankings agreed on the iodide, nutrient and chemotaxis searches. Those three accounted for 99.7% of the gain over stopping in both modes. The verifier spent the fourth budget on the unresolved junction. Ranking by training error picked binocular rivalry in the hybrid and glycolysis in the algorithm control. Against that rule the verifier lowered hybrid validation error by 2.26% and raised algorithm-only error by 4.14%. Its consistent gain here was one additional executable pass.

### Does the requirement help choose which equations to fit?

The [follow-up design](PHASE_C_REVISION_SPECIFICITY.md) kept the same four triggers, parent fits, training trajectories, fitting allowance and final verifier. In the broad search only, we withheld the applicable predicate during edit nomination. Its menu combined every legal single requirement for the given channel roles, including prohibitions, plus an empty one. Both arms still knew the coarse public pathways. The comparison asks whether telling the constructor which requirement matters changes what gets fitted.

For example, the junction requires an accumulated response that opposes its driver. Let \(y\) be voltage divided by \(0.5\) and \(u\) bias current divided by \(0.6\). Time is unchanged. The original model was

\[
\begin{aligned}
y' &= -0.63740y+0.95450z+59.47493\sin(u/50),\\
z' &= -0.010048\sin(u/0.34148)-0.97279y+0.008230,\quad z(0)=-0.61903 .
\end{aligned}
\]

A negative loop exists, but the extra input and offset leave the interpretation as an integral of voltage unresolved. The revised model was

\[
\begin{aligned}
y' &= -0.63955y-2.70260\tanh(z/0.57100)+1.19907u,\\
z' &= 0.21161y,\quad z(0)=0.12882.
\end{aligned}
\]

Now \(z\) accumulates voltage up to scale and an initial value. Its contribution to the voltage equation decreases as \(z\) rises. Both menus included this structure with the same solver initialization. Guidance moved it from **rank 281 to rank 9**. With ten structures allowed, only the guided search fitted it. This is a concrete improvement in how the search spent its budget. It still leaves open whether the opposing term has the physical meaning of a supercurrent.

The broad search retained a passing alternative with training NMSE 0.002819. Its forecast winner achieved 0.002439 but left the requirement unresolved. Even a band computed from that forecast loss would end at 0.002561. The actual band starts from the best loss and cannot extend further. The guided fit achieved \(1.64\times 10^{-6}\) and passed the executable condition. No physical measurement entered that choice.

| System | Guided options | Broad options | Common picks of ten | Guided winner rank, guided / broad | Guided / broad validation NMSE |
|---|---:|---:|---:|---:|---:|
| Iodide reaction | 223 | 696 | 6 | 1 / 1 | Both 6.50 × 10⁻¹⁷ |
| Junction | 226 | 644 | 1 | 9 / 281 | 0.00000183 / 0.001751 |
| Nutrient dynamics | 252 | 599 | 6 | 1 / 1 | Both 0.027711 |
| Chemotaxis | 372 | 588 | 4 | 1 / 1 | Both 0.028348 |

Both construction conditions gave the same four comparisons. Every guided structure was present in the broader menu. Each guided winner was available with the same initial values. Across the four revised cases in each condition, the searches fitted 17 common structures among 40 and shared 33 exact numerical requests among 80. The broad menu could reproduce 77 of the 80 guided requests, including solver starts. The other three used a different representation or initialization. All 80 guided starts and 46 broad starts ranked favorably under the structural screen. This is a preference computed before fitting. Evidence after fitting determines the grade.

| Construction | Edits | Mean NMSE, revised four | Mean NMSE, all nine | Passes, revised four | Passes, all nine | Objective calls | Starts without an eligible endpoint |
|---|---|---:|---:|---:|---:|---:|---:|
| Hybrid | Guided | 0.014015 | 0.008992 | 4/4 | 9/9 | 5,718 | 12 |
| Hybrid | Broad | 0.014452 | 0.009187 | 3/4 | 8/9 | 4,499 | 7 |
| Algorithm | Guided | 0.014015 | 0.007246 | 4/4 | 9/9 | 5,735 | 11 |
| Algorithm | Broad | 0.014452 | 0.007440 | 3/4 | 8/9 | 4,572 | 7 |

The comparison holds the number of starts and per-start ceiling fixed. It changes the mix of operators and initializations. It cannot establish a speed advantage. In both conditions only the junction changed. Its four validation events improved. The other 32 tied, 20 by design. Complete endorsement stayed at one among the four and two among all nine. Most of the gain over refitting carried over to a broader search without the specific predicate during nomination. The incremental evidence for guidance comes from **one system**. All arms still used the cited requirements in the initial search, the decision to revise and the final checks.

## The gap between a correct equation property and a physical interpretation

The distinction matters in both directions. A requirement may specify only an effect that the equations establish completely, such as weakening and mutual inhibition in binocular rivalry. That leaves the choice of physical adaptation variables open. Conversely, a task can name a particular material. The equations may pass a route check while leaving the material's identity in doubt.

The table uses the **same selected hybrid fits** throughout. A second public reading identifies which independently measured quantity can test a mathematical role. Each comparison estimates an affine observation function on other training schedules and tests it on the omitted schedule group. The reference chooses a single contemporaneous measured target or supplied signal under the same calibration protocol. Lower sensor NMSE is better. The target forecast NMSE above answers a different question.

| Mathematical property | Physical interpretation to check | Sensor NMSE from hidden state | Sensor NMSE from measured signal |
|---|---|---:|---:|
| An ordered path through an intermediate | F6P in glycolysis | 0.01754 | 0.3477 |
| Removal through a shared participant | Chlorite in the iodide reaction | 5.37 × 10⁻¹⁷ | 0.09779 |
| An accumulator opposing its driver | Junction phase | 9.68 × 10⁻⁷ | 0.2648 |
| A shared consumption rate | Oxygen in nutrient dynamics | 0.08096 | 0.7331 |
| An ordered path through an intermediate | The Y pool in the trimolecular reaction | 0.001956 | 0.3063 |
| Amplification through an intermediate | Laser inversion | 1.97 × 10⁻¹⁸ | 0.8957 |

The fitted coordinate predicted all six measurements more accurately than the single-signal reference in this comparison. That result is compatible with a substantial error at a particular time. It also cannot by itself establish a process such as a supercurrent acting through junction phase. We retain the original obligations alongside the numerical evidence.

### Why seven physical questions remain

For each selected hybrid model, the first column of findings below describes what the fitted equations and the executable checks support. The second describes what the independent reading leaves open. This distinction is fixed before the extra measurements are examined.

| System | Supported in the model | What the reading leaves open |
|---|---|---|
| Glycolysis | Supply affects ADP through a dynamic intermediate. | Does that intermediate measure the F6P pool? |
| Iodide reaction | A responding intermediate participates in a loss term. | Is the participant chlorite and is the process chemical removal? |
| Josephson junction | An integral of voltage contributes an opposing term. | Is the integral phase, and the term a supercurrent? |
| Nutrient dynamics | One active rate consumes both modeled stocks. | Does the second stock measure oxygen? |
| Trimolecular reaction | The effect of supply passes through an intermediate on its way to X. | Does the intermediate measure the Y pool? |
| Laser | Pumping acts through the same state that increases the photon growth rate. | Does the state measure the excited population and implement the proposed physical gain? |
| Binocular rivalry | Both percepts weaken with sustained activity and inhibit each other. | No additional clause. The reading does not identify the physical adaptation variables. |
| Epidemic | The modeled contact-driven transfers must pass through a stage before entering the infectious population. | Do the source stock, flow and stage represent susceptibles, transmission and incubation? |
| Chemotaxis | The same evolving state helps activity return toward its original level across the matched steps. | No additional clause. The reading does not identify a particular molecular process. |

**How informative can an unassigned measurement be?** In the epidemic example the richer public reading explicitly allows the exposed fraction to aggregate several incubation stages. It leaves the intervening state unnamed. The verifier found that all eligible modeled transfers passed through \(z_2\). Separately, when calibration was free to choose any coordinate, it selected \(z_2\) in all 16 held-out schedule groups. The resulting affine prediction of the exposed fraction had NMSE \(1.38\times10^{-17}\). This makes \(z_2\) a strong candidate to measure exposure on these trajectories. The choice came from matching observations, so we report it as exploratory and keep it separate from the six independently assigned comparisons.

### Why a shared process can leave its proposed label in doubt

In the hybrid nutrient example let \(s=t/2\), \(y=\mathrm{nutrient}/29.39005644\), \(u=\mathrm{nutrient\ supply}/35\). The original fit was
\[
y'=-0.69273-0.53696y+2.29192u-0.15451z,\qquad
z'=1.65047y-0.17502z,\quad z(0)=6.04715.
\]
A negative effect on the measured rate does not establish joint depletion. The revised fit was
\[
r=2.44641\, yz\,\frac{K^2}{y^2+K^2},\qquad K=0.0945578,
\]
\[
y'=3.12212u-2.66882y-r,\qquad
z'=0.0687584-0.135427z+7.27769y-r,\quad z(0)=29.64656.
\]
The same loss now occurs in both equations. Does \(z\) measure oxygen? Two samples of the revised trajectory give a counterexample to an exact increasing calibration.

| Training event | Time | Fitted \(z\) | Measured oxygen |
|---|---:|---:|---:|
| train_02 | 42.4 | 18.38167 | 58.44404 |
| train_12 | 24.6 | 18.42406 | 27.89540 |

The fitted level rose while measured oxygen fell by 30.54864. At least one reading must miss by at least half the gap, **15.27432**. A separate pair rules out a decreasing conversion even more strongly. The best single positive multiplier \(\text{oxygen}_i \approx c z_i\) still misses a reading by **24.87145**, with limiting samples at times 47.2 on train_10 and 24.4 on train_12. These bounds apply to this fitted coordinate. Other parameters, another coordinate or a different observation equation remain possible.

### A successful interpretation needs separate evidence too

For the laser, both searches found amplification through an intermediate. The hybrid joined the flow coefficients in a cached Qwen sketch. In solver coordinates its fit was
\[
 y'=1.242643\,yz-y,\qquad
 z'=1.126631u-0.2z-1.242643\,yz,\qquad z(0)=0.804736.
\]
Both versions forecast photon number well. A separate inversion measurement distinguishes their hidden states. The hybrid's coordinate predicts it with affine calibration NMSE \(1.97\times10^{-18}\). The corresponding algorithm-only result is 0.61583. This supports compatibility with a measurement under the stated map. It leaves physical uniqueness open.

### How to audit any eligible role

* **Inspect the fitted equations.** Track which participant actually witnesses a binding claim. Check net signed interactions after cancellation and, where applicable, exchange simulated internal trajectories between matched inputs. These are calculations inside a fitted model. Physical transmission is a separate claim.
* **Test identifiability.** Look for allowed rescalings of connected hidden coordinates. In a separate two-stage control, interchanging two decay rates leaves the output invariant for every forcing from zero starts. The maximum computed output difference was \(4.44\times10^{-16}\). A measurement of one stage separates the rivals on all five omitted inputs. A unit change alone ties them.
* **Evaluate withheld channels.** Use a second public training view only if the clocks, commands, measured targets, starts and corresponding events match. The dynamic fit stays fixed. Hold out a schedule group while choosing the coordinate and affine calibration on the others. For command differences hold out both groups. This checks the measurement map on known interventions. It is separate from forecasting new interventions.
* **Test a stated observation model.** Across all additional readings, compute the exact [minimum worst error for a monotone map](PHASE_C_SENSOR_ORDER.md) and [positive change of units](PHASE_C_PHYSICAL_UNITS.md). Both take \(O(N\log N)\) comparisons for \(N\) samples. The unit check at a given error tolerance needs \(O(N)\). Fitted values and interval endpoints are treated as recorded. The padded two-resolution intervals are a sensitivity analysis without a rigorous enclosure of the ODE.
* **Check changes of coordinates.** The [initial-value test](PHASE_C_COORDINATE_AMBIGUITY.md) gives a minimum set of additional independent initial variations needed to exclude affine mixing of the observed targets into the hidden states. All six linked final models in each search already had enough variation. Each had one hidden state. Under the common preparation assumption, the order bounds survive all such changes. For example, a new choice of affine coordinates cannot explain away the oxygen discrepancy.
* **Retain uncertainty.** No default error threshold or physical identity is inferred. Without a declared tolerance, report error floors, sample locations and predictions. With a tolerance, separate compatibility, sensitivity to integration resolution and incompatibility even with the allowance. The [two-comparison design](PHASE_C_DISCRIMINATING_MEASUREMENTS.md) can suggest what to measure. Two correct signs alone can miss a different reversed pair.

An independently specified participant could be checked for three of six named extra sensors initially and all six after revision. The two adaptation channels, exposed fraction and methylation level lack a binding link. They remain exploratory even where their numerical correspondence is close.

## Scope and safeguards

The solver currently handles dense clean driven tasks with one or two measured targets, common hidden preparation and a finite graph and equation vocabulary. The experiment used an independently supplied formal reading. General interpretation of arbitrary scientific prose remains open. The algorithms use roles and measurements. The study adapter chooses the nine public cases and the display supplies their names. Replacing names and role descriptions with opaque labels after parsing reproduced all 18 decisions in separate searches. This control tests name dependence inside search. It does not measure transfer to new physics or invariance of a language model to rewording.

See the [original plan](PHASE_C_MECHANISM_INTEGRATION_PLAN.md), [selection safeguards](PHASE_C_MECHANISM_INTEGRATION_CHECKS.md) and [measurement controls](PHASE_C_MECHANISM_INTEGRATION_EVIDENCE.md) for the chronology of the design choices. The algorithms and data were familiar before this study. Validation is development evidence.
