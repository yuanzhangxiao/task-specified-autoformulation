# Can a failed requirement direct the next equation change?

28 December 2026 · Nine public training packets · Development validation · Corrected, exploratory replication

**Yes, for the executable requirements tested here.** Starting with the earlier combined search, four of nine selected models lacked evidence for an obligatory behavior. Returning the findings to construction produced four replacements. All nine selected models then passed every executable check, with mean validation NMSE falling from **0.066437 to 0.006691**. The nine resulting fits exactly matched the strongest ones already available to the current selector on these systems. **A fixed order of equation edits did just as well.** We see a benefit from trying different equations after a failed check. The data give little reason to prefer adaptive ordering for these forecasts.

Only **two** tasks, binocular rivalry and chemotaxis, had sufficiently complete formal readings to endorse the selected models for the whole statement. For the other seven we can verify mathematical properties while lacking a way to establish, for example, that a fitted variable really represents oxygen. We issue all nine numerical forecasts and carry the limitations alongside them.

## How to interpret the comparison

The [plan](PHASE_C_VERIFICATION_FEEDBACK_PLAN.md) distinguishes an operational question from a reconstruction question. What would the strongest previous search still need? Could the new stage recover its performance starting with earlier, weaker models? These pools overlap. There are nine distinct systems throughout.

| Starting pool | Action | Passes out of 9 | Complete endorsements | Mean training NMSE | Mean validation NMSE |
|---|---|---:|---:|---:|---:|
| Strongest prior search | Retain | 8 | 1 | 0.010301 | 0.006691 |
| Strongest prior search | Recheck numerical evidence | 9 | 2 | 0.010301 | 0.006691 |
| Earlier combined search | Retain | 5 | 1 | 0.074843 | 0.066437 |
| Earlier combined search | Refit the same equations | 5 | 1 | 0.074479 | 0.066186 |
| Earlier combined search | Fixed edits | 9 | 2 | 0.010301 | 0.006691 |
| Earlier combined search | Adaptive edits | 9 | 2 | 0.010301 | 0.006691 |
| Smaller search | Retain | 4 | 1 | 0.129773 | 0.113878 |
| Smaller search | Refit the same equations | 4 | 1 | 0.124242 | 0.121437 |
| Smaller search | Fixed edits | 9 | 2 | 0.011866 | 0.009009448 |
| Smaller search | Adaptive edits | 9 | 2 | 0.011866 | 0.009009245 |

* **Strongest prior search.** All 760 selectable fits remained available. The chemotaxis prediction already reproduced 12 of 12 observed returns. The verifier was uncertain which internal participant accounted for the response. At the original fitted coefficients, a refined RK4 integration and an independent DOP853 integration agreed to within \(7.12\times10^{-10}\) in relative terms. The attribution remained above the required margin after charging the uncertainty. No forecast, equation or fitted coefficient changed.
* **Earlier combined search.** This is the hybrid and joint pool including retained refits, abbreviated HJ+ in the protocol. Construction started with its 662 selectable fits. The later extensions and their fits were withheld. A separate standalone run received just the earlier winning parent for each task, the public training packet and the independent formal reading. It reproduced the same nine selections and all 80 numerical starts without access to any earlier checks, siblings or later fitted models.
* **Smaller search.** Here 168 of 180 initial fits were selectable. Five forecasts changed. Twenty validation events improved and the remaining sixteen were unchanged. On the Josephson junction the two policies reached the same training loss floor. The fixed search selected four processes within tolerance while the adaptive search selected five at the floor. This one selection accounts for the very small difference in the two means.
* **Comparison within a pool.** All fitting arms share the trigger, initial models, public requirements, optimizer, budget ceiling and protection check. Fixed edits order the available models once without using the parent's or offspring's grades for ranking. Adaptive edits use which requirements failed and what improved in the first round. The [additional guarded policy](PHASE_C_VERIFICATION_FEEDBACK_FOLLOWUP.md) and adaptive policy selected the same forecasts here. Neither comparison isolates the benefit of the trigger from the benefit of searching a larger equation family.

### What changed, system by system

All numbers below are validation NMSE for the earlier combined search. The fixed and adaptive policies selected identical fitted models. Values near numerical precision should be read as near zero.

| System | Original | Refit only | With equation edits | What the algorithm did |
|---|---:|---:|---:|---|
| A1 · Glycolysis | 0.001823 | 0.001823 | 0.001823 | Retained |
| A2 · Iodide reaction | 0.010566 | 0.010566 | <1e−12 | Constructed a shared removal rate |
| A3 · Josephson junction | 7.29e−9 | <1e−12 | <1e−12 | Removed two terms to obtain an accumulator |
| A4 · Respiration | 0.158073 | 0.155813 | 0.027711 | Coupled two balances by the same loss |
| A5 · Trimolecular reaction | <1e−12 | <1e−12 | <1e−12 | Retained |
| A6 · Pumped laser | <1e−12 | <1e−12 | <1e−12 | Retained |
| A7 · Binocular rivalry | 0.002334 | 0.002334 | 0.002334 | Retained |
| A8 · Incubation | <1e−12 | <1e−12 | <1e−12 | Retained |
| Chemotaxis | 0.425138 | 0.425138 | 0.028348 | Changed how the internal state drives the observation, restoring all 12 measured returns |

Across all 36 validation events, **15 improved, 20 were unchanged and one worsened**. The exception was the intermediate pulse in respiration (`validation_pulse_mid`), where NMSE rose from 0.003528 to 0.006405. Chemotaxis accounts for 74% of the mean reduction. Excluding that system leaves a mean of 0.021599 before and 0.003984 after. The median across the nine systems was 0.001823 before and below \(10^{-12}\) after. Total hidden states stayed at eleven, and total process count fell from 51 to 47. These counts measure the size of the selected equations. They give no guarantee that their hidden variables are identifiable.

## How a finding changes an equation

An equation is eligible for revision when the fitted realization contradicts a binding proposition or lacks a witness that another equation could supply. Matching trajectories, a measured intervention and a stable proof of its effect are distinct. If the necessary comparison is missing, the response is to request evidence. A possible integration error is checked at fixed coefficients first. The [method](PHASE_C_VERIFICATION_FEEDBACK_METHOD.md) describes the search, evidence types and protection invariant.

The fitted examples use scaled time \(s\) and rounded coefficients. In each equation \(y\) starts at its scaled observation. Their symbols denote mathematical variables. Assigning a particular substance or process to a hidden state requires further evidence.

### A very good forecast with an unresolved mechanism

The Josephson junction parent in the earlier combined pool already had training NMSE \(7.86\times10^{-8}\). Its hidden state depended directly on the input and leaked toward zero. Time is unscaled, \(y\) is voltage divided by 0.5, and \(u\) is the bias current divided by 0.6. The initial \(z\) was fitted at \(-1.91136\) in the parent and \(-1.91107\) in the revised model.

\[
\begin{aligned}
dy/ds &= -0.63905y+1.99999\sin(z/6.27230)+1.20016u,\\
dz/ds &= -0.00398u-3.13435y-0.00102z .
\end{aligned}
\]

The stated requirement calls for accumulation and an opposing action. The algorithm removed the direct input and leak in the second equation, then refit both equations.

\[
\begin{aligned}
dy/ds &= -0.64y+2\sin(z/6.27212)+1.2u,\\
dz/ds &= -3.13606y .
\end{aligned}
\]

The hidden state now integrates the measured voltage up to scale and orientation. The verifier found the requisite opposition. This is a simpler mathematical explanation of data that the parent already predicted well. The test alone cannot establish that the internal coordinate really represents superconducting phase.

### Constructing a shared process

On respiration the initial model had no verified common rate depleting both stocks. The constructor introduced a single active rate in both equations. Here \(s\) is elapsed time divided by two, \(y\) is the nutrient level divided by 29.39006 and \(u\) is its supply divided by 35. The fitted \(z(0)\) was 29.64656.

\[
\begin{aligned}
v(y,z)&=2.44641\,\frac{0.09456^2\,yz}{0.09456^2+y^2},\\
dy/ds&=3.12212u-2.66882y-v(y,z),\\
dz/ds&=0.06876-0.13543z+7.27769y-v(y,z).
\end{aligned}
\]

The same consumption term affects both balances. Training NMSE fell from 0.16326 to 0.04028. Its presence supplies a common depletion witness. It leaves the oxygen interpretation of \(z\) open. Two separately written rates can also yield the same derivatives when their coefficients happen to agree. The check establishes how a process is shared in this fitted graph. Forecasts alone cannot establish that the underlying system uses that representation.

### Where most of the forecast gain came from

For chemotaxis in the earlier pool, the initial model used two differential equations. A persistent change in the input could shift the equilibrium of both. It reproduced the required return on ten of twelve measured steps. Here \(s\) is elapsed time divided by ten, \(y\) is measured activity divided by 0.9999636, and \(u\) is the input divided by 200. The parent used \(z(0)=0.61029\).

\[
\begin{aligned}
dy/ds&=-0.99929y+0.62938z-0.12326\,\operatorname{asinh}(u/0.05566),\\
dz/ds&=0.40585\,\operatorname{asinh}(u/23.83835)-0.10227y+0.03281 .
\end{aligned}
\]

Both searches selected an integral feedback model from the available alternatives. Write \(g(u)=\operatorname{sign}(u)\log(1+|u|/0.08509919)\) and \(h(y)=\log(y/(1-y))\).

\[
\begin{aligned}
dz/ds&=0.6542343-1.897148y,\qquad z(0)=0,\\
h(y(s))&=h(y(0))+z(s)-5.236115\,\big[g(u(s))-g(u(0))\big].
\end{aligned}
\]

An input change acts immediately through the observation equation. If activity falls, the derivative of the internal state increases, which pushes activity back up. At any interior steady state under constant input, \(y=0.6542343/1.897148\approx0.345\) regardless of the input level. Both models were judged on the same observed output and the same twelve matched steps. The revised model reproduced the direction of all twelve returns. The verifier then checked that a particular internal participant actually accounted for the response. This is a replacement of the equation family. The smaller process count uses the library's convention for counting an observation equation.

### A controlled change of obligation

Orion supplied a separate synthetic two-position apparatus in which a command affects a carriage and its follower. Our additional training control changed only the status of the route through the carriage, in matching text and formal readings. All three versions still required an effect on the follower. They used identical trajectories. We also repeated the experiment with the new parent already containing the route.

| Submitted model | Required route | Optional route | Forbidden route |
|---|---|---|---|
| Route absent | Add the carriage contribution to the follower equation | Retain | Retain |
| Route present | Retain | Retain | Seek removal, warn on forecast, return compliant alternative |

Before adding the route, training NMSE was 0.06497. With the route required the chosen equation added a positive carriage contribution and reached \(1.38\times10^{-13}\). When the route was forbidden in the reverse experiment, the accurate forecast still conflicted with that prohibition. The algorithm withheld endorsement and returned a compliant alternative at 0.04378. The error of that alternative came almost entirely from the follower. A hidden copy of the carriage with identical dynamics and initial conditions could be indistinguishable in these experiments. These are numerical results under a search budget. They do not prove every compliant model would have that discrepancy. An independent oscillator control with no matched steps returned `needs_more_evidence` without a single optimization start.

## What happened to the conflicting models?

None of the selected forecasts in the two earlier pools had a proven conflict. All nine operational triggers across those pools were unresolved. To test actual conflicts we also enrolled failed parents **before making new fits**. Diagnostic parents could not supply a forecast for the nine-system comparison. Counts here are parent–pool combinations. The 17 conflicts span six systems and the 17 unresolved cases span nine. They do not represent 34 independent tasks.

We distinguished three questions. Did any protected descendant pass every executable check? Did one pass while staying within the parent's training tolerance? If the scientist had submitted **only this parent**, which model would the selector have returned among this parent and its protected descendants? The last question is a post hoc replay with the existing starts. The selector recomputes its accuracy band after admitting the repairs.

| Initial grade | Fitting policy | Any passing repair | Competitive with parent | Passing forecast in isolation |
|---|---|---:|---:|---:|
| Conflict | Same equations | 0/17 | 0/17 | 0/17 |
| Conflict | Fixed edit list | 17/17 | 16/17 | 16/17 |
| Conflict | Adaptive edits | 17/17 | 16/17 | 16/17 |
| Unresolved | Same equations | 4/17 | 3/17 | 3/17 |
| Unresolved | Fixed edit list | 17/17 | 16/17 | 16/17 |
| Unresolved | Adaptive edits | 17/17 | 17/17 | 17/17 |

The diagnostic sample deliberately overrepresents missing paths. Counting each parent–pool pair once, including those used in the main experiment, gives the following breakdown. A pass in this table describes the forecast the adaptive policy chose when this parent was submitted alone.

| Original finding | Why it failed | Passing choices |
|---|---|---:|
| Conflict | No directed path through the required intermediate in the required order | 13/13 |
| Conflict | Every available return path reinforced the initial change | 2/2 |
| Conflict | At least one response had the opposite sign on the checked grid | 1/2 |
| Unresolved | A route existed but its direction, activity or transmission was unconfirmed | 7/7 |
| Unresolved | No verified accumulator or common loss | 4/4 |
| Unresolved | Self-weakening was too small to measure or had mixed signs | 2/2 |
| Unresolved | The claimed exclusive transfer or its membership was unclear | 2/2 |
| Unresolved | An opposing return was incomplete | 2/2 |

In particular, the two incubation parents lacked an affirmative witness that new production passed through the required stage. Both achieved one after revision. This checks a statement about flows in the submitted equations. It leaves their physical meanings open.

The one remaining case was an auxiliary binocular rivalry parent, `j18+`. A removal replaced contrary evidence for one self-weakening response with an unresolved result, improving training NMSE from 0.02567 to 0.02430. A different candidate passed every check at 0.04501, above both the original parent ceiling of 0.02695 and the updated ceiling of 0.02551. The isolated forecast therefore remained unresolved. The supported alternative was available separately. The operational binocular rivalry winner already passed.

For nine distinct earlier graphs with an absent ordered route, refitting could never create the missing leg. Both edit methods found competitive repairs in all nine. For example, a glycolysis parent let the supply reach the observed quantity directly and only then the hidden pool. The new balance supplied the pool first and drove the observation through a shared transfer \(v=3.50437\,y^2z\). Training NMSE fell from 0.08682 to 0.00756. A stronger sibling was already available. The repair changed the submitted model. The forecast for this task stayed the same. These nine cases overlap the other controls.

**How much did adaptive ranking add?** When each intervention competed against the original pool, adaptive edits produced a passing descendant inside the updated accuracy band in 27/34 cases, fixed edits in 22/34 and same-equation refits in 1/34. Requiring the passing graph to be absent from the starting pool leaves 23, 21 and zero. All five extra in-band successes over the fixed search came from auxiliary cases. Three returned a structure already available. One of the other two also had a competitive same-equation refit. The adaptive and fixed orders shared 42/45 first-round proposals and 67/90 across both rounds on the operational parents. The fixed search tried all nine numerical fits ultimately selected by the adaptive search as replacements.

**Did protection matter here?** Among 567 numerically eligible adaptive starts, 556 preserved prior findings. Removing just the last protection filter changed zero of the 34 isolated adaptive selections. This does not evaluate a search that also removes protection during generation. The formal benefit applies to each admitted edit under the fixed reading. Retained findings cannot become unresolved, and conflicts cannot be added. A scientific verdict can still hide changes to individual responses within an unresolved check.

## Budget, correction and reproducibility

Each system had 16 training events and four validation events. The optimizer, edit order and selector used the full training set. Each version sealed its training choices, then sealed validation forecasts from the observed initial values and supplied signals before scoring the subsequent measurements. Error is mean squared rollout error divided by the training variance of each target, averaging targets within an event, events within a system, and the nine systems equally. Test data stayed closed. The same validation systems were used during earlier development.

For an eligible parent, the search fits five proposed models in each of two rounds, with two starts per model. The maximum per start is 108 optimizer evaluations including the window stage. Starting pools, eligibility and the formula for the training band were held fixed. A competitive pass must retain the parent's established findings and have training NMSE at most \(L+\max(10^{-4},0.05L)\) for the stated reference \(L\). The selector uses the minimum loss over the augmented pool for its final band. A partial reading blocks full scientific preference. It does not stop a more accurate repaired graph from winning.

| Method | Calls on four earlier winning parents | Calls on all 34 interventions | Additional audit integrations on all 34 |
|---|---:|---:|---:|
| Same-equation fits | 5,651 | 47,785 | 5,058 |
| Fixed edits | 5,886 | 54,258 | 4,958 |
| Adaptive edits | 5,639 | 54,764 | 4,880 |
| Guarded edits | 5,639 | 54,781 | 4,872 |

The 34 interventions include the nine repairs of previous winners and 25 additional diagnoses. The fixed-coefficient recheck is separate. We charged 680 starts per fitting policy, or 2,720 total. Their total budget consumption was 18,188 window and 193,400 full evaluations plus 19,768 audit integrations. The cache executed 1,190 distinct starts using 91,474 evaluations and 8,696 audit integrations. Ranking also consumed regression screens. The repeated fits for software verification are additional work. There is no claim of a wall-clock speedup.

A retrospective training-only check replayed selection after every two starts. In the earlier pool, the first nomination on each of four affected systems already yielded the eventual winner in both edit orders. Those eight starts used 290 optimizer calls in each policy. In the smaller pool the first nominations yielded only three of five final winners and four of five passing choices. By the end of five nominations all five passed, still with only three of the eventual winners. A stop after the first success could change model choice. These results do not validate an early stopping rule on fresh tasks.

### What changed after the first validation comparison?

The [registered run](PHASE_C_VERIFICATION_FEEDBACK_FIRST_PASS.md) obtained 9/9 executable passes at 0.020602 with fixed edits and 8/9 at 0.021442 with adaptive edits on the earlier pool. Its disappointing performance relative to known solutions prompted an inspection. We found an unmeasured error represented as zero in 60 of 8,351 proposed edits across ten of 34 menus. The [correction](PHASE_C_VERIFICATION_FEEDBACK_CORRECTION.md) at `1c9164ce` uses an explicit missing value and tries scored alternatives first within the same priority group, preserving measured zeros. This redirected fitting slots for the iodide reaction and respiration. The first run and corrected run have 1,180 requests in common. All 1,180 returned exactly the same numerical results and scientific assessments. The corrected version omitted eight prior starts and added ten. We preserved both comparisons. **The corrected results are exploratory** because we had already seen validation scores. They are unsuitable as an independent estimate of performance on novel systems.

### What is general?

The repair stage takes a fitted graph, the public training data and separately supplied formal requirements. It uses the same decision procedure for a required interaction, a prohibition, a missing intermediate, a signed shared rate or a return after a step. It can preserve the model, request evidence, refine a calculation, remove or reroute an interaction, change a rate or rebuild a compatible set of equations. Every proposed model must earn its findings from its fitted behavior. Optional statements give no score advantage. No benchmark identity, private simulator, task-specific threshold or reference equation selects an edit. The mapping from a type of requirement to possible edits is designed by us. The experiments reuse earlier mathematical families and models, including language-model proposals in the hybrid pool. There were no new language-model calls.

All 1,190 fits reproduced with channel names, units and prose masked **after interpretation**. Reversing the evaluation order preserved the results. The validation records were checked against a second benchmark implementation and recounted directly from exported trajectories. Orion separately verified the training accounting, including 136 isolated decisions, 5,345 finding transitions and 108 forecast choices. These checks test reproducibility and independence from names. They do not establish transfer to new domains or remove the need to supply a formal reading.

This experiment covers dense, clean trajectories and a bounded library of signed processes with one or two hidden states and at most twelve processes. A joint reconstruction is available for at most two measured outputs. Some operators require one. Candidate fitting can stop at its budget, as it did for the winning respiration fit. An integral readout can be selected and assessed but cannot be revised by this interface. Unmeasured identities, ambiguous interpretations and unidentifiable mechanisms remain open.

## Recommendation

Keep the diagnosis, equation edits, numerical recheck and protection of earlier findings. Use fixed ordering as the simpler default for this comparison. Retain the adaptive policy for controlled studies of genuinely difficult failures. A fresh comparison should lock the ordering before looking at results, count independently successful structures and include tasks where the initial winner has a demonstrable conflict. Keep forecast error, executable compliance and full scientific endorsement separate.

## Reproduction records

The [method and CLI](PHASE_C_VERIFICATION_FEEDBACK_METHOD.md) describe how to run the repair on a new task. The evidence archive includes both reports, model and trajectory records, a standard-library recount, a nine-parent input archive and a replay script. The full historical comparison requires the archived starting pools and benchmark releases. The single-parent run is independent of these pools. The code for the corrected comparison and report is at `a4098453`.

| Record | Canonical SHA-256 |
|---|---|
| Training decisions | `4d981becf7d0e14e99f57fc48f46a090dec623127b7b438885edcbff111a4bce` |
| Masked optimizer rerun | `b7a7441c8a33f9fe19e0d5355a9be24b54837c1bd2e20c39ebd9e7a4ec5ca4eb` |
| Original and corrected requests | `cb90fd8fe30c2d1eb7a372ae746c318c9fa36e031da03bb6c3ba7a58f13a79d8` |
| Standalone comparison | `8651948920e9c01a592acb410bced8e86b51654b5e2989f5c73e57abc4df2e59` |
| Validation scores | `379e2ac74c47aa69a7c4c1ebf67f5abaebe116caf895f6b28d9d6e21185bcac1` |
| Reviewed trajectories | `99459fa787e1443add3466e9d6450e75f2e63c4dcc2d71b87974014e385f61df` |
| Tables | `09daf23c395d5cbfae189309312a5be7010aaf9aa2f3f3e535ae0a85831c9446` |
