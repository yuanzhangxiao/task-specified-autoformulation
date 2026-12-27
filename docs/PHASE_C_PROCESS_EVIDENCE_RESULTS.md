# What changes when a requirement names a process?

26 December 2026 · [Registered plan](PHASE_C_PROCESS_EVIDENCE_PLAN.md) · [Construction and bounds](PHASE_C_PROCESS_EVIDENCE_METHOD.md) · [Selection](PHASE_C_PROCESS_EVIDENCE_SELECTION.md) · [Reproduction](PHASE_C_PROCESS_EVIDENCE_REPLAY.md)

**One round of construction guided by the public requirements reduced mean validation NMSE from 0.06619 to 0.00669 at the same number of attempted fits.** The improvement was concentrated in three of the nine systems. Chemotaxis accounts for 74% of the reduction, respiration 24% and iodide 2%. For the junction, the gain was an interpretable equation for phase at effectively unchanged prediction error. The primary limitation is still deciding when a plausible mathematical realization is actually required by the text.

This is a development study on the nine familiar clean, named, hard tasks. We reused the [combined construction ledger](PHASE_C_JOINT_CONSTRUCTION_RESULTS.md). Earlier validation experience informed the design. Each new choice used all 16 training events per task, with coefficients and decisions locked before the four validation requests. This study leaves the frozen method, official test set and private draws untouched.

## Forecast and scientific outputs

Each result includes a numerical forecast and the status of each clause. The algorithm can also return a scientifically supported alternative outside the near-optimal training band. A **conflict** is a clash between one candidate and a tested requirement, including any extra assumptions made in translating it. A requirement is **unresolved** when its requested relation is neither established nor disproved. Neither status on its own proves that the specification is wrong. The [previous assessment](PHASE_C_JOINT_CONSTRUCTION_RESULTS.md#what-the-earlier-numbers-meant) separates the original 18 incomplete switches from the four hybrid switches that drove the earlier deterioration.

| System | Additional fitting | New construction | Automatic assessment of selected revision |
|---|---:|---:|---|
| A1 Glycolysis | .001823 | .001823 | Supported |
| A2 Iodide reaction | .010566 | \(6.50\,10^{-17}\) | Supported |
| A3 Josephson junction | \(6.47\,10^{-18}\) | \(6.28\,10^{-18}\) | Conflicts with an inferred direct input to phase |
| A4 Respiration | .155888 | .027711 | Supported |
| A5 Trimolecular reaction | \(6.03\,10^{-18}\) | \(1.77\,10^{-15}\) | Pure integrator unresolved |
| A6 Pumped laser | \(3.46\,10^{-16}\) | \(3.46\,10^{-16}\) | Supported |
| A7 Binocular rivalry | .002334 | .002334 | Shared loss unresolved |
| A8 Incubation | \(3.77\,10^{-18}\) | \(3.77\,10^{-18}\) | Exclusive delay passes, pure integrator unresolved |
| Chemotaxis | .425138 | .028348 | Recovery passes, upstream connection and pure integrator unresolved |
| **Mean over all 36 events** | **.066194** | **.006691** | **4/9 supported, 4 unresolved, 1 conflict** |

The denominator includes every requested event, with no fallback. Each open-loop trajectory starts at the permitted measurements. The simulator subsequently receives the scheduled inputs only. For each output we divide mean post-start squared error by its training variance. We average targets equally within each event, then average events within systems and systems equally. All nine systems have four events each. Tiny errors are on the numerical scale. No evidence here supports distinguishing their order scientifically.

### How much did the checklist matter?

| Comparison | Mean validation NMSE | Fully supported primary | Represented in separate AI review |
|---|---:|---:|---:|
| Previous result under its original rules | .066437 | 7/9 | 7/9 |
| Same previous primary equations, stronger checks | .066437 | 2/9 | 7/9 |
| Additional optimization of retained graphs | .066194 | 2/9 | 7/9 |
| New construction without the algebraic observation alternatives | .050778 | 4/9 | 8/9 |
| New construction with those alternatives | .006691 | 4/9 | 9/9 |

The first two rows use identical equations. The original checker marked eight as passing the clauses it knew. One of those omitted a public requirement from the checklist, giving seven with complete citation coverage. Stronger checks also asked for a shared process, a leak-free integrator, or return during a sustained intervention. Several of these demands exceeded the public wording. The comparison to use for the effect of construction is **2/9 to 4/9 under the same checks**.

Orion first assessed what the public text required and separately inspected 21 anonymized equations and their training trajectories without the selection labels or new validation scores. It judged 17 represented, three contradicted and one unresolved. All nine of the revised primary equations were among those 17. This is a second AI reading with prior task experience. It cannot certify latent identity or replace an expert. The previous report's stricter junction review asked for a pure voltage integral. Here the independent reader distinguished that sufficient law from the more general wording. The 7/9 in the first row uses this study's reading of the previous equations. The earlier 6/9 remains the result under its own review.

The stricter replay, retaining earlier wiring assumptions and adding the new tests, selected the same primary equations. The scientific preference did not switch a single primary relative to the simplicity rule within the training tolerance. Removing the algebraic observation alternatives from the pool changes only chemotaxis. That comparison retains the other candidates without replacing the removed slots. Using only the additional contrast objective where available would have yielded .006569 overall. The registered choice preferred the lower training error in chemotaxis (.047930 versus .049686), so the latter's slightly better validation score is descriptive only.

## What the equations say

Below, coefficients are rounded. The interactive report and JSON retain the fitted values. A prime denotes differentiation with respect to the displayed time coordinate.

### Respiration · The same process removes two quantities

> a respiration pathway through which nutrient consumption depends on an oxygen level that evolves over time and is depleted by that consumption.

The public requirement links nutrient consumption to oxygen depletion. The previous refit had an internal feedback state, but supplied no common oxygen-dependent loss. With \(n=\mathrm{nutrient}/29.390056\), \(u=\mathrm{supply}/35\), \(s=t/2\), the new equations are

\[
 v=\frac{2.446413\,n z}{1+(n/0.09455778)^2},\qquad
 n'=3.122115u-2.668824n-v,\qquad
 z'=0.0687584+7.277693n-0.135427z-v,\quad z(0)=29.64656 .
\]

A larger positive hidden stock increases the rate \(v\) at fixed positive nutrient. The **same** \(v\) depletes both stocks. The other terms can replenish the hidden stock, so its total derivative need not be negative. Their physical interpretation remains open. An independent [coordinate test](PHASE_C_PROCESS_COORDINATES.md) uses three distinct observed starts and the common hidden preparation to show why simply subtracting balances cannot erase this flux while preserving that preparation in the specified affine class.

Three validation events improved, including the short-period sinusoid (.48458 to .09148). The positive pulse worsened (.00219 to .00641). The remaining error and other compatible realizations preclude declaring that \(z\) measures oxygen.

**Iodide offers a useful contrast.** The public text asks for an evolving stock that removes iodide. Qwen also proposed that this removal consumes the stock itself. A shared loss fit extremely well, although the text permits the hidden quantity to have independent turnover. Treat the shared loss as a productive hypothesis.

### Junction · The latent state becomes a pure integral

> a restoring (supercurrent) pathway through which the junction phase, which accumulates over time, opposes the bias current's effect on the voltage.

With measured voltage \(V\), bias \(I\) and the learned hidden coordinate \(z\), set \(\phi=-z/6.272119\). Returning the selected equation to measured units gives, to rounding,

\[
 \dot\phi=V,\qquad \dot V= I-0.64V-\sin\phi,
 \qquad \phi(0)=0.304693 .
\]

The refit retained tiny direct forcing and decay terms in the hidden rate. The revision deleted both. Phase is now the accumulated voltage up to an initial offset and scale. The returning term opposes deviations where the sampled phase has positive cosine. The circuit can therefore express opposition through \(I\to V\to\phi\to V\). The automatic reading additionally asked for \(I\to\phi\to V\) without going through voltage first. This explains the conflict. It is evidence for questioning that translation, rather than evidence against the observed dynamics. No measurement here determines a unique absolute phase or excludes an equivalent change of variables.

### Chemotaxis · A fast response with an internal correction

> an adaptation mechanism through which a sustained change in attractant concentration is gradually compensated by an internal state that evolves over time, so that activity returns toward its pre-stimulus level.

For \(A=\mathrm{activity}/0.9999635653\), \(u=\mathrm{attractant}/200\), \(s=t/10\), \(H=1.000000001\), \(h(A)=\log(A/(H-A))\) and nonnegative inputs \(g(u)=\log(1+u/0.08509919)\), the equation is

\[
 h(A)=h(A(0))+z-5.236115[g(u)-g(u(0))],\qquad
 z'=0.6542343-1.897148A,\qquad z(0)=0 .
\]

The current input immediately changes activity. Lower activity then increases the correction rate. Inverting the strictly increasing \(h\) gives an explicit one-state ODE with an algebraic observation. None of its terms read future rows.

The earlier fitted model passed 12/12 control-subtracted training responses but only 10/12 absolute responses. Subtracting a drifting control can make it appear that a perturbed curve returned to its starting level. The revision passed all 12 in both views. The [test](PHASE_C_CONTROLLED_RECOVERY.md) checks the direction and a decline in the size of the departure by the end of the held interval. It does not require complete return or correct timing. Three validation intervals permitted an absolute check and all three passed. None had a matched unchanged control in validation. All four validation events improved.

For example, on `train_03` the input changes between \(t=59\) and \(t=60\) and remains high through \(t=600\). The largest observed drop occurs at \(t=60\). The refitted equation predicted the largest drop at the **end**. Its unchanged control (`train_05`) also fell by .04728, leaving a misleadingly small difference of .00051 between the two curves at the end.

| Activity on this training event | At \(t=59\) | Time of largest departure | Signed departure | Value at \(t=600\) |
|---|---:|---:|---:|---:|
| Observed | .32681 | 60 | −.06488 | .32681 |
| Additional fitting | .36925 | 600 | −.04678 | .32247 |
| Revised equation | .34337 | 60 | −.06264 | .34484 |

At a sustained input, \(h'(A)A'=0.6542343-1.897148A\), giving one attracting level, .34484 in measured units. The measured initial level was .32681. Exact adaptation to the same long-run level and exact preservation of a measured starting level are different claims. Orion's [stationary control](PHASE_C_STATIONARY_CONTROL.md) imposed the measured level directly. All seven comparable fits worsened, including .047930 to .062442 for the primary ordinary fit. Both choices still passed all 12 qualitative checks.

In a subsequent [training-only check](PHASE_C_BALANCE_SCREEN_RESULTS.md), fitting every one of the 72 available forms with two starts under each equilibrium rule lowered the best training errors to .047266 and .061936. Removing the diversity quota would have found these minima with the original three slots. The proposed score separating constant and changing inputs did less well. One eligible system provides too little evidence to change the rule. None of those extra fits changed a submitted forecast.

## What was automatic?

1. **Interpretation.** Qwen3.8-27B received one public statement and channel aliases at a time, voting at three seeds. Typed fields and citations were validated. The process pass produced 66 responses including the authored controls. A later 138-call experiment asked what would contradict the text if omitted. It could change an audit label only. No simulator equation, review annotation or validation score was supplied to the constructor.
2. **Construction.** The algorithm applied the same typed operations, constraints and training ranking rule across all nine packets. Removing system and channel labels after binding the roles left the nominations, starts and training comparisons unchanged. Seven systems had a possible trigger. Six got new fitting attempts. One had no admissible new edit. From 267 enumerated proposals, 59 were duplicates and ten invalid, leaving 198 for shortlisting. Fifty-two new structures received two starts each. Ten also received the additional contrast objective with both starts.
3. **Work.** Each arm retained the previous pool and received 124 additional attempts, failed starts included. Each attempt had a cap of 108 sensitivity evaluations. Refit used 7,449 evaluations and yielded 113 eligible starts. Revision used 7,194 and yielded 98. The revision also paid for 4,608 stock and 1,600 observation screening regressions. These are equal attempt limits with unequal work and no wall-time claim.
4. **Evidence.** The [order bound](PHASE_C_PROCESS_EVIDENCE_METHOD.md) yielded 44 positive lower bounds on training NMSE for assessed pool entries. None exceeded its corresponding fitted error. For respiration the bounds were .02665 and .31748 for the two directions of monotone response. They apply to the sign-certified classes only. The bound prioritized search without deciding physical truth.
5. **Selection.** Use the common training NMSE scale, a band of \(\max(10^{-4},0.05\,\mathrm{NMSE}_{\min})\) above the best loss, then scientific support and simplicity inside the band. The algorithms do not use system names, supplied reference equations or hand-selected trajectory pairs. The vocabulary, caps, shared-start checks and comparison questions were developed by people on familiar tasks. The masking experiment starts after language interpretation.

## How far can the interpretation be trusted?

Against the separate AI reading, the first question got 41/50 statement–property judgments correct on the public tasks. The [omission question](PHASE_C_PROCESS_ENTAILMENT_PLAN.md) got 45/50, with two false positives, one false negative and two abstentions. It lost a true upstream requirement in incubation. The formal exclusive path remained protected. On two small authored sets, performance went from 9/12 to 9/12 and from 11/12 to 9/12. These are checks of property presence, even if attached to the wrong variable. A conditional replay on the same equations leaves eight of nine consistent when optional hypotheses are set aside. It cannot replace the strict result or establish calibrated confidence.

[Six mathematical controls](PHASE_C_PROCESS_CONTROLS.md) check the numerical method with typed requirements already supplied. Across three additional schedules per system, all three examples within the supplied families improved. Outside the families, the accumulation control tied (.01895), the shared-loss example worsened (.0000352 to .0000639), and the compensation example improved (.31229 to .00214). These authored controls do not measure language transfer.

**Recommendation for the manuscript.** Use the matched forecast result, show both the successful respiration mechanism and the junction overinterpretation, and report the limited evidence for exact recovery. An LLM suggestion can contribute a successful scientific hypothesis even when its status as an obligation is questionable. Preserve that distinction explicitly in the graph and in the report.
