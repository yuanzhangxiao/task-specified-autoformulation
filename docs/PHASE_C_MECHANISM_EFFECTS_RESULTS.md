# When does a pathway have the requested effect?

27 December 2026 · [Design](PHASE_C_MECHANISM_EFFECTS_PLAN.md) · [Supplement](PHASE_C_MECHANISM_EFFECTS_EXTENSION.md) · [Theory](PHASE_C_MECHANISM_EFFECTS_THEORY.md) · [Reproduction](PHASE_C_MECHANISM_EFFECTS_REPLAY.md)

**A path, the contribution of the hidden subsystem to a rate, and the observed change of a level answer three different scientific questions.** The new calculation distinguishes them. On controlled linear problems it also identifies cancellation and delayed responses that the earlier single-link and two-link calculations missed.

This is a diagnostic of **fixed fitted equations**. The experiment left the nine selections, grades and forecasts in the [previous study](PHASE_C_MECHANISM_SCOPE_RESULTS.md) intact. It used only training schedules and the previously deployed equations. It measured neither a gain in forecast accuracy nor an increase in the number of scientific endorsements.

## What did the extra calculation reveal?

In each fitted model we raised one input slightly after preparation, retaining the original time variation. We asked how the hidden states affect a measured rate if all measured paths stay at their reference values, and how the output level responds if the whole system moves. We also raised measured states when probing their feedback. Quantities below are derivatives per unit increase in scaled coordinates. Time in examples is the original elapsed time. Equations below show rounded coefficients.

### A positive internal effect can coexist with a lower level

The selected glycolysis model `r29+` uses the measured ADP level \(y\), an internal pool \(z\) and supplied input \(u\). It has
\[
 v=4.01545\,\frac{y^2}{1.21454^2+y^2}z,\quad
 y'=0.61112-3.86842y+v,\quad
 z'=2.93176u-0.21331z-v .
\]

Holding the ADP trajectory fixed, increased supply can only raise the hidden contribution to its rate. This follows from the nonnegative loading and the scalar linear equation for the change of the pool. The contribution was positive on all 16 training schedules. With **both** states free, the ADP level response reversed direction within 8 schedules. At time 28.8 on `train_13` the controlled contribution to the rate was \(+2.896\) while the free level response was \(-1.852\). These have different units. A requirement that the input contribute through an evolving pool would give no reason to demand that ADP be higher at every time.

### An opposing effect can arrive through the measured state

The Josephson junction model `extend-04-0` uses voltage \(y\), an internal phase coordinate \(z\) and bias current \(u\).
\[
 y'=-0.64y + 2\sin(z/6.272119)+1.2u,\qquad z'=-3.136059y .
\]

The earlier reading asked for a negative input-to-phase-to-voltage route. There is no direct input in the phase equation. Changing current while clamping voltage therefore has zero effect on phase. When voltage can move, it changes phase, which acts back on voltage. On `train_09` at time 4.8 the voltage responses in like units were
\[
 \underbrace{+1.788}_{\text{phase motion blocked}}
 +\underbrace{(-2.178)}_{\text{through phase}}
 \simeq \underbrace{-0.390}_{\text{whole system}}.
\]
Phase motion opposed the blocked response on all 16 schedules within numerical resolution. This supports the requested restoring effect on the sampled trajectories. A direct current-to-phase term would be an additional assumption.

### A structural prohibition still matters

In the incubation example `j03+`, let \(y\) denote the infectious fraction, \(u\) the contact level and \(z_1,z_2\) the two internal coordinates.
\[
 v=0.18930\,u y z_1,\qquad z_1'=-v,\quad
 z_2'=v-1.175z_2,\quad y'=1.175z_2-0.75y .
\]
The inflow enters \(z_2\) before reaching \(y\). The immediate internal return from contact is positive. With \(y\) clamped, the contribution to \(y'\) has both signs within 7 of 16 schedules as the supply in \(z_1\) falls. The free level response has both signs within 15. The competing `q1063-0` instead has \(y'=0.65358\,uyz_1-0.41099y\). Its active direct bypass violates **only after an incubation stage**. A favorable total response cannot make that connection disappear.

### The sign of a hidden coefficient depends on its definition

For the left percept in the selected binocular rivalry model `j16+`, the two relevant partial derivatives are \(+0.04474473\) from the internal coordinate to the measured rate and \(-2.385855\) in the reverse direction. Their product is negative. The controlled hidden contribution is
\[
 -2.385855\big(1-\exp(-0.04474473s)\big)
\]
at scaled duration \(s\). Replacing the internal coordinate by its negative reverses both links and leaves the expression unchanged. The right percept has the same qualitative guarantee. In the alternative `j18+` the **left** internal contribution was weakly reinforcing on all 16 schedules, peaking at \(4.45\times10^{-5}\). This is numerical evidence, and the tiny magnitude is important. The direct damping in that equation still makes the combined rate change negative.

### Compensation and return to baseline differ

The selected chemotaxis model `extend-05-0` has an algebraic observation \(y\), so a change through the hidden state changes its **level**. It counteracts the immediate response on every training schedule. For constant input the equation \(z'=0.6542343-1.897148y\) with an increasing observation function gives an attracting output of 0.344839 in original units. The observed initial level is 0.326813. Movement toward the starting level and exact restoration are different requirements.

## What was tested across the nine systems?

Every selected fit used the same procedure and all 16 training schedules. The largest roster counts a fitted equation separately for each parameter realization. It contains 857 coupled fits, 7 algebraic readouts and 9 inherited parents. Eligibility permits poor fits. In fact the median training NMSE was 0.11633 and the largest exceeded \(10^8\). The evidence about the selected models is separate.

| Development system | Selected fit | Training NMSE | Earlier endorsement | Fits | Structures¹ | Reviewed fits | Reversals² |
|---|---|---:|:---:|---:|---:|---:|---:|
| Glycolysis | `r29+` | 0.002570 | Yes | 80 | 21 | 2 | 8/16 |
| Iodide reaction | `extend-00-1` | 9.19e−17 | Yes | 116 | 29 | 3 | 4/16 |
| Josephson junction | `extend-04-0` | 2.50e−17 | Withheld | 113 | 30 | 3 | 16/16 |
| Respiration | `extend-00-1` | 0.04028 | Yes | 112 | 28 | 3 | 6/16 |
| Trimolecular reaction | `j15` | 2.72e−15 | Withheld | 117 | 31 | 3 | 0/16 |
| Pumped laser | `j18` | 3.65e−16 | Yes | 71 | 19 | 2 | 0/16 |
| Binocular rivalry | `j16+` | 0.001929 | Withheld | 69 | 21 | 2 | 0/64 |
| Incubation | `j03+` | 3.42e−18 | Withheld | 70 | 23 | 3 | 15/16 |
| Chemotaxis | `extend-05-0` | 0.04793 | Withheld | 125 | 28 | 3 | 14/16 |

¹ Distinct recorded structure identifiers within each system. Different realizations can be observationally equivalent. ² Input, target and schedule combinations in the selected fit with a freely evolving level response of both signs. A reversal alone does not indicate an error.

The earlier automatic procedure endorsed 4 of the 9 selections. In a separate blinded reading Orion judged the requested mechanism represented in all 9 selections. Across the deliberately contrasting 24 cases the judgments were 14 represented, 8 conflicting and 2 unresolved. This was an independent AI reading, subject to human scientific review. We did not use these judgments to construct, score or promote a model.

### How to interpret each selected equation

The questions below are explanatory examples chosen after the calculation. The method evaluated every source–target combination it could define. It received no list of favored channels.

| System | Question about the fitted equation | What the calculation establishes |
|---|---|---|
| Glycolysis | Can higher supply contribute through the internal pool? | The controlled internal rate effect is nonnegative by construction of the sign bound and active on the sampled grid. The measured level need not always be higher. |
| Iodide reaction | Does raising iodide induce an internal contribution that reduces its rate? | Negative across the sampled grid. The all-time sign test is inconclusive. The chemical identity of the pool is a separate hypothesis. |
| Josephson junction | Does phase motion oppose the voltage response to current? | Yes on the sampled grid. A separate direct input into phase is unnecessary for this effect. |
| Respiration | Does consumption simultaneously draw down two quantities? | The same fitted term enters both rates with a minus sign. The internal contribution following increased nutrient is negative on the grid. The sign alone could not establish shared consumption. |
| Trimolecular reaction | Does increased supply reach the measured rate through an internal pool? | Nonnegative bound and positive on the grid. Integrating the measured state into an extra accumulator would be a further modeling choice. |
| Pumped laser | Does the evolving internal population contribute positive gain? | The controlled effect from pump through the hidden state is nonnegative, with activity on the grid. This does not identify the microscopic population. |
| Binocular rivalry | Does sustained perception weaken itself through an internal route? | Both self-effects are provably negative for positive duration. Direct mutual inhibition is also present. |
| Incubation | Is there an active bypass? | The specified path goes through the intermediate state. The graph excludes a direct bypass and the blocked response is identically zero. Changes of sign later are compatible with this structure. |
| Chemotaxis | Does internal motion compensate the immediate input effect? | The opposing product is nonpositive and active on the grid. The attracting output differs from the starting value. |

### Roster results

- Of **2,153** source–target combinations, **674** had a positive immediate internal return on the training grid. In **56**, the sustained internal contribution later had both signs within a schedule. These 56 came from 29 fits of 11 structures. **54 came from the incubation system**. The other two came from the junction and chemotaxis. It would be misleading to treat them as 56 independent discoveries.
- Of **1,080** external-input combinations, **636** had a sustained internal contribution of one active sign. Of those, **141** had a free level response of both signs across the grid. They occurred in eight systems. This contrast includes algebraic observations. It compares controlled and free interventions.
- Earlier graph checks marked 346 negative-loop proposals consistent. With the measured source held slightly higher, the net internal contribution was negative in 303, mixed in 27 and positive in 9. An independent measured-state intervention was unavailable in 7 algebraic cases. An individual negative path can coexist with an opposing path.
- For 1,174 combinations the hidden impulse calculation had constant coefficients. The proofs gave 449 cancellations, 237 nonnegative and 482 nonpositive kernels and 6 sign changes. For nonlinear cases an invariant domain and the signs of all possible walks can give additional weak bounds.
- Of 2,993 earlier structural or process proposals, 792 remained structural and 7 lacked the corresponding intervention. For 2,194 **additional mathematical questions** the analytic procedure proved 876, ruled out 589, returned only a weak bound for 201 and left 528 open. These counts refer to proposed probes. They are neither grades of public requirements nor statistical statements about nature.

## Independent analytic controls

Orion supplied 48 small linear problems with one to five hidden coordinates. Predictions were sealed before requesting the answers. The panel included equivalent realizations, exact cancellations, delays and reversals. It tests the mathematics under these conditions.

| Decision | Rule | Right | Wrong | Withheld |
|---|---|---:|---:|---:|
| Any internal influence | Reachability | 42 | 6 | 0 |
| Any internal influence | Exact moments | 48 | 0 | 0 |
| Initial sign | Last link | 15 | 6 | 27 |
| Initial sign | Immediate product | 26 | 22 | 0 |
| Initial sign | First nonzero moment | 48 | 0 | 0 |
| Sign over all positive lags | Sign agreement of all walks | 7 | 0 | 41 |
| Sign over all positive lags | Scalar kernel certificates | 43 | 0 | 5 |

Six paths falsely suggested influence because of cancellation. In 22 cases the immediate product vanished despite a delayed effect. The 43 resolved all-lag cases comprise 8 zero, 10 nonnegative, 10 nonpositive and 15 reversing kernels. The five unresolved include both kinds of one-sided sign and a reversal. Reflecting and mixing internal coordinates changed 20 last-link answers. The exact scalar results were unchanged. No claim of universal completeness or statistical accuracy follows.

## Verification and use

**Names and coordinate order.** A post-study regression replaced every channel name by a neutral identifier, then reversed the order within each role. This changed the order in 127 fits with more than one variable in a role. All 2,153 source–target certificates and 1,073 route certificate sets agreed exactly. The 58 sets of sampled effects in the review panel had maximum scaled discrepancy below \(4.08\times10^{-16}\). This test begins with the already bound equations and derivative sign domains. It cannot demonstrate that the earlier language interpreter or constructor transfers to new tasks.

The portable archive represents each fitted equation as a table of scalar operations. Reintegrating these equations outside the original code reproduced all 873 training errors to within \(3.34\times10^{-16}\) after scaling the discrepancy by the larger of one and the original NMSE. The largest absolute discrepancy was \(1.20\times10^{-7}\) or less, on the scale of an extremely poor fit. Differentiating the discrete integration step confirmed all 30 freely evolving input–output responses in the review panel. Its largest scaled difference from integrating the continuous sensitivities was \(2.59\times10^{-14}\) or less.

The first direct perturbation check agreed on 23 of the 24 review cases. One respiration case did not converge under that schedule. A separate three-dose extrapolation confirmed all 24 at the original thresholds, with maximum scaled difference \(6.80\times10^{-8}\) or less. Invertible nonlinear changes of hidden coordinates passed in all 24, with maximum scaled difference below \(5.69\times10^{-8}\).

Four fits initially exceeded the mesh tolerance. Three chemotaxis fits passed the finer comparison. One unselected glycolysis fit (`j03`) still had a scaled discrepancy of \(6.00\times10^{-5}\). The original grid warnings remain in the records. All 1,073 differential input–target combinations received a route partition. In 24 fits subtracting large contributions in ordinary precision failed. Independent propagation of the coupled total agreed with a high-precision sensitivity calculation on all 24, to within \(1.12\times10^{-14}\) on the comparison scale.

**Use the narrowest test entailed by the scientific statement.** Keep explicit wiring, exclusion and shared-process requirements. Test a signed rate, output or adaptation only when the specification calls for it. Report the change imposed, the endpoint, the time range, the magnitude and whether the conclusion is a proof, a numerical observation or unresolved. Unrequested effects can help distinguish explanations. They should never silently veto an otherwise admissible fit.
