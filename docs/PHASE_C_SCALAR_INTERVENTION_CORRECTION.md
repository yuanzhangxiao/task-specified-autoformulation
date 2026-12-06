# Preserving the scalar feed response during revision

**CSTR-hard retained the scalar parent on both training selection panels.** The algorithm tested a feed–jacket interaction and a jacket-only correction. Both preserved the scalar forecast exactly for feed-only interventions from the reference jacket preparation. Neither could reproduce the required fitting-event changes at any of the 18 sampled decay rates. This experiment made 36 fixed-rate trials, opened only public training data, and used no proposer calls. [Forecasts and per-event evidence](../output/scalar-intervention-correction-20261206/cstr-hard/REPORT.html)

## Why the earlier fitting average favored revision

In the [previous experiment](PHASE_C_INTERVENTION_EDIT_SEARCH.md), the representative memory edit was the fitting-qualified model in its family with the lowest mean fitting NMSE. Its mean fell from the scalar's 0.03228 to 0.01636. On the jacket-cooling schedule 010 alone, event NMSE fell from **0.17580 to 0.01577**. That gain contributed 0.02000 to the eight-event mean, more than the final net gain of 0.01591. The feed-cooling event also improved. The other six fitting events and all eight separate selection events had higher errors. Omitting event 010 from the calculation while keeping every forecast fixed gives mean NMSE **0.01177 for the scalar and 0.01644 for the memory edit**. The original comparison included all eight. This explains the aggregate and illustrates the different demands of fitting cooling, oscillating, warming and combined schedules.

## The protected revision

1. Freeze the scalar equation and all its fitted parameters. Enumerate centered squares and products of the declared inputs. Center on median fitting-event initial values. Preserve the scalar response to isolated changes in the input implicated by the [previous fitting-only nomination](PHASE_C_ISOLATED_INPUT_REVISION.md). A centered product with another factor fixed at zero enforces this for an entire event, including between input knots.
2. Use the previous fitting-event test for whether a product can contribute to the unexplained signed temperature difference. Within the eligible focus-input interactions and, separately, non-focus squares, select the term active on the most fitting events. Break ties by name. CSTR supplied three inputs. The two selected terms were \(P=(T_f-350)(T_{jf}-330)\) and \(P=(T_{jf}-330)^2\).
3. Fit the same two gains in both models. With the scalar time derivative \(f\) fixed, use \(\dot T=f(T,u)+aP+z,\ \dot z=-dz+bP,\ z(0)=0\). The observed initial temperature initializes \(T\). The memory can outlast the forcing. When \(P\) vanishes throughout an event both corrections vanish, including for different starting temperatures. Products are evaluated on the continuous piecewise-linear input interpolants.
4. Divide the 36-trial budget equally between the two families, with the same 18 positive decay rates spanning the archived fitting range and including the previous fitting optimum. At fixed decay the forecast is affine in the gains, and both gains can have either sign. Apply the original quiet, turn, endpoint, temperature-range and two signed-difference fitting constraints. For an infeasible linear system, seek a verifiable nonnegative combination of its inequalities that eliminates the unknown gains and gives a contradiction, allowing for numerical tolerance. The certificates cover the tabulated constraints at a single sampled decay rate.
5. On the same eight fitting events and two separate four-event selection panels, use the existing fitting admission and selection rules. Freeze both choices before reporting their confirmation forecasts. A selected improvement must preserve the scalar's previously successful shape checks. The two training panels exchange roles for confirmation and were used in earlier development.

| Family | Active fitting events | Active selection events across both panels | Certified infeasible | Reached selection |
| --- | --- | --- | ---: | ---: |
| Feed–jacket product | 014 | None | 18 / 18 | 0 |
| Jacket square | 010, 012, 014 | 009, 011 | 18 / 18 | 0 |

Both panels retained the scalar, with selection NMSE **0.01731** and **0.00409**. Each of the 36 infeasibility certificates used just three inequalities and included a turn on event 014. For example, at the earlier decay of 1.1371, the feed–jacket model cannot simultaneously attain the required temperature falls from 5.3 to 8.7 and 25.0 to 25.3 on 014 and the required positive weighted difference at 25.7. The other decay rates are open. The registered fitting constraints, sampled input interpolation and frozen scalar are essential to these conclusions. [Model-by-model receipts](../output/scalar-intervention-correction-20261206/cstr-hard/fits)

## A lower bound independent of the functional form

For a required signed difference \(s\sum_j w_j\hat y_j(t)\ge m\), suppose the proposed correction can alter only event \(k\) among the members with nonzero weights. Substitute the frozen forecasts for every other member. Dividing by \(s w_k\) gives a lower or upper bound on \(\hat y_k(t)\), with direction depending on the sign. The distance of the observed \(y_k(t)\) from this permitted half-line bounds its absolute forecast error. The implementation relaxes the margin for fitting tolerance, computes with rational weights and rounds the reported bound outward.

This applies to the feed–jacket product. On event 014 at time 25.7, the measured temperature was **362.025 K**, and the scalar already predicted **364.040 K**. With the other three trajectories in the difference fixed, the required positive difference forces a forecast of at least **364.209 K**. Any correction confined to that mixed event must therefore miss the measurement by **at least 2.184 K** if it satisfies the difference. This statement holds between sampled decay rates and for other functional forms with the same frozen events. It is an accuracy limit on one measurement. The separate three-inequality certificates establish infeasibility for the tested fits. The jacket-square family can change two members and therefore needs a separate feasibility test.

Even a perfect mixed-event correction could reduce the eight-event mean NMSE only to **0.03141**, since it can change just event 014. Its forcing is zero on every separate selection event, so agreement there could only demonstrate preservation. On 014 the jacket and feed change in lockstep. A distinct feed–jacket interaction and a scaled feed-temperature square cannot be distinguished from that event alone.

The next informative revision would preserve the verified feed-only response while allowing jacket-only and mixed-event errors to be corrected independently. A fitting-only policy can identify candidate changes whose forecast columns vanish on the protected interventions and test their remaining freedom against both pointwise errors and the signed contrast before spending additional fits.

## Reproduction

From the project root with the archived fitting inputs, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
result=output/scalar-intervention-correction-20261206/cstr-hard
args=(--root "$result" --public "$packet"
      --reference output/isolated-input-revision-20261205/cstr-hard
      --history output/witness-nonlinear-training-v1/cstr-hard
      --source output/witness-memory-paths-20261205/cstr-hard)
.venv/bin/python -m scripts.run_scalar_intervention_correction "${args[@]}"
.venv/bin/python -m scripts.run_scalar_intervention_correction "${args[@]}" --replay
.venv/bin/python -m scripts.report_scalar_intervention_correction --root "$result" --public "$packet" --previous output/intervention-edit-search-20261206/cstr-hard
```
