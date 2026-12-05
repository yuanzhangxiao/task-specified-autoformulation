# When should the constructor try memory?

The minimum-cost search in the preceding CSTR-hard experiment was automatic within a supplied equation grammar and fitting budget. Code generated the initial equation from public training data, enumerated changes and their costs, fitted candidates, and selected every tied minimum meeting the training criterion. An exhaustive control independently reproduced the answer. The family, edit prices, numerical budgets and meaning of an adequate forecast were investigator choices. Reviewing an earlier training plot prompted the question about memory. The following experiment makes that decision executable on a public task with no supplied trajectory ID, parent equation, memory driver, latent initial value or parameter vector.

## Decision rule

1. Check the public contract. This implementation supports one observed target, one to three declared exogenous inputs, continuous piecewise-linear forcing, noiseless observations, a declared shared hidden preparation, and sixteen training events. Missing units allow levels and increments. A same-unit difference requires two positively identified, matching units. Unknown preparation semantics produce an explicit unsupported result.
2. Sort whole training events by ID. Use eight for fitting, four for selection and four for confirmation. Seal the implementation and input hashes, cost policy, feature thresholds and fitting budgets. Reconstruct the initial scalar equation, then all least-cost scalar endpoints meeting the original selection criterion through edit radius four. Keep each distinct fitted starting vector.
3. Detect evidence for memory using fitting events. On every maximal interval with all supplied inputs constant, find the largest rise and the largest fall between ordered samples of the target. Let their positive magnitudes be $R$ and $D$. With a unique autonomous scalar solution, one sign of change must persist throughout the hold. An increasing forecast must miss a sample by at least $D/2$ and a decreasing one by at least $R/2$. Register the interval if $\min(R,D)/2$ exceeds half the pre-existing absolute shape floor, or $0.05$ fitting-target standard deviations. Two running extrema suffice, so once input holds are identified the computation is linear in sample count.
4. When there is a material turn and an adequate scalar starting equation, fit one extension for **each public input** $u$. Add $z$ to the target derivative and use $\dot z=g(u-\bar u_F)-\lambda z$ with $\lambda>0$. Fit $g,\lambda,z(0)$ and the scalar coefficients on the fitting events. Each input mean is fixed on those events and each initial $z(0)$ is shared across events. Use the same extension on the original equation as a control. At every starting vector include the unchanged vector and an equal-budget scalar refit. For $p$ inputs and $s$ distinct starts this gives $s(p+2)$ endpoints, including $s(p+1)$ optimizer runs of up to 30 evaluations apiece. A lag carries the previously registered cost of four. Expanding the cost-three scalar therefore tests selected cost-seven equations.
5. To promote a model require both signed changes on **every** material hold, all applicable selection shapes and mean event NMSE at most 0.10 on fitting and selection separately. Prefer a strict candidate passing every fitting shape. Otherwise require at least one repaired fitting or selection shape with every previously passing check preserved. Strict candidates minimize cost, then summed panel NMSE, then ID. Protected improvements first maximize the number of repairs, then use the same ordering. The original equation is a control unless it is itself a certified scalar minimum.
6. If no upgrade qualifies, retain the eligible scalar and record its unresolved errors. When no scalar starting model qualifies, abstain. Seal the choice before scoring confirmation. Replay all forecasts using each observed target initial value and permitted inputs. Preserve the literal public mechanism requirements and their unresolved status in the result.

The proof in step 3 applies to a scalar measured state with time-invariant unique dynamics, complete constant forcing and exact observations. It also applies to an affine change of coordinates from input increments while the inputs are fixed. A sound rejection for noisy observations would need measurement-error bounds. The witness motivates state augmentation but cannot identify a physical hidden state or its forcing signal. The minimum cost guarantee applies only to the upstream scalar search over its registered fitted endpoints. The extension tests all allowed drivers at those parents. Other cost-seven structures, decay laws and parameter vectors remain possible.

## Training results

CSTR-hard had 13 qualifying input holds of at least three samples. Two on the same fitting event exceeded the materiality threshold of **0.31120 K**. The larger bound was **0.33567 K**. Temperature rose from **365.435 K** at time 5.0 to **366.106 K** at 5.3, then fell to **362.157 K** at 8.7. Across the two starting equations and three public inputs, none of the six fitted lag models reproduced both directions on either material hold.

The table compares the memory extensions of the minimum-cost scalar. Counts report passed applicable shape checks. The runtime chose the fallback before scoring confirmation.

| Starting equation or memory driver | Fitting NMSE | Selection checks | Selection NMSE | Confirmation checks | Confirmation NMSE |
|---|---:|---:|---:|---:|---:|
| Retained scalar | 0.03228 | 24/24 | 0.01731 | 26/26 | 0.00409 |
| Feed concentration | 0.02371 | 13/24 | 0.04520 | 18/26 | 0.01069 |
| Feed temperature | 0.02450 | 18/24 | 0.03005 | 22/26 | 0.00892 |
| Jacket-feed temperature | 0.01035 | 13/24 | 0.08987 | 19/26 | 0.01041 |

Feed-temperature memory from the minimum-cost equation was the prespecified diagnostic example with the lowest sum of fitting and selection NMSE among these three lags. It predicted a **0.358 K fall** where the observed temperature **rose 0.671 K**. The scalar fallback still missed 10 of 45 fitting-event shapes. Assigning a physical meaning to an anonymous fitted lag would also require separate evidence for feed transport, reaction heat and jacket exchange. [All ten endpoints and trajectories](../output/automatic-memory-training-v1/cstr-hard/REPORT.html)

The same code and policy found seven material holds among 15 on the public alien-device hard task. No scalar parent met the selection criterion. The algorithm abstained before fitting memory. This reveals a scope limit whenever the hidden state is necessary to obtain even the first adequate forecast. It leaves the utility of memory on that task open. [Alien-device report](../output/automatic-memory-training-v1/alien-hard/REPORT.html)

## What is ready to freeze?

This is a reproducible revision **module**. The public packet determines the driver names, event witnesses, parents and fits. Runs are checkpointed. An independent replay verifies scalar and memory forecasts using only input schedules and the initial target value, reproduces the training decision, and compares the resulting errors with the sealed receipts. A synthetic counterfactual that changes every future confirmation target leaves all fitted vectors and the choice identical. Development on familiar CSTR training data influenced the fixed family and trigger. Neither official validation nor test outcomes enter this experiment.

Two research decisions remain. A direction-aware feasibility fit could distinguish failure of the local least-squares endpoints from failure of the lag family, using exactly the signed pairs already returned by the detector. A separate expansion rule is needed for tasks with clear training contradictions and no adequate scalar starting equation. Each would be a new policy to register and test. Full-pipeline qualification also requires coupled multi-target operation, scientific role validation, and an independently frozen evaluation procedure. [Algorithm 9](../output/automatic-memory-training-v1/review/PHASE_C_PIPELINE_FREEZE_REVIEW.pdf)

The [matched constrained fitting experiment](PHASE_C_TURN_CONSTRAINED_MEMORY.md) implements the direction-aware fit and evaluates both turns with the previous promotion criteria.

## Reproduce

Run from the project checkout. Change the public packet and use a separate output directory for the alien-device run.

```bash
public=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
root=output/automatic-memory-training-v1/cstr-hard
.venv/bin/python -m scripts.run_automatic_memory --public "$public" --root "$root" --report
.venv/bin/python -m scripts.replay_automatic_memory --public "$public" --root "$root"
```

[Cold parent search](../scripts/memory_scalar_parents.py) · [Training witness](../src/autoformalism/research/constant_input_turns.py) · [Driver enumeration](../src/autoformalism/research/automatic_memory_repair.py) · [Selection rules](../src/autoformalism/research/memory_forecast_selection.py)
