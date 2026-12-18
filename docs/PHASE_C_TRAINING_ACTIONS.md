# When to change a model, recover a fit or ask for data

December 17, 2026 · [Decision report](../output/training-actions-20261217/REPORT.html) · [Previous forecast comparison](PHASE_C_RESPONSE_REHEARSAL.md) · [Orion’s guarded fitting](PHASE_C_GUARDED_TRAINING.md)

## What the pipeline does

The guarded training command records a `disposition` in each sealed `decision.json`. It gives a next action for the training set and separate findings for every candidate. The final action spends no extra search calls. Only strict selection exports a model. The action never changes a public requirement, authorizes a new fitting budget or opens validation or test data.

| Evidence | What follows | Action |
|---|---|---|
| Interpreted clauses contradict one another or force outcomes inconsistent with the measurements under the stated assumptions | The interpretation or its premises require review. | Stop. Return the conflict and preserve the original clauses. Check preparation, measurement precision and interpretation. |
| A required input is constant or unexcited, or its only exposure lacks a matched control | This training set cannot supply a comparison required by the policy. | Stop before construction. Identify the input and request the missing exposure or matched control. A response too small for the measurement threshold can also trigger this decision during fit evaluation. |
| An equation family forces mean training NMSE above the limit for **every** allowed parameter vector | No optimizer can reach the specified accuracy in this family under those assumptions. | Skip the fit and retry. Use the witness to propose a different dependency, initializer or equation within the contract. If no such candidate survives, abstain. |
| No reliable replay, inconsistent numerical solutions or unresolved sensitivity | The search has yet to settle this fit. The equations could still be inadequate. | Use the existing bounded numerical recovery. If that fails, keep the equations for a numerical follow-up and withhold a forecast. A diagnostic revision can be examined but must independently pass admission. |
| Numerical checks pass and a discrepancy remains | Evidence against this fitted solution. A better vector could exist. | Compare a bounded revision with another fit of the unchanged equations, preserving previously satisfactory behavior. Keep a repeated extremum error separate for explicit tolerance review. |
| A candidate passes admission | Its forecast can be assessed under the specified policy. | Lock it before any scoring. Preserve warnings and the findings on unsuccessful candidates. |

A public pathway failure calls for structural repair. It cannot by itself demonstrate that the data contradict the equations. A weak parameter sensitivity can coexist with reliable forecasts. Missing support is judged against the actual comparison required by the protocol. An untested input effect remains open.

The decision order protects against mixed evidence. A contradiction in the interpreted contract goes to review first. An unavailable mandatory comparison blocks a forecast. Otherwise retain an eligible winner. Only label the **examined set** incompatible if every candidate has a pooled exclusion. With no winner, review a numerically settled parent's recurring feature error within the mean limit, then prioritize unsettled fits over empirical revision requests. These priorities are an explicit operating policy. There is no claim of an optimal ordering. Feature review by itself never relaxes admission. The [warning experiment](PHASE_C_FORECAST_ACCEPTANCE.md) checks the remaining safeguards separately.

## The scope of a proof

For each training event and target, average squared errors after the initial time using the target's training variance for normalization. Average equally over targets and events. The current experimental ceiling is 0.10. A local witness uses a separate point tolerance of 0.01 training standard deviations. Neither threshold is a universal scientific constant.

The existing [structural analysis](../src/autoformalism/research/structural_error.py) bounds the family of predicted trajectories at observed times. If the predictions must satisfy \(w^T\hat y=0\), then

\[
\max_i |y_i-\hat y_i| \ge |w^T y| / \lVert w\rVert_1 .
\]

This establishes a local discrepancy. The pooled bound uses distances to the allowed subspaces on disjoint blocks. Summing overlapping witnesses would double-count errors. A lower bound below the limit leaves feasibility open, even when the current fit is poor. The guarded fitter now enforces the strict pooled inequality before optimization, including on retries. Unsupported parts contribute no positive evidence.

For the separate input-omission controls we assume deterministic evolution, equal preparation for identical initial observations, and the same interpolation of supplied histories. Group trajectories with identical retained histories through each sample. Once histories diverge the events cannot rejoin the same group. If an omitted input has no influence, one common prediction must serve the group. The smallest possible sum of squared errors is \(\sum_{i\in G}(y_i-\bar y_G)^2\). Sum once per disjoint group, sample and target using the fitting weights. Unmatched events remain in the denominator. This bound is conditional on those inputs and initialization rules. It leaves direct and mediated effects indistinguishable. Independently inferred hidden initials or unmeasured forcing can invalidate the equality premise.

## Evidence from public training data

The original rehearsal had one full fit and four fits on subsets per task. Subsets and full fits overlap. The guarded replay covers a subset of the same tasks under a later implementation. The counts describe decisions. They cannot estimate classification accuracy on new tasks. We verified public training inputs, policy and implementation identities, both fit records, the chosen numerical evidence and the selected export. We did not refit the archived decisions.

| Original strict policy | Selected | Feature review | Numerical recovery | Insufficient data | All examined families excluded |
|---|---:|---:|---:|---:|---:|
| Coupled basins | 5 | 0 | 0 | 0 | 0 |
| CSTR-easy | 5 | 0 | 0 | 0 | 0 |
| CSTR-hard | 1 | 4 | 0 | 0 | 0 |
| T2-easy | 0 | 0 | 3 | 2 | 0 |
| T2-hard | 0 | 0 | 3 | 2 | 0 |
| Total | **11** | **4** | **6** | **4** | **0** |

All eight parents in the four CSTR-hard reviews [passed the remaining checks](../output/training-actions-20261217/warning-review.json) when replayed under the previous warning policy. This leaves the strict decisions unchanged.

On the 16 guarded decisions, both basin and CSTR-easy passed all five decisions each. The two full T2 fits remain numerically unresolved. In each T2 variant, one training subset omitted the only nonzero administration and another omitted its matched control. The earlier runs spent 17,717 optimizer search calls on these four subsets. Orion's guarded implementation already avoided those calls. This update records the missing comparison and next action explicitly. The 16 decisions exclude CSTR-hard and two other subsets of each T2 task.

**T2-easy.** The guarded parent fits reached training NMSE 0.012094 and 0.012091. The fits lacked independent agreement. In the full training set, train_015 has a matched input schedule in train_003, but supplied EGP and Gt also change. The contrast is useful for assessing a prediction. It cannot isolate an independent direct effect of administration. Preserve the rare-response and meal checks during further fitting.

**T2-hard.** For the guarded parents, the equations force equal insulin at minute 8 in train_000 and train_011. The observations are 25.59 and 48.43 pmol/L. One absolute error must reach at least 11.42 pmol/L up to rounding. The pooled lower bound is 0.007453. The best recorded guarded parent loss is 0.12449. The 0.10 threshold lies between them. A local scientific requirement may exclude the family even while the mean criterion remains unresolved.

**Input omissions.** The 12 hypothetical controls are separate from the searched candidates. Total omission forces mean error above 0.10 in four cases.

| Task | Input whose influence was removed | Mean NMSE lower bound, rounded |
|---|---|---:|
| CSTR-hard | Feed concentration | 0.34967 |
| CSTR-hard | Feed temperature | 0.18215 |
| CSTR-hard | Jacket feed temperature | 0.42456 |
| T2-hard | Meal rate | 0.54183 |

Conversely, removing administered insulin from T2-hard forces at least one insulin error of about 8.0 pmol/L at minute 44 on train_003 and train_015. The resulting pooled lower bound is just 0.0000184. A mandatory response check still matters. The small bound alone says nothing about the existence of an adequate alternative model.

## Consequence for the next experiment

Retain the two T2-easy solutions to the same combined response family as diagnostic starting points. Orion’s [protected continuation](../work/agent-comms/2026-12-17-orion-guarded-training.md) recovered the administration waveform closely while violating meal-response checks. Keep the intervention and meal checks active together. Enforce a parameter sign only where both the public requirement and the expression justify that restriction. Reassess the total predicted effect separately. Change equations if a proof applies or a reliable constrained fit still shows the repeated discrepancy. Keep the remaining cases unresolved.

## Controlled checks

With the same linear equation \(\dot y=ad+bu+cv\) and three synthetic trajectories we exercised all three actions.

- Give the input three equally spaced amplitudes. The corresponding terminal predictions must have zero second difference. Observations 7.0, 15.1 and 7.2 violate the relation. One error must reach about four units, and the pooled lower bound is 0.48065. The guarded run spent zero fitting calls.
- On data generated by the linear equation, six calls per start left the fit unresolved at NMSE 0.65445. With 90 calls available per start the same equation matched to numerical precision. This control demonstrates how premature structural rejection can fail.
- Remove the only nonzero exposure on the solvable data. The same protocol requests an exposure and spends zero calls.

Fresh smoke runs selected models on all training events for the coupled basins and CSTR-easy. T2-easy with its only nonzero administration omitted requested evidence before construction. The controller replayed all three decisions exactly.

## Reproduction

For new runs, use the same checkout for construction and verification. Use a new output directory when the implementation changes.

```bash
export PYTHONPATH=src:.
r=output/training-action-example
python -m scripts.run_integrated_training --guarded --task basin --root "$r/run"
python -m scripts.audit_training_actions --source "$r/run" --root "$r/audit" --controls
python -m scripts.report_training_actions --out "$r/REPORT.html" "$r/audit"
```

For the recorded study use the original implementations with only the three read-only audit modules added. Run from the repository root in the project environment. Keep the original training directories intact.

```bash
set -e
r="$PWD/output/training-actions-20261217"
replay_training_decisions() {
    pack="$r/$1"
    mkdir -p "$pack"
    git archive "$1" src scripts | tar -xf - -C "$pack"
    cp scripts/{training_actions,audit_training_actions,omission_bound}.py "$pack/scripts/"
    PYTHONPATH="$pack/src:$pack" python -P -m scripts.audit_training_actions \
        --source "$2" --root "$r/$3" --controls
}
replay_training_decisions 315b38a0 output/joint-training-20261217 original-verified
replay_training_decisions 9bd25ca5 output/orion-guarded-training-20261217 guarded-verified
PYTHONPATH=src:. python -m scripts.report_training_actions --out "$r/REPORT.html" \
    "$r/original-verified" "$r/guarded-verified"
```

[Original decisions](../output/training-actions-20261217/original-verified/summary.json) · [Guarded decisions](../output/training-actions-20261217/guarded-verified/summary.json) · [Fresh runs](../output/training-actions-20261217/smoke-replay/summary.json) · [Regression tests](../tests/test_training_actions.py)
