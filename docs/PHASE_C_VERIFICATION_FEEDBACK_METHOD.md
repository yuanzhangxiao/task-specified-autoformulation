# From a failed requirement to an equation change

The question is whether a model can be revised to meet its stated obligations without sacrificing the trajectory fit. The input to this stage is a public training packet, a formal reading supplied separately, and one or more numerical fits. The result contains a forecast, a supported alternative when available, and the evidence for every unresolved or conflicting claim. A forecast may carry a warning.

The [plan](PHASE_C_VERIFICATION_FEEDBACK_PLAN.md) fixes the comparisons. The [follow-up](PHASE_C_VERIFICATION_FEEDBACK_FOLLOWUP.md) separately registers a revision to the allocation rule after seeing a failure on training data. See also the [language](PHASE_C_FLOW_VERIFIER_LANGUAGE.md).

## From evidence to action

A **conflict** requires contrary evidence about the particular fitted realization. An **unresolved** finding means the checker lacks a sufficient witness either way. A missing scientific interpretation is recorded independently of both. The algorithm does not change the meaning or priority of the statement to turn it into a pass.

| Evidence | Example | Action |
|---|---|---|
| A binding check passes | Two signed legs use the same active intermediate | Protect this finding through every edit |
| A structural impossibility | There is no ordered route through a required measured participant | Try supplying the missing leg, joining both legs, or constructing a replacement |
| A counterexample | A confirmed material transfer bypasses a required stage | Try routing production through a stage and check all possible entries again |
| A witness has yet to be found | Two losses have separate rates | Try a common rate with two sinks, then refit and check for joint activity |
| The model misses a measured return | Some response directions are wrong or indeterminate | Try ordinary opposing feedback, accumulation, a changed readout or a smaller model |
| The model reproduces every observed return, but the intervention calculation disagrees numerically | One actor has numerical uncertainty as its only obstruction | Repeat the full intervention test for that actor at fixed parameters with two solvers |
| Measurements, variation, causal contrast or proof are absent | A prohibited pathway was not seen in the available runs | Seek evidence or retain uncertainty. Failure to see an effect alone cannot establish its absence |
| A physical interpretation remains unexpressed | The hidden stock is required to represent a particular substance | Keep the limitation visible even when all executable checks pass |
| Optional hypothesis | An intermediate is allowed on a path that can be direct | Report separately. It cannot buy a slot, block a forecast or bestow endorsement |

Only the binding predicates of the formal reading drive equation nominations. The existing active-path admission rules remain in force. Quantitative limits supplied by a user are checked and protected. The present generator does not derive a new operator from a peak tolerance alone. Numerical rechecks apply specifically to matched returns with complete measurements and a single actor able to account for the full set. Both integrators must agree and both must support the intervention with the discrepancy margin. This is numerical evidence at the sampled conditions, not a proof for every input.

## One bounded construction loop

1. Recompute the training trajectory, active graph, signed process evidence and binding findings. Select the initial forecast using the existing near-minimum rule. Return early when no binding finding calls for construction.
2. On the selected model, build a common menu from editable participants, incidences, stock constraints, supplies, single cuts, sign changes, transformations, reductions and alternatives composed from the public roles. A candidate can keep all other equations fixed or replace a larger part of the model. Include response and common-rate regressions only for compatible properties. No source name, system identity or private simulator law selects an operator.
3. Reject malformed graphs and aliases under permutation of hidden labels and commutative factors. Apply the earlier ordering screen. Estimate which obligations each graph could satisfy and the distance to the starting graph. These estimates guide ranking only. The fitted process test still decides whether, for example, a bypass exists.
4. In two rounds, nominate five structures with two starting vectors each. Fit complete trajectories on all available training events with the same bounds and numerical qualification. Count every start, including failures and exact cache hits. If the menu runs out, use explicitly marked refits. Every start has a maximum of 108 objective calls including any short-window warm start. At most two distinct fitted endpoints receive the more expensive eligibility audit. Only the first eligible endpoint can be selected.
5. Re-evaluate each eligible child from its fitted equations. Retain it only if both the root and its immediate predecessor are protected. A scientific failure that becomes unresolved is partial progress. Only an affirmative witness counts as passing.
6. Retain the starting pool, add only protective descendants of the selected parent, recompute the global band, and select the forecast. Return the best supported alternative under the original scientific selection rule separately. Preserve unmet semantic requirements. Other diagnostic fits never vote.

The comparable starts use an equal *ceiling*. The number of parameters, objective calls, inexpensive screening work, and number of integration steps can differ. The fitter uses external signals and observed initial conditions, sharing the fitted hidden initialization across trajectories. It does not use a future measured target as a predictor.

### How the four fitting policies differ

* **Same equations** retains every term. It includes a restart from the fitted parent, ordinary initializations and deterministic Halton perturbations.
* **Fixed edits** ranks the common menu once. It has the requirements, parent and structural evidence. It has no parent or child grades for ranking. Everyone shares the trigger.
* **Adaptive feedback** prioritizes preserving formerly supported obligations and addressing failed ones. It rotates among operator families within priority groups. After the first five pairs, a protected improvement can prioritize a family for at most two additional pairs. The algorithm may also continue from a competitive, partially repaired graph for up to two of the second five nominations. It stops branching if the first round already has a competitive supported solution. The unused branch slots return to the original parent.
* **Guarded feedback**, exploratory, continues the initial evidence-based list unchanged unless some protected first-round progress also fits within the parent's tolerance. When this is true it uses exactly the original adaptive policy.

These are heuristics under a finite budget. The strongest attribution is to the combination of detecting a shortfall and searching for alternative structures. Comparing the last policies with fixed edits measures only the incremental value of prioritization and adaptation. The two second-round menus can differ. An identical solution independently selected by two policies cannot demonstrate an advantage of either.

### Protection and accuracy

For a candidate \(m\) let \(S(m)\) be the set of binding predicates with a sufficient witness and \(C(m)\) the set with an established conflict. Accept an edge \(m\to m'\) in the repair sequence only if

\[
S(m)\subseteq S(m'),\qquad C(m')\subseteq C(m).
\]

The implementation also checks the root explicitly and compares the predicate, roles, participants and citation in the same order. By transitivity, no descendant admitted through this rule can lose a formerly supported binding predicate, or add a conflict relative to any ancestor. This invariant is conditional on the verifier and unchanged interpretation. It protects the verdict, not the numerical magnitude, the identity of an existential witness, every event in an unresolved test, or every unrelated term. It makes no claim about finding a valid solution or the behavior of the true physical system.

Let \(L\) denote equal-event, equal-output training NMSE. Each output is normalized by its training standard deviation. Initial samples supply initial conditions. Error is measured at subsequent samples.

\[
b(L)=L+\max\{10^{-4},0.05L\}.
\]

Report support at three thresholds separately. A competitive parent repair has \(L(m')\le b(L(m))\). Fixed-pool competitiveness uses the **initial minimum** in place of \(L(m)\). Final selection uses the minimum after protected candidates enter the pool. A previously passing competitor can leave the final band if another model greatly improves the minimum. Among in-band models, the scientific preference requires a complete reading. The earlier simplicity order and deterministic tie breakers are unchanged. The band is a practical tolerance, not a confidence interval.

## Standalone usage

Use the same four-file public packet and typed request as `scripts.flow_verifier.public`. The request envelope has exactly `version`, `packet`, `reading`, `limits` and `trials`. Each numerical trial has a restricted graph or readout and its parameters, training loss, edge audit and empty issue list. The verifier reconstructs the evidence. An externally supplied pass label is rejected. Command, output and hidden-state numbers are local roles.

```bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.verification_feedback.revise "$PACKET" "$REQUEST" "$DEST" --method feedback
.venv/bin/python -m scripts.verification_feedback.revise "$PACKET" "$REQUEST" "$DEST" --method feedback --verify
```

Use a separate destination for `refit`, `static` or `guard`. Interruptions can resume at the same location with unchanged input, code and environment. Verification replays the evidence, decisions and schedule in reverse slot order with the charged cache. The separate `repeat` study reruns the optimizer with names, units and prose removed after interpretation.

`result.json` gives both choices, the fitted equations, remaining scientific caveats, and before/after evidence. `assessed.json` contains the other original candidates. `menu.json`, `round-*-plan.json` and `round-*.json` document the search when triggered. The standalone interface uses content identifiers to prevent a special user-supplied candidate name from affecting tie breaking.

## Scope and limitations

The command starts from supplied fitted candidates and an interpretation. It does not infer arbitrary scientific prose. The revision menu requires dense clean training observations, one or two hidden states and at most twelve signed processes. More than two measured outputs disable the joint rebuild family. Some operators require a single measured output. A fitted integral readout can be verified or selected but cannot serve as a new revision root. No new language-model proposals are requested. The hypothesis space and the choice of operators for each predicate are hand-designed and informed by prior work. Renaming checks cannot establish transfer to all new scientific domains.

A transfer rewrite can replace other processes involving the same donor or source. A positive structural ranking alone can also miss a bypass through an alternative tail. Interpret a nominated stage as a proposal for a different graph, and inspect the full process diff. Fitted universal checks and protection are essential. Never equate the number of passing numerical starts with independent scientific evidence.
