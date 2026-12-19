# Does renaming a training event change the repair?

19 December 2026 · Supplementary sensitivity analysis of the experimental response pipeline

The general editor receives a contract, equations, fitted coefficients and training events. It has no benchmark selector. The inherited pipeline sorts training records by identifier. Numerical reductions and truncation of the candidate list can be sensitive to the resulting order. Identifiers should serve as labels only for the following test.

## Discovery of the issue

Two fresh runs received duplicates of the public named hard packet under a new directory and event labels. The chronological samples within each event were untouched. One relabelling maintained lexical order, the other reversed it. In the latter case the graph clauses were unchanged, but the second graph already differed before the main optimizer. Both automatically nominated the same physical observation after restoring the identifiers. This motivated an additional test.

## Why two fits diverged

The automatic inequality screen produced the same clauses. In the common constructor, a single coupled equation set supplies the other outputs while the algorithm replaces one target equation. Two competing initializations for this role have two meal filters that initially follow identical trajectories. One makes both available to each output. The other uses one for each output. A coefficient on one of two identical signals can be divided among them without changing any sample. The filters have distinct fitted time constants later.

In original order the respective initial scores were 0.7689796797144929 and 0.7689796797144941. In reverse order they were 0.7689796797144980 and 0.7689796797144971. The order of two numerically indistinguishable hypotheses flipped. Replacing the insulin equation removed an unused filter in the second case. The new graph later qualified for a different response correction. These scores are preliminary whole-event errors before main fitting. They are not the final model errors.

For clarity, with a common initial condition, common input \(x\) and common initial decay rate \(r\), the difference of the two filters solves
\[
\dot M_1-\dot M_2=-r(M_1-M_2),\qquad M_1(0)-M_2(0)=0.
\]
The contribution \(b_1M_1+b_2M_2\) is then exactly \((b_1+b_2)M_1\). For the glucose equation, the two initial gains were about 1.43626 each in one graph and the sole initial gain was about 2.87252 in the other. Crucially, the rates are independently adjustable. After fitting the original-order repair their time constants were 1.42 and 82.06 minutes. Equality at an initial point is insufficient to merge the model families.

This explains why a renamed event can influence the result even though no rule inspects the meaning of the label. It also suggests retaining distinct structures tied at initialization when a budget permits. The supplementary procedure below does not use that suggestion to increase its budget.

## Isolating the response fit

Keep the original public training parent, including every starting equation, fitted parameter and initial condition. Give the editor only this parent and the events in each order. Rerun automatic pair nomination and all four restricted slots without a prescribed response or intervention. In each case two alternatives qualified and the same start was selected. Their minimum relative waveform errors were 0.4385603923 in the original ordering with new identifiers, 0.4385603976 in reverse and 0.4385604001 under content order. The largest difference was below \(10^{-8}\) in the ratio. All three preserved every protected sample exactly. This is a local robustness observation conditional on one parent.

## Supplementary experiment

Use a fixed content order, within the training complement only. Validate the public packet first. Decline to relabel events explicitly named in the public prompt. Sort by canonical JSON encoding of supplied time grids, inputs, auxiliaries, static covariates and observed starting values. Break ties by the complete training record without its name. Sort object keys throughout. Emit consecutive synthetic training identifiers. Preserve multiplicity, and preserve the original identifiers in a separate lookup for reporting. This is an ordering convention, with no assumption about the scientific meaning of the order. No step reads outcomes outside the fitting subset.

For a fixed multiset of records, sorting by a complete representation yields identical rows under any permutation of labels or file order. Exchanging identical duplicates has no effect on this statement. Thus a deterministic downstream fit given the resulting packet and a fixed numerical environment receives the same input. This does not imply stability under a change to a measurement, to the units, to the prompt, or to which records belong to a fitting subset.

Verify the same transformation on the full set of public packets and training complements, and run the same exact-preservation fitter from the resulting public packet for the named example. Report the outcome even if no model or no repair qualifies. Never select an ordering on the basis of a fit, an omitted event or a response score. Keep all original counts and recommendations. This is an optional control, separate from the research freeze and its omission schedule.

As a check on transfer, keep exactly the original four omission groups of the named study. Reorder training rows after removing each group. Rebuild from scratch under the same construction and exact-repair budgets. Once all four decisions are sealed, score the unchanged parent and the exact choice on each event that can be forecast. Include every refusal. Compare errors on common events only and retain the original warnings. This supplementary study was added after seeing a better training fit from reversing the lexical order. No ordering is selected by comparing the results.

## Outcome

All 140 public training subsets retained identical normalized content under the relabelling checks. In the named example the content-order fit again found the same comparison. At the measured minimum it changed the predicted glucose difference from +8.420 to −1.348 mg/kg while keeping all insulin predictions fixed. The observed difference was −1.347 mg/kg. The largest fitted decrease occurred six minutes early.

The two usable groups gave eight forecasts, each with a warning. Glucose NMSE averaged 0.07338 before the refit and 0.04092 after. The number of meal comparisons passing all checks rose from ten to twelve of eighteen. Both new passes involved the same large meal. Mean insulin NMSE was 0.12042 in both fits. The two other groups still abstained. Repeating all four jobs from their checkpoints reproduced the same omission summary. The [full results](PHASE_C_CROSS_RESPONSE_RESULTS.md) distinguish this control from the original experiment.
