# Prospective comparison of three ways to spend four fits

19 December 2026 · [Driver](../scripts/graph_release/allocation_transfer.py) · [Allocation](../scripts/graph_release/allocation.py) · [Omission score](../scripts/graph_release/blocked.py)

Registered before the public packets or forecast designs were disclosed. Study implementation hash `40e7d67055350b093ed24d141cbddf73adb97fc6c8eecab64235b8fd51f928d4`. The independent evaluator is preparing 16 noise-free systems, 12 fitting events and four withheld events per system, using the [same interface and scoring](PHASE_C_FINAL_TRANSFER_PROTOCOL.md). This study isolates the continuous module. It does not change the frozen workflow or rescore prior challenge outcomes.

## Matched comparison

1. For each portable prompt, use both interpolation conventions, the original integral shortlist, graph constraints, numerical solver and mesh checks. Fit the first up to eight admissible supports from the frozen ordered roster. Keep every fit, including failures. This smaller **prefix** is a reference.
2. Use the same fitted prefix to generate the entire residual edit pool. Let $h$ be the minimum of four, the remaining initial pool size and the residual pool size. Each arm below receives the identical prefix and $h$ additional fits. Every slot has up to 60 evaluations plus the same conditional allowance of 24. Stopping early and fit failure affect actual work. Reuse identical inputs verbatim, charging the same slot in each arm. No extra slot is awarded for a failure.
3. **Breadth** fits the next $h$ initial supports. **Revision** fits the first $h$ residual edits in the existing loss and cost ordering. **Transfer** reranks the entire same edit pool by the blocked score below, then fits its first $h$. Only the latter two include edit ranking. Compare slot counts, calls, time and extra-support overlap. Neither equal wall time nor equal numbers of optimizer evaluations are assumed.
4. Use the same rollout fit and final selection as the continuous search, including the option of retaining the original model. Check the primary and every retained alternative using the same guard functions. Failure of any check withholds that arm's forecast. Seal all four decisions for every system before reading the first prediction design. Submit one designated forecast per event and arm or report absence. Never replace a model after scoring.

## Transfer score

On each output, fix the candidate operators, interpolation and nonlinear seeds. For observed increments $d$ and integrated columns $X$, refit the linear coefficients on all training events except $i$, then compute $L_i=\|d_i-X_i\hat\beta_{-i}\|^2/n_i$. Normalize the average of $L_i$ by the average of $\|d_i\|^2/n_i$, then average equally over outputs. A zero denominator earns a zero score only for zero residuals. Failed or rank-deficient fits go last. Break ties by lower total cost and then by earlier residual rank. The fitted seeds and pool use all training data. This score measures coefficient transfer at fixed operators and supplies no independent forecast estimate.

Subtract $X_i^\top X_i$ and $X_i^\top d_i$ from pooled statistics to obtain the complement least-squares equations. For a well-conditioned complement this gives exactly the direct fit in real arithmetic. Otherwise use direct least squares. The fast path costs $O(Nk^2+Ek^3)$ for $E$ events with $N$ total rows and $k$ gains. Cache unchanged equations across proposals. Ties or near-singular systems may erase any speed advantage.

## Endpoints

The primary comparison is **revision versus breadth**, using the number with four valid forecasts and mean NMSE at most 0.10 out of all 16 systems. The secondary question is whether transfer improves revision. Report coverage, failures, warnings, primary models changed, paired errors on the common completed subset and individual adverse changes. Report ties using the [previous convention](PHASE_C_ORION_MATCHED_TRANSFER.md). No test of significance on this small purposive panel, no active model change based on its results. The evaluator holds outcomes, generator and interpretation of withheld cases independently. No official validation or test data enter this exercise.
