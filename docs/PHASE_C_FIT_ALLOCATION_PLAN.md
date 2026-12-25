# Fit allocation after Milestone A · prospective study

The purpose is to decide how much of a common fitting budget to spend
following a numerical search or a search guided by Qwen. The earlier
18/6 suggestion protects three complete six-fit rounds. Its optimality
is an open question. Freeze this design before drawing new systems.
Keep the earlier experiment and the official evaluation intact.

## Data boundary

- **Development.** Use the existing Milestone A training observations,
  Qwen journals and fitting traces. These include 48 simulations and six
  measured devices. We already know the earlier outcomes. Report the
  device replay as diagnostic. Use no outer outcome for policy estimation.
  For results on the earlier tasks, exclude the task being allocated
  and its other outputs and seeds from any learned allocation policy.
- **Prospective confirmation.** Use four independent complete draws from
  the Milestone A generator. Each draw contains 16 systems with a main
  map in the numerical library, 16 with an absent main map and 16 in
  earlier nonlinear simulator families. Seed each panel by the first
  128 bits of SHA-256 of the ASCII string consisting of this file's raw
  SHA-256 digest in lower-case hex, a slash, and the decimal index
  0 through 3. Use every draw once. Neither simulator changes nor redrawing
  difficult instances is permitted. This is transfer to fresh parameters,
  observations and interventions in the stated families.
- Group panels 0 and 1, then 2 and 3, for delivery only. Each training
  packet uses the same anonymous public sensor description. Use the
  existing two-call Qwen3.8-27B protocol, both seeds 617 and 829,
  temperature 0.7, 1536 completion tokens, with the existing receipt
  checks. Skip the second request if no state passes. Do not rank
  proposals using a hidden system label, reference equation or test
  measurement. Never change a response because of its quality.
- Keep separate any additional prospective measured transfer study.
  Define its source and split before using it. Never pool it with the
  simulations. No access to official Phase C test data is needed.
- Hold the new language model journals and reserved measurements out of
  policy design. Freeze the policy specification, calibration data and
  executable code before running the new comparisons. Commit choices and
  command-only forecasts before scoring the prospective outcomes.

## Common numerical method

Use the [previous method](PHASE_C_TRANSFER_HYBRID_METHOD.md) with a
budget of 24 candidate fits, each capped at 24 parameter trials. Keep
the original numerical stream D and two separate guided streams L and
LF. L uses Qwen's proposed latent responses and ordinary functions. LF
also uses its suggested functions. Use the exact same hypotheses in L
and LF. Do not modify the prompts, mathematical library, optimizer,
simplicity preference or final refit to improve a comparison.

The allocator advances two ordered searches, D and one of L or LF.
The next request can depend on earlier paid fits. The same numerical
fit on the same parent at the identical starting point counts once
within a policy. Each stream can consume a previously paid result as
soon as it reaches it. A policy can use the common training observations,
cheap projections, the visible next requests and its own paid outcomes.
Keep an audit trail. Counterfactual outcomes and undeclared future
scores are unavailable to the policy. A fixed 18/6 allocation spends 18
fits on D, retaining its candidates, then six further fits progressing
the guided search. If that stream finishes, use remaining fits on D.

Compare at least the following, each with the same candidate budget.

1. D alone and the original L and LF schedules.
2. Protected 18/6 with L and LF.
3. A training-only adaptive policy requiring no previous tasks and
   an adaptive policy using past training receipts to estimate the
   value of remaining fits. Run each for L and for LF.
4. A fixed split learned from the same development tasks. Report the
   sensitivity to other fixed splits as a diagnostic. Separate any
   look-ahead upper bound using unpaid **training** receipts from
   achievable policies. A model chosen with the outer answers is never
   an admissible reference.

The main adaptive contrast is the policy learned from training receipts
with LF versus fixed 18/6 with LF, with D alone as a second reference.
Additional comparisons are descriptive. Report realized parameter
trials and a sensitivity matching the actual parameter trial budget.
The offline research cost of generating alternative paths, the cost
of each deployed policy and the Qwen cost are different quantities.

## Endpoints

Score every held-out record. Average squared error within each record,
normalize by training variance, and average over records, seeds, outputs
and finally systems. The tie rule is an absolute difference no larger
than the greater of 0.0001 and 5% of the smaller NMSE. Report means,
medians, paired counts, candidate and parameter costs, chosen
allocations, and paired uncertainty across whole systems. Use 10,000
stratified paired bootstrap replicates with seed 20261225. Do not treat
two seeds as independent evidence. Also measure how closely the policy
approaches attainable internal selection error. Distinguish guarantees
for training search from evidence about generalization.

The [prior decision problem](PHASE_C_EVIDENCE_DECISION_PROBLEM.md)
and [paired calibration experiment](PHASE_C_CERTIFIED_COMPUTATION_POLICY.md)
provide the starting point. State which assumptions make the allocation
optimal, where the method approximates that problem, and what can be
checked without knowing transition probabilities. Preserve negative
or inconclusive findings. No reallocation after looking at new results.
